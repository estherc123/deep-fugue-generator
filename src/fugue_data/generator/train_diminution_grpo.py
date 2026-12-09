"""Stage 3 GRPO: On-Policy Reinforcement Learning for the 16th-Note Diminution Transformer.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.train_diminution_grpo \
        --base data/models/diminution_v1.pt --out data/models/diminution_v2_grpo.pt --steps 450

Rolls out G parallel 4-bar 16th-note continuations (unmasked, grammar-only,
interleaved with `[SKEL bar k]` + `[SKEL bar k+1]` lookahead!) using fast
KV-cached decoding, scores each rollout with `rewards_hier.score_diminution_rollout`
(exact `bach_rules.check`, Bach rhythm-change rate ~33%, texture balance,
Fortspinnung figure recurrence, and skeleton/tritone fidelity), and updates
`DiminutionGenerator` via clipped GRPO + Schulman KL penalty + small SFT anchor.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .encode import NOTE0, SEG, STOI, load_corpus, prefix_tokens
from .motif_history import MotifHistory
from .voice_leading import VoiceLeadingScorer
from .model_diminution import (CUR_FEATURES, NEXT_FEATURES, SEG_SKEL,
                               load_diminution_model)
from .rhythm_roles import extract_rhythm_roles
from .rewards_hier import DEFAULT_DIM_WEIGHTS, discounted_failure_costs, score_diminution_rollout
from .skeleton import N_NOTES, diminution_order, piece_beat_data
from .train import _repo_root, _shift_ok
from .train_diminution import _bar_music_chunk, _bar_skel_chunk


def _sample_top_p(logits: torch.Tensor, temp: float, top_p: float,
                  g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    raw_lp = F.log_softmax(logits.float(), dim=-1)
    probs = F.softmax(logits.float() / max(temp, 1e-4), dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cs = sp.cumsum(-1)
        sp = sp.masked_fill(cs - sp > top_p, 0.0)
        sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-12)
        pick = torch.multinomial(sp, 1, generator=g)
        tok = si.gather(-1, pick).squeeze(-1)
    else:
        tok = torch.multinomial(probs, 1, generator=g).squeeze(-1)
    lp = raw_lp.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, lp


def _prepare_dim_prompt(p: dict, bd: dict, ctx: int, prompt_bars: int,
                        gen_bars: int, rng: np.random.Generator, shift: int = 0,
                        voice_order="top_down", next_features: dict | None = None):
    """Build interleaved prompt + target bars [start_bar .. start_bar + prompt_bars + gen_bars)."""
    nf_spec = next_features or NEXT_FEATURES
    use_rrole = "rhythm_role" in nf_spec
    n_bars = len(bd["bar_beats"])
    tot_bars = prompt_bars + gen_bars
    if n_bars < tot_bars + 2:
        return None
    nv = int(p["nv"])
    # Pick a random starting bar with enough trailing bars (and 1 bar ahead for [SKEL k+1])
    k0 = int(rng.integers(0, max(1, n_bars - tot_bars)))
    k_prompt_end = k0 + prompt_bars
    k_end = k0 + tot_bars

    tonic = (int(p["tonic"]) + shift) % 12
    use_plan = bool(p.get("has_plan"))
    pre = prefix_tokens(p, tonic, use_plan)
    pre_seg = [SEG["prefix"]] * len(pre)
    if use_plan and p.get("subject") is not None:
        subj = [int(t) for t in p["subject"]]
        pre += [STOI["SUBJ"]] + subj + [STOI["/SUBJ"]]
        pre_seg += [SEG["subject"]] * (len(subj) + 2)
    pre += [STOI["<SEP>"]]
    pre_seg += [SEG["prefix"]]

    Lp = len(pre)
    pre_cur = {k: np.zeros(Lp, dtype=np.int64) for k in CUR_FEATURES}
    pre_cur["seg"][:] = pre_seg
    pre_next = {k: np.zeros(Lp, dtype=np.int64) for k in nf_spec}

    chunks = [(np.array(pre, dtype=np.int64), np.zeros(Lp, dtype=np.int64),
               pre_cur, pre_next, "prefix", -1)]

    # Emit [SKEL k0], then for each bar k in [k0 .. k_end-1]: [SKEL k+1] (if < n_bars) + [MUSIC k]
    ch0 = _bar_skel_chunk(p, bd, k0, plan=True, voice_order=voice_order,
                          next_features=nf_spec, use_rrole=use_rrole)
    chunks.append((ch0[0], ch0[1], ch0[2], ch0[3], "skel", k0))
    for k in range(k0, k_end):
        if k + 1 < n_bars:
            chs = _bar_skel_chunk(p, bd, k + 1, plan=True, voice_order=voice_order,
                                  next_features=nf_spec, use_rrole=use_rrole)
            chunks.append((chs[0], chs[1], chs[2], chs[3], "skel", k + 1))
        chm = _bar_music_chunk(p, bd, k, plan=True, voice_order=voice_order,
                               next_features=nf_spec, use_rrole=use_rrole)
        chunks.append((chm[0], chm[1], chm[2], chm[3], "music", k))

    # Concatenate and record bar-chunk slices
    seq = np.concatenate([c[0] for c in chunks])
    attr = np.concatenate([c[1] for c in chunks])
    cf = {k: np.concatenate([c[2][k] for c in chunks]) for k in CUR_FEATURES}
    nf = {k: np.concatenate([c[3][k] for c in chunks]) for k in nf_spec}
    if len(seq) > ctx + 1:
        return None

    if shift:
        notes = (seq >= NOTE0) & (seq < NOTE0 + N_NOTES)
        seq = np.where(notes, np.clip(seq + shift, NOTE0, NOTE0 + N_NOTES - 1), seq)
        nf["pnote"] = np.where(
            nf["pnote"] >= 2,
            np.clip(nf["pnote"] + shift, 2, 2 + N_NOTES - 1),
            nf["pnote"],
        )

    # Record exact index spans of each chunk
    spans = []
    pos = 0
    for c in chunks:
        L = len(c[0])
        spans.append((c[4], c[5], pos, pos + L))
        pos += L

    # Step coordinates for scoring the stitched [k0 .. k_end) grid
    b0_all = bd["bar_beats"][k0][0]
    b1_all = bd["bar_beats"][k_end - 1][1]
    s0_all = int(bd["starts"][b0_all])
    s1_all = int(bd["ends"][b1_all - 1])
    b0_gen = bd["bar_beats"][k_prompt_end][0]
    s0_gen = int(bd["starts"][b0_gen])

    return {
        "p": p,
        "bd": bd,
        "shift": shift,
        "nv": nv,
        "voice_order": voice_order,
        "k0": k0,
        "k_prompt_end": k_prompt_end,
        "k_end": k_end,
        "seq_gt": seq,
        "attr_gt": attr,
        "cf_gt": cf,
        "nf_gt": nf,
        "spans": spans,
        "s0_all": s0_all,
        "s0_gen": s0_gen,
        "s1_all": s1_all,
        "b0_all": b0_all,
        "b1_all": b1_all,
    }


@torch.no_grad()
def rollout_diminution_group(
    model,
    item: dict,
    G: int,
    dev: str,
    temp: float,
    top_p: float,
    g_rng: torch.Generator,
    voice_scorer=None,
):
    """Roll out G parallel unmasked Stage 3 16th-note continuations with KV-cache."""
    model.eval()
    nv = item["nv"]
    order = diminution_order(nv, model.voice_order)
    if model.voice_order != item["voice_order"]:
        raise ValueError("Prompt and checkpoint voice orders differ")
    inv_order = np.argsort(order)
    seq_gt = item["seq_gt"]
    attr_gt = item["attr_gt"]
    cf_gt = item["cf_gt"]
    nf_gt = item["nf_gt"]
    spans = item["spans"]
    k_prompt_end = item["k_prompt_end"]
    T = len(seq_gt)

    seq = torch.from_numpy(seq_gt).to(dev).unsqueeze(0).repeat(G, 1)
    attr = torch.from_numpy(attr_gt).to(dev).unsqueeze(0).repeat(G, 1)
    cf_all = {k: torch.from_numpy(v).to(dev).unsqueeze(0).repeat(G, 1) for k, v in cf_gt.items()}
    nf_all = {k: torch.from_numpy(v).to(dev).unsqueeze(0).repeat(G, 1) for k, v in nf_gt.items()}

    rest = STOI["REST"]
    hold = STOI["HOLD"]
    vocab = model.tok.num_embeddings
    base_mask = torch.full((vocab,), float("-inf"), device=dev)
    base_mask[rest] = 0.0
    base_mask[NOTE0:NOTE0 + N_NOTES] = 0.0

    # Find exact index where the FIRST generated music bar begins
    first_gen_pos = next(a for kind, bk, a, _ in spans if kind == "music" and bk == k_prompt_end)
    # Prefill [0 .. first_gen_pos - 2] (inputs predicting [1 .. first_gen_pos - 1])
    prefill_end = first_gen_pos - 1
    cf_pre = {k: v[:, :prefill_end] for k, v in cf_all.items()}
    nf_pre = {k: v[:, 1:prefill_end + 1] for k, v in nf_all.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        _, past_kv = model.forward_kv(
            seq[:, :prefill_end], attr[:, :prefill_end], cf_pre, nf_pre,
            pos_offset=0, past_kv=None,
        )
    cur_kv_pos = prefill_end  # next input index to feed into forward_kv

    # Track last step token per voice (to enforce grammar: no HOLD after REST)
    p = item["p"]
    prev_step_tok = np.full((G, nv), rest, dtype=np.int64)
    # Seed prev_step_tok from the last step of the last prompt music bar
    last_pm_a, last_pm_b = [(a, b) for kind, bk, a, b in spans if kind == "music" and bk == k_prompt_end - 1][0]
    if last_pm_b - last_pm_a >= nv:
        prev_step_tok[:] = seq_gt[last_pm_b - nv:last_pm_b][inv_order]

    # Collect per-position old_lp and free_mask across all generated music tokens
    old_lp = torch.zeros((G, T - 1), device=dev)
    hold_allowed = torch.zeros((G, T - 1), dtype=torch.bool, device=dev)
    free_mask = torch.zeros(T - 1, dtype=torch.bool, device=dev)
    pnote_gt = nf_gt["pnote"]

    for kind, bk, a, b in spans:
        if bk < k_prompt_end and kind == "music":
            continue
        if a < first_gen_pos:
            continue
        if kind == "skel":
            # Push the entire [SKEL] lookahead chunk into KV-cache in one batched call!
            # Note: cur_kv_pos points to the input predicting `a`, wait: we need inputs
            # [cur_kv_pos .. b - 2] so that after this chunk, cur_kv_pos == b - 1 (predicting `b`)!
            end_in = b - 1
            if end_in > cur_kv_pos:
                cf_c = {k: v[:, cur_kv_pos:end_in] for k, v in cf_all.items()}
                nf_c = {k: v[:, cur_kv_pos + 1:end_in + 1] for k, v in nf_all.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                    _, past_kv = model.forward_kv(
                        seq[:, cur_kv_pos:end_in], attr[:, cur_kv_pos:end_in],
                        cf_c, nf_c, pos_offset=cur_kv_pos, past_kv=past_kv,
                    )
                cur_kv_pos = end_in
        elif kind == "music" and bk >= k_prompt_end:
            # First catch up any gap before `a - 1` (none expected, safe guard)
            if a - 1 > cur_kv_pos:
                cf_c = {k: v[:, cur_kv_pos:a - 1] for k, v in cf_all.items()}
                nf_c = {k: v[:, cur_kv_pos + 1:a] for k, v in nf_all.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                    _, past_kv = model.forward_kv(
                        seq[:, cur_kv_pos:a - 1], attr[:, cur_kv_pos:a - 1],
                        cf_c, nf_c, pos_offset=cur_kv_pos, past_kv=past_kv,
                    )
                cur_kv_pos = a - 1

            # Step through every 16th-note token [a .. b - 1]
            for tgt_pos in range(a, b):
                pos = tgt_pos - 1
                v = order[(tgt_pos - a) % nv]
                cf_s = {k: v_t[:, pos:pos + 1] for k, v_t in cf_all.items()}
                nf_s = {k: v_t[:, tgt_pos:tgt_pos + 1] for k, v_t in nf_all.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                    logits_s, past_kv = model.forward_kv(
                        seq[:, pos:pos + 1], attr[:, pos:pos + 1],
                        cf_s, nf_s, pos_offset=pos, past_kv=past_kv,
                    )
                cur_kv_pos = tgt_pos
                if int(pnote_gt[tgt_pos]) >= 2:
                    tok = torch.full((G,), int(seq_gt[tgt_pos]), dtype=torch.long, device=dev)
                    seq[:, tgt_pos] = tok
                    prev_step_tok[:, v] = int(seq_gt[tgt_pos])
                else:
                    free_mask[pos] = True
                    m = base_mask.unsqueeze(0).repeat(G, 1)
                    can_hold = torch.from_numpy(prev_step_tok[:, v] != rest).to(dev)
                    hold_allowed[:, pos] = can_hold
                    m[can_hold, hold] = 0.0
                    tok, lp = _sample_top_p(logits_s[:, 0] + m, temp, top_p, g_rng)
                    seq[:, tgt_pos] = tok
                    old_lp[:, pos] = lp
                    prev_step_tok[:, v] = tok.cpu().numpy()

    # Reconstruct 16th-note grids covering [s0_all .. s1_all) and score each rollout
    seq_np = seq.cpu().numpy()
    bd = item["bd"]
    s0_all = item["s0_all"]
    s0_gen = item["s0_gen"]
    s1_all = item["s1_all"]
    win_len = s1_all - s0_all
    gen_off = s0_gen - s0_all
    shift = item["shift"]
    tonic = (int(p["tonic"]) + shift) % 12
    mode = p["mode"]
    mt = p["meter_tok"].split("_")
    meter = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
    bar_steps = int(16 * meter[0] / meter[1])
    beat_steps = int(bd["beat_steps"])

    # Shifted local keys & shifted ground-truth skeleton for the window
    keys_win = [
        (((tonic + (int(kk) - 1) // 2) % 12, bool((int(kk) - 1) % 2)) if kk > 0
         else (tonic, mode == "minor"))
        for kk in p["key"][s0_all:s1_all]
    ]
    b0_all, b1_all = item["b0_all"], item["b1_all"]
    sk_win = bd["skel_tok"][b0_all:b1_all].copy()
    if shift:
        sn = (sk_win >= NOTE0) & (sk_win < NOTE0 + N_NOTES)
        sk_win = np.where(sn, np.clip(sk_win + shift, NOTE0, NOTE0 + N_NOTES - 1), sk_win)
    starts_win = bd["starts"][b0_all:b1_all] - s0_all
    forced_win = (p["pnote"][s0_all:s1_all] >= 2) if p.get("has_plan") else None

    music_spans = [(bk, a, b) for kind, bk, a, b in spans if kind == "music"]
    rewards = []
    comps_list = []
    forced_dead_ends = []
    forbidden_or_harmony_events = []
    failure_cost = np.zeros((G, T - 1), dtype=np.float32)
    voice_credit = np.zeros_like(failure_cost) if voice_scorer is not None else None
    # Position j-1 predicts token j. Include forced MUSIC positions in the
    # timeline, but never train on those positions or on SKEL targets.
    music_targets = np.concatenate([np.arange(a - 1, b - 1) for _, a, b in music_spans])
    motif_prefix = MotifHistory(nv, bar_steps)
    prefix = p["grid"][:s0_gen]
    if shift:
        prefix = np.where((prefix >= NOTE0) & (prefix < NOTE0 + N_NOTES), prefix + shift, prefix)
    motif_prefix.observe(prefix)
    for i in range(G):
        grid_i = np.concatenate([seq_np[i, a:b].reshape(-1, nv)[:, inv_order] for _, a, b in music_spans], axis=0)
        events = np.zeros_like(grid_i, dtype=np.float32)
        r_tot, comps = score_diminution_rollout(
            grid_i, gen_off, len(grid_i),
            meter=meter, tonic=tonic, mode=mode,
            bar_steps=bar_steps, beat_steps=beat_steps,
            keys=keys_win, skel_tok=sk_win, starts_b=starts_win,
            forced_mask=forced_win, chords=bd["feats_b"]["chord"][b0_all:b1_all],
            pedals=bd["feats_b"]["pedal"][b0_all:b1_all],
            failure_events=events, last_voice=order[-1], motif_prefix=motif_prefix,
        )
        if voice_scorer is not None:
            win = slice(s0_all, s1_all)
            credit, valid = voice_scorer.local_rewards(
                grid_i, gen_off, beat_steps, p["feats"]["sub"][win], p["feats"]["beat"][win],
                p["role"][win], p["to_cad"][win], forced_win,
            )
            voice_credit[i, music_targets] = credit[:, order].flatten()
            comps["voice_leading"] = float(credit[valid].mean()) if valid.any() else 0.0
        failure_cost[i, music_targets] = discounted_failure_costs(events, order, beat_steps)
        forced_dead_ends.append(np.count_nonzero(events == 2))
        forbidden_or_harmony_events.append(np.count_nonzero(events > 0))
        rewards.append(r_tot)
        comps_list.append(comps)

    return {
        "seq": seq,
        "attr": attr,
        "cf_all": cf_all,
        "nf_all": nf_all,
        "old_lp": old_lp,
        "free_mask": free_mask,
        "hold_allowed": hold_allowed,
        "failure_cost": torch.from_numpy(failure_cost).to(dev),
        "voice_credit": torch.from_numpy(voice_credit).to(dev) if voice_credit is not None else None,
        "forced_dead_ends": forced_dead_ends,
        "failure_events": forbidden_or_harmony_events,
        "rewards": np.array(rewards, dtype=np.float32),
        "comps": comps_list,
    }


def grpo_dim_loss(
    model,
    ref_model,
    roll: dict,
    item: dict,
    dev: str,
    clip_eps: float,
    kl_beta: float,
    sft_alpha: float,
    voice_weight: float = 0.0,
):
    """Compute Stage 3 GRPO clipped surrogate + Schulman KL + SFT Bach anchor."""
    seq = roll["seq"]
    attr = roll["attr"]
    cf_all = roll["cf_all"]
    nf_all = roll["nf_all"]
    G, T = seq.shape
    rewards = roll["rewards"]

    r_t = torch.tensor(rewards, device=dev, dtype=torch.float32)
    adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
    adv = adv.clamp(-3.0, 3.0)

    x = seq[:, :-1]
    xa = attr[:, :-1]
    cf = {k: v[:, :-1] for k, v in cf_all.items()}
    nf = {k: v[:, 1:] for k, v in nf_all.items()}
    tgt = seq[:, 1:]

    # Grammar mask on music vocabulary ({REST, HOLD, NOTE0..NOTE0+N_NOTES-1})
    vocab = model.tok.num_embeddings
    mus_mask = torch.full((vocab,), float("-inf"), device=dev)
    mus_mask[STOI["REST"]] = 0.0
    mus_mask[STOI["HOLD"]] = 0.0
    mus_mask[NOTE0:NOTE0 + N_NOTES] = 0.0

    fm = roll["free_mask"]  # (T - 1,)
    if not fm.any():
        z = torch.zeros((), device=dev, requires_grad=True)
        return z, {"pg": 0.0, "kl": 0.0, "sft": 0.0}

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        logits = model(x, xa, cf, nf)
    logits_m = logits[:, fm].float() + mus_mask  # (G, M, V)
    hold_banned = ~roll["hold_allowed"][:, fm]
    logits_m[..., STOI["HOLD"]].masked_fill_(hold_banned, float("-inf"))
    tgt_m = tgt[:, fm]                            # (G, M)
    new_lp = F.log_softmax(logits_m, dim=-1).gather(-1, tgt_m.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            ref_logits = ref_model(x, xa, cf, nf)
        ref_lm = ref_logits[:, fm].float() + mus_mask
        ref_lm[..., STOI["HOLD"]].masked_fill_(hold_banned, float("-inf"))
        ref_lp = F.log_softmax(ref_lm, dim=-1).gather(-1, tgt_m.unsqueeze(-1)).squeeze(-1)

    old_lp = roll["old_lp"][:, fm]
    # Baseline at the same free decision in the same prompt. A constant
    # unavoidable fault shared by all candidates supplies no local gradient.
    risk = roll["failure_cost"][:, fm]
    adv_e = adv[:, None] - (risk - risk.mean(dim=0, keepdim=True))

    if voice_weight and roll["voice_credit"] is not None:
        # Independent of the global advantage: each free note gets feedback
        # only from completed windows involving that voice, relative to peers.
        local = roll["voice_credit"][:, fm]
        adv_e = adv_e + voice_weight * (local - local.mean(dim=0, keepdim=True))

    ratio = torch.exp((new_lp - old_lp).clamp(-8.0, 8.0))
    s1 = ratio * adv_e
    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_e
    pg_loss = -torch.minimum(s1, s2).mean()
    diff = (ref_lp - new_lp).clamp(-8.0, 8.0)
    kl_loss = (torch.exp(diff) - diff - 1.0).mean()

    sft_loss = pg_loss * 0.0
    if sft_alpha > 0.0:
        seq_gt = torch.from_numpy(item["seq_gt"]).to(dev).unsqueeze(0)
        attr_gt = torch.from_numpy(item["attr_gt"]).to(dev).unsqueeze(0)
        cf_gt = {k: torch.from_numpy(v[:-1]).to(dev).unsqueeze(0) for k, v in item["cf_gt"].items()}
        nf_gt = {k: torch.from_numpy(v[1:]).to(dev).unsqueeze(0) for k, v in item["nf_gt"].items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            lg_gt = model(seq_gt[:, :-1], attr_gt[:, :-1], cf_gt, nf_gt)
        sft_loss = F.cross_entropy(lg_gt[0, fm].float(), seq_gt[0, 1:][fm])

    total = pg_loss + kl_beta * kl_loss + sft_alpha * sft_loss
    return total, {
        "pg": float(pg_loss.item()),
        "kl": float(kl_loss.item()),
        "sft": float(sft_loss.item()),
    }


@torch.no_grad()
def evaluate_dim_val(model, val_items: list[dict], G: int, dev: str, seed: int = 123,
                     voice_scorer=None):
    g_rng = torch.Generator(device=dev)
    g_rng.manual_seed(seed)
    all_r = []
    dead_ends = []
    failures = []
    risks = []
    comp_sums: dict[str, float] = {}
    n_tot = 0
    for it in val_items:
        roll = rollout_diminution_group(model, it, G, dev, temp=0.85, top_p=0.95, g_rng=g_rng,
                                       voice_scorer=voice_scorer)
        all_r.extend(roll["rewards"].tolist())
        dead_ends.extend(roll["forced_dead_ends"])
        failures.extend(roll["failure_events"])
        if roll["free_mask"].any():
            risks.extend(roll["failure_cost"][:, roll["free_mask"]].mean(dim=1).tolist())
        for c in roll["comps"]:
            for k, v in c.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
            n_tot += 1
    out = {"reward": round(float(np.mean(all_r)), 4),
           "selection_score": round(float(np.mean(all_r)) - (float(np.mean(risks)) if risks else 0.0), 4),
           "forced_dead_ends_per_rollout": round(float(np.mean(dead_ends)), 4),
           "failure_events_per_rollout": round(float(np.mean(failures)), 4)}
    for k, v in comp_sums.items():
        out[k] = round(v / max(1, n_tot), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/models/diminution_v1.pt")
    ap.add_argument("--out", default="data/models/diminution_v2_grpo.pt")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--prompts-per-step", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--prompt-bars", type=int, default=3)
    ap.add_argument("--gen-bars", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--sft-alpha", type=float, default=0.08)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--voice-scorer", type=Path, help="Frozen matched-pair voice-leading scorer")
    ap.add_argument("--voice-weight", type=float, default=1.0, help="Weight of group-relative local phrase credit")
    ap.add_argument("--save-final", action="store_true", help="Save the fixed-budget final policy for matched experiments")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = _repo_root()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model, ck = load_diminution_model(root / args.base, dev)
    nf_spec = {k: emb.num_embeddings for k, emb in model.next_feat.items()}
    has_rrole = "rhythm_role" in nf_spec
    ref_model = copy.deepcopy(model).eval()
    for p_param in ref_model.parameters():
        p_param.requires_grad_(False)
    ctx = int(model.ctx)

    t0 = time.time()
    voice_scorer = None
    if args.voice_scorer:
        scorer_ck = torch.load(root / args.voice_scorer, map_location=dev, weights_only=True)
        voice_scorer = VoiceLeadingScorer().to(dev).eval()
        voice_scorer.load_state_dict(scorer_ck["state"])
        voice_scorer.requires_grad_(False)
    corpus = load_corpus(root, baroque=True, labels=True, splits=("train", "validation"))
    train_pairs, val_pairs = [], []
    train_weights = []
    for p in corpus:
        if p["split"] not in ("train", "validation"):
            continue
        bd = piece_beat_data(p)
        if len(bd["bar_beats"]) < args.prompt_bars + args.gen_bars + 2:
            continue
        if has_rrole:
            _, step_rr = extract_rhythm_roles(p["grid"], bd)
            p["rhythm_role"] = step_rr
        if p["split"] == "train":
            if has_rrole and p.get("corpus") == "chorale":
                continue
            train_pairs.append((p, bd))
            w = 3.0 if (has_rrole and p.get("corpus") == "fugue") else (
                2.0 if p.get("corpus") == "fugue" else (0.6 if p.get("corpus") == "chorale" else 1.0)
            )
            train_weights.append(w)
        else:
            val_pairs.append((p, bd))
    train_probs = np.array(train_weights, dtype=np.float64)
    train_probs /= train_probs.sum()

    val_rng = np.random.default_rng(11)
    val_fugues = [(p, bd) for p, bd in val_pairs if p.get("corpus") == "fugue"]
    val_items = []
    for p, bd in (val_fugues + val_pairs)[:24]:
        it = _prepare_dim_prompt(p, bd, ctx, args.prompt_bars, args.gen_bars, val_rng,
                                 shift=0, voice_order=model.voice_order, next_features=nf_spec)
        if it is not None:
            val_items.append(it)
        if len(val_items) >= 14:
            break

    out_path = root / args.out
    log_path = out_path.with_suffix(".log.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w")

    def log(ev: dict):
        ev["t"] = round(time.time() - t0, 1)
        s = json.dumps(ev)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g_rng = torch.Generator(device=dev)
    g_rng.manual_seed(args.seed + 1)

    base_val = evaluate_dim_val(model, val_items, G=3, dev=dev, voice_scorer=voice_scorer)
    log({"event": "start", "stage": "diminution_grpo", "base": args.base,
         "train_pieces": len(train_pairs), "val_prompts": len(val_items),
         "voice_scorer": str(args.voice_scorer), "voice_weight": args.voice_weight if voice_scorer else 0,
         "weights": DEFAULT_DIM_WEIGHTS, "val_step0": base_val})

    best_val = base_val["selection_score"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for step in range(1, args.steps + 1):
        if step <= 20:
            lr_now = args.lr * step / 20.0
        else:
            prog = (step - 20) / max(1, args.steps - 20)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg_o in opt.param_groups:
            pg_o["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_r, step_kl, step_sft = [], [], []
        comp_acc: dict[str, list[float]] = {}
        n_ok = 0

        for _ in range(args.prompts_per_step):
            item = None
            for _try in range(20):
                idx = int(rng.choice(len(train_pairs), p=train_probs))
                p, bd = train_pairs[idx]
                sh = int(rng.integers(-5, 7))
                if not _shift_ok(p, sh):
                    sh = 0
                item = _prepare_dim_prompt(
                    p, bd, ctx, args.prompt_bars, args.gen_bars, rng,
                    shift=sh, voice_order=model.voice_order, next_features=nf_spec,
                )
                if item is not None:
                    break
            if item is None:
                continue

            roll = rollout_diminution_group(
                model, item, args.group_size, dev, args.temp, args.top_p, g_rng, voice_scorer
            )
            model.train()
            loss, info = grpo_dim_loss(
                model, ref_model, roll, item, dev,
                args.clip_eps, args.kl_beta, args.sft_alpha, args.voice_weight,
            )
            (loss / args.prompts_per_step).backward()
            step_r.append(float(roll["rewards"].mean()))
            step_kl.append(info["kl"])
            step_sft.append(info["sft"])
            for c in roll["comps"]:
                for k, v in c.items():
                    comp_acc.setdefault(k, []).append(v)
            n_ok += 1

        if n_ok:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 20 == 0 or step == 1:
            log({
                "event": "train", "step": step, "lr": round(lr_now, 7),
                "reward": round(float(np.mean(step_r)), 4),
                "kl": round(float(np.mean(step_kl)), 4),
                "sft": round(float(np.mean(step_sft)), 4),
                **{f"r_{k}": round(float(np.mean(v)), 4) for k, v in comp_acc.items()},
            })

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_dim_val(model, val_items, G=3, dev=dev, voice_scorer=voice_scorer)
            improved = val_m["selection_score"] > best_val
            best_val = max(best_val, val_m["selection_score"])
            save = step == args.steps if args.save_final else improved
            if save:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ck_out = dict(ck)
                ck_out["state"] = best_state
                ck_out["grpo"] = {"base": args.base, "step": step, "val": val_m, "base_val": base_val,
                                  "voice_scorer": str(args.voice_scorer), "voice_weight": args.voice_weight if voice_scorer else 0,
                                  "selection": "final" if args.save_final else "validation"}
                torch.save(ck_out, out_path)
            log({"event": "eval", "step": step, "val": val_m, "best_val": round(best_val, 4), "saved": save})

    if not out_path.exists():
        ck_out = dict(ck)
        ck_out["state"] = best_state
        ck_out["grpo"] = {"base": args.base, "step": args.steps, "val": base_val, "base_val": base_val}
        torch.save(ck_out, out_path)
    log({"event": "done", "best_val": round(best_val, 4), "base_val": base_val["selection_score"], "out": str(out_path)})
    log_f.close()


if __name__ == "__main__":
    main()
