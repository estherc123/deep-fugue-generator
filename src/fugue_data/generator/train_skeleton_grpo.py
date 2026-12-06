"""Stage 2 GRPO: On-Policy Reinforcement Learning for the Beat Skeleton Transformer.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.train_skeleton_grpo \
        --base data/models/skeleton_v3.pt --out data/models/skeleton_v4_grpo.pt --steps 600

Rolls out G parallel beat-skeleton continuations (unmasked, no soft biases!)
from training Baroque pieces using fast KV-cached decoding, scores each rollout
with `rewards_hier.score_skeleton_rollout` (verifiable counterpoint rules,
planned chord/tritone realization, beat-5ths, directional flow, and beat-level
activity balance), and updates `SkeletonGenerator` via clipped GRPO + Schulman
KL penalty to the frozen SFT reference + small SFT anchor on real Bach.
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

from .encode import NOTE0, STOI, load_corpus
from .model_skeleton import load_skeleton_model
from .rewards_hier import DEFAULT_SKEL_WEIGHTS, score_skeleton_rollout
from .skeleton import (N_ATTRS, N_NOTES, SKEL_FEATURES, bass_first_order,
                       piece_beat_data)
from .train import _repo_root
from .train_skeleton import _shift_ok_skel, build_skeleton_sequence


def _sample_top_p(logits: torch.Tensor, temp: float, top_p: float,
                  g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample token and return (tok, log_prob under raw temp=1 distribution)."""
    raw_lp = F.log_softmax(logits.float(), dim=-1)
    scaled = logits.float() / max(temp, 1e-4)
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cs = sp.cumsum(-1)
        drop = cs - sp > top_p
        sp = sp.masked_fill(drop, 0.0)
        sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-12)
        pick = torch.multinomial(sp, 1, generator=g)
        tok = si.gather(-1, pick).squeeze(-1)
    else:
        tok = torch.multinomial(probs, 1, generator=g).squeeze(-1)
    lp = raw_lp.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, lp


def _prepare_prompt(p: dict, bd: dict, ctx: int, gen_beats: int,
                    rng: np.random.Generator, shift: int = 0):
    """Build a (prompt + ground-truth continuation) window from piece (p, bd)."""
    nv = int(p["nv"])
    B = bd["n_beats"]
    if B < gen_beats + 8:
        return None
    seq_gt, attr_gt, feats_gt, _ = build_skeleton_sequence(
        p, bd, 0, ctx, shift, plan=True, local_key=True, mem=0.0, chords=True
    )
    # Find where beat 0 starts in seq_gt (right after <SEP>)
    sep_idx = int(np.flatnonzero(seq_gt == STOI["<SEP>"])[0])
    pre_len = sep_idx + 1
    avail_beats = (len(seq_gt) - pre_len) // nv
    if avail_beats < gen_beats + 6:
        return None
    # Pick start beat after at least 4 beats of prompt, leaving gen_beats to roll out
    b_lo = max(4, min(12, avail_beats - gen_beats))
    b_hi = avail_beats - gen_beats
    if b_hi < b_lo:
        b_start = max(4, avail_beats - gen_beats)
    else:
        b_start = int(rng.integers(b_lo, b_hi + 1))
    b_end = b_start + gen_beats
    tot_len = pre_len + b_end * nv
    if tot_len > ctx + 1 or tot_len > len(seq_gt):
        return None
    return {
        "p": p,
        "bd": bd,
        "shift": shift,
        "nv": nv,
        "pre_len": pre_len,
        "b_start": b_start,
        "b_end": b_end,
        "seq_gt": seq_gt[:tot_len],
        "attr_gt": attr_gt[:tot_len],
        "feats_gt": {k: v[:tot_len] for k, v in feats_gt.items()},
    }


@torch.no_grad()
def rollout_skeleton_group(
    model,
    item: dict,
    G: int,
    dev: str,
    temp: float,
    top_p: float,
    g_rng: torch.Generator,
):
    """Roll out G parallel unmasked Stage 2 trajectories using KV-cache."""
    model.eval()
    nv = item["nv"]
    pre_len = item["pre_len"]
    b_start = item["b_start"]
    b_end = item["b_end"]
    seq_gt = item["seq_gt"]
    attr_gt = item["attr_gt"]
    feats_gt = item["feats_gt"]
    tot_len = len(seq_gt)
    prompt_len = pre_len + b_start * nv
    gen_len = (b_end - b_start) * nv

    # Allocate G copies of full sequences
    seq = torch.from_numpy(seq_gt).to(dev).unsqueeze(0).repeat(G, 1)
    attr = torch.from_numpy(attr_gt).to(dev).unsqueeze(0).repeat(G, 1)
    fx_all = {k: torch.from_numpy(v).to(dev).unsqueeze(0).repeat(G, 1) for k, v in feats_gt.items()}

    # Valid pitch mask (only REST and NOTE0..NOTE0+N_NOTES-1)
    vocab = model.tok.num_embeddings
    valid_p = torch.full((vocab,), float("-inf"), device=dev)
    valid_p[STOI["REST"]] = 0.0
    valid_p[NOTE0:NOTE0 + N_NOTES] = 0.0
    valid_a = torch.full((N_ATTRS,), float("-inf"), device=dev)
    valid_a[1:N_ATTRS] = 0.0

    # Prefill [0 .. prompt_len - 2] (inputs predicting [1 .. prompt_len - 1])
    prefill_len = prompt_len - 1
    fx_pre = {k: v[:, 1:prefill_len + 1] for k, v in fx_all.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        _, past_kv = model.hidden_kv(
            seq[:, :prefill_len], attr[:, :prefill_len], fx_pre,
            pos_offset=0, past_kv=None,
        )

    old_lp_p = torch.zeros((G, gen_len), device=dev)
    old_lp_a = torch.zeros((G, gen_len), device=dev)
    free_p_mask = torch.zeros(gen_len, dtype=torch.bool, device=dev)
    free_a_mask = torch.zeros((G, gen_len), dtype=torch.bool, device=dev)

    pnote_gt = feats_gt["pnote"]
    for j in range(gen_len):
        pos = prompt_len - 1 + j  # input position predicting target `pos + 1`
        tgt_pos = pos + 1
        fx_step = {k: v[:, tgt_pos:tgt_pos + 1] for k, v in fx_all.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h_step, past_kv = model.hidden_kv(
                seq[:, pos:pos + 1], attr[:, pos:pos + 1], fx_step,
                pos_offset=pos, past_kv=past_kv,
            )
            p_logits = model.head_pitch(h_step[:, 0]) + valid_p

        if int(pnote_gt[tgt_pos]) >= 2:
            # Pinned entry/pedal note: copy verbatim, exclude from RL loss
            seq[:, tgt_pos] = int(seq_gt[tgt_pos])
            attr[:, tgt_pos] = int(attr_gt[tgt_pos])
        else:
            free_p_mask[j] = True
            tok_p, lp_p = _sample_top_p(p_logits, temp, top_p, g_rng)
            seq[:, tgt_pos] = tok_p
            old_lp_p[:, j] = lp_p
            is_note = (tok_p >= NOTE0) & (tok_p < NOTE0 + N_NOTES)
            free_a_mask[:, j] = is_note
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                a_logits = model.attr_logits(h_step[:, 0], tok_p) + valid_a
            tok_a, lp_a = _sample_top_p(a_logits, temp, top_p, g_rng)
            attr[:, tgt_pos] = torch.where(is_note, tok_a, torch.zeros_like(tok_a))
            old_lp_a[:, j] = torch.where(is_note, lp_a, torch.zeros_like(lp_a))

    # Score all G rollouts in canonical voice order [0 .. nv - 1]
    order = bass_first_order(nv)
    inv_order = [order.index(v) for v in range(nv)]
    seq_np = seq.cpu().numpy()
    attr_np = attr.cpu().numpy()
    p = item["p"]
    bd = item["bd"]
    tonic = (int(p["tonic"]) + item["shift"]) % 12
    mode = p["mode"]
    key_b = bd["feats_b"]["key"]
    chord_b = bd["feats_b"].get("chord")
    bass_b = bd["feats_b"].get("bass")
    pedal_b = bd["feats_b"].get("pedal")
    forced_b = (bd["pnote_b"] >= 2)

    rewards = []
    comps_list = []
    for i in range(G):
        flat_t = seq_np[i, pre_len:pre_len + b_end * nv].reshape(b_end, nv)[:, inv_order]
        flat_a = attr_np[i, pre_len:pre_len + b_end * nv].reshape(b_end, nv)[:, inv_order]
        r_tot, comps = score_skeleton_rollout(
            flat_t, flat_a, b_start, b_end,
            tonic=tonic, mode=mode, key_b=key_b, chord_b=chord_b,
            bass_b=bass_b, pedal_b=pedal_b, forced_mask=forced_b,
        )
        rewards.append(r_tot)
        comps_list.append(comps)

    return {
        "seq": seq,
        "attr": attr,
        "fx_all": fx_all,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "old_lp_p": old_lp_p,
        "old_lp_a": old_lp_a,
        "free_p_mask": free_p_mask,
        "free_a_mask": free_a_mask,
        "rewards": np.array(rewards, dtype=np.float32),
        "comps": comps_list,
    }


def grpo_loss_for_group(
    model,
    ref_model,
    roll: dict,
    item: dict,
    dev: str,
    clip_eps: float,
    kl_beta: float,
    sft_alpha: float,
):
    """Compute GRPO clipped surrogate + Schulman KL + small SFT Bach anchor."""
    seq = roll["seq"]
    attr = roll["attr"]
    fx_all = roll["fx_all"]
    G, T = seq.shape
    prompt_len = roll["prompt_len"]
    gen_len = roll["gen_len"]
    rewards = roll["rewards"]

    r_t = torch.tensor(rewards, device=dev, dtype=torch.float32)
    adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
    adv = adv.clamp(-3.0, 3.0)  # (G,)

    x = seq[:, :-1]
    xa = attr[:, :-1]
    fx = {k: v[:, 1:] for k, v in fx_all.items()}
    tgt_p = seq[:, 1:]
    tgt_a = attr[:, 1:]

    # Valid pitch/attr masks matching rollout distribution
    vocab = model.tok.num_embeddings
    valid_p = torch.full((vocab,), float("-inf"), device=dev)
    valid_p[STOI["REST"]] = 0.0
    valid_p[NOTE0:NOTE0 + N_NOTES] = 0.0
    valid_a = torch.full((N_ATTRS,), float("-inf"), device=dev)
    valid_a[1:N_ATTRS] = 0.0

    # Policy forward (with grad)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        h = model.hidden(x, xa, fx)
        h_gen = h[:, prompt_len - 1:prompt_len - 1 + gen_len]
        p_logits = model.head_pitch(h_gen).float() + valid_p
        tp_gen = tgt_p[:, prompt_len - 1:prompt_len - 1 + gen_len]
        ta_gen = tgt_a[:, prompt_len - 1:prompt_len - 1 + gen_len]
        a_logits = model.attr_logits(h_gen, tp_gen).float() + valid_a

    new_lp_p = F.log_softmax(p_logits, dim=-1).gather(-1, tp_gen.unsqueeze(-1)).squeeze(-1)
    new_lp_a = F.log_softmax(a_logits, dim=-1).gather(-1, ta_gen.clamp(min=1).unsqueeze(-1)).squeeze(-1)

    # Reference forward (frozen)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h_ref = ref_model.hidden(x, xa, fx)
            h_rg = h_ref[:, prompt_len - 1:prompt_len - 1 + gen_len]
            rp_logits = ref_model.head_pitch(h_rg).float() + valid_p
            ra_logits = ref_model.attr_logits(h_rg, tp_gen).float() + valid_a
        ref_lp_p = F.log_softmax(rp_logits, dim=-1).gather(-1, tp_gen.unsqueeze(-1)).squeeze(-1)
        ref_lp_a = F.log_softmax(ra_logits, dim=-1).gather(-1, ta_gen.clamp(min=1).unsqueeze(-1)).squeeze(-1)

    fp_m = roll["free_p_mask"].unsqueeze(0).expand(G, gen_len)
    fa_m = roll["free_a_mask"]
    adv_e = adv.unsqueeze(1).expand(G, gen_len)

    # Clipped GRPO surrogate on pitch + attr
    def _surr_kl(new_lp, old_lp, ref_lp, m):
        if not m.any():
            z = new_lp.sum() * 0.0
            return z, z
        ratio = torch.exp((new_lp - old_lp).clamp(-8.0, 8.0))
        s1 = ratio * adv_e
        s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_e
        pg = -torch.minimum(s1, s2)[m].mean()
        diff = (ref_lp - new_lp).clamp(-8.0, 8.0)
        kl = (torch.exp(diff) - diff - 1.0)[m].mean()
        return pg, kl

    pg_p, kl_p = _surr_kl(new_lp_p, roll["old_lp_p"], ref_lp_p, fp_m)
    pg_a, kl_a = _surr_kl(new_lp_a, roll["old_lp_a"], ref_lp_a, fa_m)
    pg_loss = pg_p + 0.5 * pg_a
    kl_loss = kl_p + 0.5 * kl_a

    # Small SFT anchor on ground-truth Bach continuation (prevents NLL degradation)
    sft_loss = pg_loss * 0.0
    if sft_alpha > 0.0:
        seq_gt = torch.from_numpy(item["seq_gt"]).to(dev).unsqueeze(0)
        attr_gt = torch.from_numpy(item["attr_gt"]).to(dev).unsqueeze(0)
        fx_gt = {k: torch.from_numpy(v[1:]).to(dev).unsqueeze(0) for k, v in item["feats_gt"].items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h_gt = model.hidden(seq_gt[:, :-1], attr_gt[:, :-1], fx_gt)
            h_gt_g = h_gt[:, prompt_len - 1:prompt_len - 1 + gen_len]
            pl_gt = model.head_pitch(h_gt_g).float()
            tp_gt = seq_gt[:, prompt_len:prompt_len + gen_len]
            ta_gt = attr_gt[:, prompt_len:prompt_len + gen_len]
            al_gt = model.attr_logits(h_gt_g, tp_gt).float()
        m_gt = roll["free_p_mask"].unsqueeze(0)
        if m_gt.any():
            nll_p = F.cross_entropy(pl_gt[m_gt], tp_gt[m_gt])
            snd_gt = m_gt & (tp_gt >= NOTE0) & (tp_gt < NOTE0 + N_NOTES) & (ta_gt > 0)
            nll_a = F.cross_entropy(al_gt[snd_gt], ta_gt[snd_gt]) if snd_gt.any() else nll_p * 0.0
            sft_loss = nll_p + 0.5 * nll_a

    total = pg_loss + kl_beta * kl_loss + sft_alpha * sft_loss
    return total, {
        "pg": float(pg_loss.item()),
        "kl": float(kl_loss.item()),
        "sft": float(sft_loss.item()),
    }


@torch.no_grad()
def evaluate_grpo_val(model, val_items: list[dict], G: int, dev: str, seed: int = 123):
    """Evaluate unmasked Stage 2 rollouts on held-out validation pieces."""
    g_rng = torch.Generator(device=dev)
    g_rng.manual_seed(seed)
    all_r = []
    comp_sums: dict[str, float] = {}
    n_tot = 0
    for it in val_items:
        roll = rollout_skeleton_group(model, it, G, dev, temp=0.85, top_p=0.95, g_rng=g_rng)
        all_r.extend(roll["rewards"].tolist())
        for c in roll["comps"]:
            for k, v in c.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
            n_tot += 1
    out = {"reward": round(float(np.mean(all_r)), 4)}
    for k, v in comp_sums.items():
        out[k] = round(v / max(1, n_tot), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/models/skeleton_v3.pt")
    ap.add_argument("--out", default="data/models/skeleton_v4_grpo.pt")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--gen-beats", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--sft-alpha", type=float, default=0.08)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = _repo_root()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model, ck = load_skeleton_model(root / args.base, dev)
    ref_model = copy.deepcopy(model).eval()
    for p_param in ref_model.parameters():
        p_param.requires_grad_(False)
    ctx = int(model.ctx)

    # Load Baroque corpus & beat data (train & val splits only — test held out!)
    t0 = time.time()
    corpus = load_corpus(root, baroque=True, labels=True)
    train_pairs, val_pairs = [], []
    train_weights = []
    for p in corpus:
        if p["split"] not in ("train", "validation"):
            continue
        bd = piece_beat_data(p)
        if bd["n_beats"] < args.gen_beats + 10:
            continue
        if p["split"] == "train":
            train_pairs.append((p, bd))
            w = 2.5 if p.get("corpus") == "fugue" else (0.5 if p.get("corpus") == "chorale" else 1.0)
            train_weights.append(w)
        else:
            val_pairs.append((p, bd))
    train_probs = np.array(train_weights, dtype=np.float64)
    train_probs /= train_probs.sum()

    # Fixed validation set (20 held-out val fugue/Baroque openings)
    val_rng = np.random.default_rng(7)
    val_fugues = [(p, bd) for p, bd in val_pairs if p.get("corpus") == "fugue"]
    val_pool = (val_fugues + val_pairs)[:24]
    val_items = []
    for p, bd in val_pool:
        it = _prepare_prompt(p, bd, ctx, args.gen_beats, val_rng, shift=0)
        if it is not None:
            val_items.append(it)
        if len(val_items) >= 16:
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

    # Baseline evaluation at step 0 (unmasked!)
    base_val = evaluate_grpo_val(model, val_items, G=4, dev=dev)
    log({"event": "start", "stage": "skeleton_grpo", "base": args.base,
         "train_pieces": len(train_pairs), "val_prompts": len(val_items),
         "weights": DEFAULT_SKEL_WEIGHTS, "val_step0": base_val})

    best_val = base_val["reward"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with 20-step warmup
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
                if not _shift_ok_skel(p, bd, sh):
                    sh = 0
                item = _prepare_prompt(p, bd, ctx, args.gen_beats, rng, shift=sh)
                if item is not None:
                    break
            if item is None:
                continue

            roll = rollout_skeleton_group(
                model, item, args.group_size, dev, args.temp, args.top_p, g_rng
            )
            model.train()
            loss, info = grpo_loss_for_group(
                model, ref_model, roll, item, dev,
                args.clip_eps, args.kl_beta, args.sft_alpha,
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
            val_m = evaluate_grpo_val(model, val_items, G=4, dev=dev)
            improved = val_m["reward"] > best_val
            if improved:
                best_val = val_m["reward"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ck_out = dict(ck)
                ck_out["state"] = best_state
                ck_out["grpo"] = {"base": args.base, "step": step, "val": val_m, "base_val": base_val}
                torch.save(ck_out, out_path)
            log({"event": "eval", "step": step, "val": val_m, "best_val": round(best_val, 4), "saved": improved})

    # Always ensure output checkpoint exists
    if not out_path.exists():
        ck_out = dict(ck)
        ck_out["state"] = best_state
        ck_out["grpo"] = {"base": args.base, "step": args.steps, "val": base_val, "base_val": base_val}
        torch.save(ck_out, out_path)
    log({"event": "done", "best_val": round(best_val, 4), "base_val": base_val["reward"], "out": str(out_path)})
    log_f.close()


if __name__ == "__main__":
    main()
