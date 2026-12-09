"""Train Stage 3: Anticipatory-Interleaved 16th-Note Diminution Transformer.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.train_diminution \
        --config config/diminution_v1.yaml

Trains on all ~900+ polyphonic Baroque pieces using automatically extracted
beat skeletons (`skeleton.py`) interleaved 1 bar ahead of each 16th-note bar:

    [PREFIX + SUBJ] [SKEL bar k0] [SKEL bar k0+1] [MUSIC bar k0] [SKEL bar k0+2] [MUSIC bar k0+1] ...

Loss is computed strictly on [MUSIC] tokens. Evaluating with vs. without
skeleton conditioning directly measures how strongly Stage 3 uses the skeleton!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .encode import (MIDI_HI, MIDI_LO, NOTE0, SEG, STOI, VOCAB, load_corpus,
                     prefix_tokens)
from .model_diminution import (CUR_FEATURES, NEXT_FEATURES,
                               NEXT_FEATURES_RROLE, SEG_SKEL,
                               DiminutionGenerator)
from .rhythm_roles import extract_rhythm_roles
from .skeleton import N_ATTRS, N_NOTES, diminution_order, piece_beat_data
from .train import _data_hash, _git_sha, _repo_root, _shift_ok


def _bar_skel_chunk(p: dict, bd: dict, bar_idx: int, plan: bool, voice_order="top_down",
                    next_features: dict | None = None, use_rrole: bool = True):
    """Build [SKEL bar bar_idx] chunk: (tok, attr, cur_f, next_f, loss)."""
    nf_spec = next_features or NEXT_FEATURES
    b0, b1 = bd["bar_beats"][bar_idx]
    nb = b1 - b0
    nv = int(p["nv"])
    order = diminution_order(nv, voice_order)
    L = nb * nv
    tok = bd["skel_tok"][b0:b1, order].reshape(-1).astype(np.int64)
    attr = bd["skel_attr"][b0:b1, order].reshape(-1).astype(np.int64)

    cur_f = {
        "seg": np.full(L, SEG_SKEL, dtype=np.int64),
        "voice": np.tile(np.array(order) + 1, nb),
        "bar": np.repeat(bd["feats_b"]["bar"][b0:b1], nv),
        "beat": np.repeat(bd["feats_b"]["beat"][b0:b1], nv),
        "sub": np.zeros(L, dtype=np.int64),
    }
    next_f = {k: np.zeros(L, dtype=np.int64) for k in nf_spec}
    next_f["voice"][:] = cur_f["voice"]
    next_f["bar"][:] = cur_f["bar"]
    next_f["beat"][:] = cur_f["beat"]
    next_f["prog"][:] = np.repeat(bd["feats_b"]["prog"][b0:b1], nv)
    if plan:
        next_f["key"][:] = np.repeat(bd["feats_b"]["key"][b0:b1], nv)
        if p.get("has_plan"):
            next_f["role"][:] = bd["role_b"][b0:b1, order].reshape(-1)
    if "rhythm_role" in nf_spec and use_rrole and "rhythm_role" in p:
        s0_b = int(bd["starts"][b0])
        next_f["rhythm_role"][:] = np.tile(p["rhythm_role"][s0_b, order].astype(np.int64), nb)
    loss = np.zeros(L, dtype=bool)
    return tok, attr, cur_f, next_f, loss


def _bar_music_chunk(p: dict, bd: dict, bar_idx: int, plan: bool, voice_order="top_down",
                     next_features: dict | None = None, use_rrole: bool = True):
    """Build [MUSIC bar bar_idx] chunk: (tok, attr, cur_f, next_f, loss)."""
    nf_spec = next_features or NEXT_FEATURES
    b0, b1 = bd["bar_beats"][bar_idx]
    s0 = int(bd["starts"][b0])
    s1 = int(bd["ends"][b1 - 1])
    ns = s1 - s0
    nv = int(p["nv"])
    order = diminution_order(nv, voice_order)
    L = ns * nv
    tok = p["grid"][s0:s1, order].reshape(-1).astype(np.int64)
    attr = np.zeros(L, dtype=np.int64)

    cur_f = {
        "seg": np.full(L, SEG["music"], dtype=np.int64),
        "voice": np.tile(np.array(order) + 1, ns),
        "bar": np.repeat(p["feats"]["bar"][s0:s1].astype(np.int64), nv),
        "beat": np.repeat(p["feats"]["beat"][s0:s1].astype(np.int64), nv),
        "sub": np.repeat(p["feats"]["sub"][s0:s1].astype(np.int64), nv),
    }
    next_f = {k: np.zeros(L, dtype=np.int64) for k in nf_spec}
    next_f["voice"][:] = cur_f["voice"]
    next_f["bar"][:] = cur_f["bar"]
    next_f["beat"][:] = cur_f["beat"]
    next_f["sub"][:] = cur_f["sub"]
    next_f["prog"][:] = np.repeat(p["feats"]["prog"][s0:s1].astype(np.int64), nv)
    if plan:
        for k in ("key", "next_key", "to_key"):
            if k in p:
                next_f[k][:] = np.repeat(p[k][s0:s1].astype(np.int64), nv)
        if p.get("cad_from") == "detected":
            for k in ("to_cad", "cad_key", "pedal"):
                next_f[k][:] = np.repeat(p[k][s0:s1].astype(np.int64), nv)
    if plan and p.get("has_plan"):
        next_f["role"][:] = p["role"][s0:s1, order].reshape(-1).astype(np.int64)
        next_f["pnote"][:] = p["pnote"][s0:s1, order].reshape(-1).astype(np.int64)
        next_f["epc"][:] = p["epc"][s0:s1, order].reshape(-1).astype(np.int64)
        for k in ("to_cad", "cad_key", "pedal"):
            next_f[k][:] = np.repeat(p[k][s0:s1].astype(np.int64), nv)
    if "rhythm_role" in nf_spec and use_rrole and "rhythm_role" in p:
        next_f["rhythm_role"][:] = p["rhythm_role"][s0:s1, order].reshape(-1).astype(np.int64)
    loss = np.ones(L, dtype=bool)
    return tok, attr, cur_f, next_f, loss


def build_diminution_sequence(p: dict, bd: dict, start_bar: int, ctx: int,
                              shift: int, use_skel: bool = True,
                              plan: bool = True, voice_order="top_down",
                              next_features: dict | None = None,
                              use_rrole: bool = True):
    """Build interleaved [PREFIX] + [SKEL k] [SKEL k+1] [MUSIC k] ... sequence.

    Returns (seq, seq_attr, cur_feats, next_feats, loss_mask, bars_consumed).
    """
    nf_spec = next_features or NEXT_FEATURES
    tonic = (int(p["tonic"]) + shift) % 12
    use_plan = plan and bool(p.get("has_plan"))
    pre = prefix_tokens(p, tonic, use_plan)
    pre_seg = [SEG["prefix"]] * len(pre)
    if use_plan and p.get("subject") is not None:
        subj = [int(t) for t in p["subject"]]
        pre += [STOI["SUBJ"]] + subj + [STOI["/SUBJ"]]
        pre_seg += [SEG["subject"]] * (len(subj) + 2)
    pre += [STOI["<SEP>"]]
    pre_seg += [SEG["prefix"]]

    chunks = []
    # Prefix chunk
    Lp = len(pre)
    pre_cur = {k: np.zeros(Lp, dtype=np.int64) for k in CUR_FEATURES}
    pre_cur["seg"][:] = pre_seg
    pre_next = {k: np.zeros(Lp, dtype=np.int64) for k in nf_spec}
    chunks.append((
        np.array(pre, dtype=np.int64),
        np.zeros(Lp, dtype=np.int64),
        pre_cur,
        pre_next,
        np.zeros(Lp, dtype=bool),
    ))
    total = Lp
    n_bars = len(bd["bar_beats"])
    max_len = ctx + 1

    # Emit [SKEL start_bar] first so bar start_bar sees its own skeleton + next bar's skeleton
    if use_skel and start_bar < n_bars:
        ch = _bar_skel_chunk(p, bd, start_bar, plan, voice_order, nf_spec, use_rrole)
        if total + len(ch[0]) <= max_len:
            chunks.append(ch)
            total += len(ch[0])

    bars_done = 0
    for k in range(start_bar, n_bars):
        # 1-bar lookahead skeleton
        if use_skel and k + 1 < n_bars:
            ch_s = _bar_skel_chunk(p, bd, k + 1, plan, voice_order, nf_spec, use_rrole)
            if total + len(ch_s[0]) > max_len:
                break
            chunks.append(ch_s)
            total += len(ch_s[0])
        ch_m = _bar_music_chunk(p, bd, k, plan, voice_order, nf_spec, use_rrole)
        if total + len(ch_m[0]) > max_len:
            # Partial bar only if zero bars fit so far (very long bar edge case)
            if bars_done == 0:
                rem = max_len - total
                if rem > 1:
                    chunks.append((
                        ch_m[0][:rem], ch_m[1][:rem],
                        {fk: fv[:rem] for fk, fv in ch_m[2].items()},
                        {fk: fv[:rem] for fk, fv in ch_m[3].items()},
                        ch_m[4][:rem],
                    ))
                    bars_done = 1
            break
        chunks.append(ch_m)
        total += len(ch_m[0])
        bars_done += 1

    seq = np.concatenate([c[0] for c in chunks])
    seq_attr = np.concatenate([c[1] for c in chunks])
    cur_feats = {k: np.concatenate([c[2][k] for c in chunks]) for k in CUR_FEATURES}
    next_feats = {k: np.concatenate([c[3][k] for c in chunks]) for k in nf_spec}
    loss = np.concatenate([c[4] for c in chunks])

    if shift:
        notes = (seq >= NOTE0) & (seq < NOTE0 + N_NOTES)
        seq = np.where(notes, np.clip(seq + shift, NOTE0, NOTE0 + N_NOTES - 1), seq)
        next_feats["pnote"] = np.where(
            next_feats["pnote"] >= 2,
            np.clip(next_feats["pnote"] + shift, 2, 2 + N_NOTES - 1),
            next_feats["pnote"],
        )

    return seq, seq_attr, cur_feats, next_feats, loss, max(1, bars_done)


def collate_dim(items, ctx: int, dev, next_features: dict | None = None):
    nf_spec = next_features or (items[0][3] if items else NEXT_FEATURES)
    b = len(items)
    x = torch.full((b, ctx), STOI["<PAD>"], dtype=torch.long)
    xa = torch.zeros((b, ctx), dtype=torch.long)
    y = torch.full((b, ctx), -100, dtype=torch.long)
    cur_fx = {k: torch.zeros((b, ctx), dtype=torch.long) for k in CUR_FEATURES}
    next_fx = {k: torch.zeros((b, ctx), dtype=torch.long) for k in nf_spec}

    for i, (seq, attr, cf, nf, loss, _) in enumerate(items):
        n = min(len(seq) - 1, ctx)
        x[i, :n] = torch.from_numpy(seq[:n])
        xa[i, :n] = torch.from_numpy(attr[:n])
        tgt = torch.from_numpy(seq[1:n + 1]).clone()
        tgt[~torch.from_numpy(loss[1:n + 1])] = -100
        y[i, :n] = tgt
        for k in CUR_FEATURES:
            cur_fx[k][i, :n] = torch.from_numpy(cf[k][:n])      # token i's OWN coordinates
        for k in nf_spec:
            next_fx[k][i, :n] = torch.from_numpy(nf[k][1:n + 1])  # token i+1's target features

    return (
        x.to(dev, non_blocking=True),
        xa.to(dev, non_blocking=True),
        {k: v.to(dev, non_blocking=True) for k, v in cur_fx.items()},
        {k: v.to(dev, non_blocking=True) for k, v in next_fx.items()},
        y.to(dev, non_blocking=True),
    )


@torch.no_grad()
def evaluate_dim(model, pairs, ctx: int, dev: str, use_skel: bool = True,
                 plan: bool = True, bs: int = 8, free_only: bool = False,
                 next_features: dict | None = None, use_rrole: bool = True):
    nf_spec = next_features or ({k: emb.num_embeddings for k, emb in model.next_feat.items()})
    model.eval()
    items = []
    for p, bd in pairs:
        k = 0
        n_bars = len(bd["bar_beats"])
        while k < n_bars:
            seq, attr, cf, nf, loss, done = build_diminution_sequence(
                p, bd, k, ctx, 0, use_skel=use_skel, plan=plan,
                voice_order=model.voice_order, next_features=nf_spec, use_rrole=use_rrole,
            )
            if free_only:
                loss = loss & (nf["pnote"] == 0)
            items.append((seq, attr, cf, nf, loss, done))
            k += done

    nll = n = 0.0
    for i in range(0, len(items), bs):
        x, xa, cfx, nfx, y = collate_dim(items[i:i + bs], ctx, dev, next_features=nf_spec)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            logits = model(x, xa, cfx, nfx)
        l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                            y.reshape(-1), ignore_index=-100, reduction="sum")
        nll += l.item()
        n += int((y != -100).sum())
    model.train()
    return math.exp(nll / max(1, n)), int(n)


def train_diminution(cfg: dict, root: Path | None = None) -> dict:
    root = root or _repo_root()
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.time()
    pieces = load_corpus(root, baroque=cfg.get("baroque", True),
                         labels=cfg.get("labels", True),
                         exclude_sources=tuple(cfg.get("exclude_sources", ())))
    use_rrole_feat = bool(cfg.get("rhythm_role", False))
    nf_spec = NEXT_FEATURES_RROLE if use_rrole_feat else NEXT_FEATURES

    pairs_all = []
    for p in pieces:
        bd = piece_beat_data(p)
        if use_rrole_feat:
            _, step_rr = extract_rhythm_roles(p["grid"], bd)
            p["rhythm_role"] = step_rr
        pairs_all.append((p, bd))
    by = {s: [(p, bd) for p, bd in pairs_all if p["split"] == s]
          for s in ("train", "validation", "test")}
    cw = cfg.get("corpus_weight", {})
    tr = [(p, bd) for p, bd in by["train"] if cw.get(p["corpus"], 1.0) > 0.0]
    weights = np.array([p["n_steps"] * p["nv"] * cw.get(p["corpus"], 1.0)
                        for p, _ in tr], dtype=float)
    weights /= weights.sum()

    m = cfg["model"]
    ctx = m["ctx"]
    model = DiminutionGenerator(len(VOCAB), m["d"], m["layers"], m["heads"],
                                ctx, m["dropout"], next_features=nf_spec).to(dev)
    model.voice_order = cfg.get("voice_order", "top_down")
    init_from = cfg.get("init_from")
    if init_from:
        ck0 = torch.load(root / init_from, map_location=dev, weights_only=False)
        missing, unexpected = model.load_state_dict(ck0["state"], strict=False)
        for mk in missing:
            if mk.startswith("next_feat.") and mk.endswith(".weight"):
                feat_name = mk.split(".")[1]
                nn_emb = model.next_feat[feat_name]
                torch.nn.init.zeros_(nn_emb.weight)
        print(f"Warm-started from {init_from} (missing={missing}, unexpected={unexpected})", flush=True)
    params = sum(p.numel() for p in model.parameters())
    o = cfg["optim"]
    rrole_mult = float(o.get("rrole_lr_mult", 1.0))
    if rrole_mult != 1.0 and "rhythm_role" in model.next_feat:
        rr_ids = {id(p) for p in model.next_feat["rhythm_role"].parameters()}
        param_groups = [
            {"params": [p for p in model.parameters() if id(p) not in rr_ids], "lr_mult": 1.0},
            {"params": list(model.next_feat["rhythm_role"].parameters()), "lr_mult": rrole_mult},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr_mult": 1.0}]
    opt = torch.optim.AdamW(param_groups, lr=o["lr"], betas=(0.9, 0.95),
                            weight_decay=o["weight_decay"])

    def lr_at(step):
        if step < o["warmup"]:
            return o["lr"] * step / max(1, o["warmup"])
        frac = (step - o["warmup"]) / max(1, o["max_steps"] - o["warmup"])
        return o["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))

    out = root / cfg["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log.jsonl")
    log = log_path.open("w")

    def emit(rec):
        rec["t"] = round(time.time() - t0, 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    emit({
        "event": "start", "stage": out.stem, "params": params, "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "train_music_tokens": int(sum(p["n_steps"] * p["nv"] for p, _ in tr)),
        "pieces": {k: len(v) for k, v in by.items()}, "config": cfg,
    })

    best, best_state, bad, stopped_early = float("inf"), None, 0, False
    step = 0
    for step in range(1, o["max_steps"] + 1):
        items = []
        for _ in range(o["batch"]):
            p, bd = tr[rng.choice(len(tr), p=weights)]
            n_bars = len(bd["bar_beats"])
            # Rough estimate of bars fitting in ctx (~1.25x music tokens per bar)
            avg_bar_toks = max(1, int(1.25 * (p["n_steps"] * p["nv"]) / max(1, n_bars)))
            room_bars = max(1, (ctx - 140) // avg_bar_toks)
            start_bar = int(rng.integers(0, max(1, n_bars - room_bars // 2)))
            shift = int(rng.integers(-5, 7))
            if not _shift_ok(p, shift):
                shift = 0
            use_skel = rng.random() >= cfg.get("skel_dropout", 0.08)
            plan = rng.random() >= cfg.get("plan_dropout", 0.15)
            use_rrole = use_rrole_feat and (rng.random() >= cfg.get("rhythm_role_dropout", 0.15))
            items.append(build_diminution_sequence(p, bd, start_bar, ctx, shift,
                                                   use_skel=use_skel, plan=plan,
                                                   voice_order=model.voice_order,
                                                   next_features=nf_spec,
                                                   use_rrole=use_rrole))

        x, xa, cfx, nfx, y = collate_dim(items, ctx, dev, next_features=nf_spec)
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g.get("lr_mult", 1.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model(x, xa, cfx, nfx)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                               y.reshape(-1), ignore_index=-100)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % cfg["log_every"] == 0:
            emit({"event": "train", "step": step, "loss": round(loss.item(), 4),
                  "lr": round(lr_at(step), 6)})
        if step % cfg["eval_every"] == 0 or step == o["max_steps"]:
            vppl, vn = evaluate_dim(model, by["validation"], ctx, dev, use_skel=True,
                                    next_features=nf_spec, use_rrole=use_rrole_feat)
            fug_val = [(p, bd) for p, bd in by["validation"] if p["corpus"] == "fugue"]
            wtc_val = [(p, bd) for p, bd in by["validation"] if p["piece_id"].startswith("bach_wtc")]
            rec = {"event": "eval", "step": step, "val_ppl": round(vppl, 4),
                   "val_tokens": vn, "train_loss": round(loss.item(), 4)}
            sel_metric = vppl
            if fug_val:
                fp_s, _ = evaluate_dim(model, fug_val, ctx, dev, use_skel=True,
                                       next_features=nf_spec, use_rrole=use_rrole_feat)
                rec["val_fugue_ppl_skel"] = round(fp_s, 4)
                if cfg.get("val_on_fugues", False):
                    sel_metric = fp_s
            if wtc_val:
                wp_s, _ = evaluate_dim(model, wtc_val, ctx, dev, use_skel=True, free_only=True,
                                       next_features=nf_spec, use_rrole=use_rrole_feat)
                wp_n, _ = evaluate_dim(model, wtc_val, ctx, dev, use_skel=False, free_only=True,
                                       next_features=nf_spec, use_rrole=use_rrole_feat)
                rec["val_wtc_free_skel"] = round(wp_s, 4)
                rec["val_wtc_free_noskel"] = round(wp_n, 4)
                if use_rrole_feat:
                    wp_nr, _ = evaluate_dim(model, wtc_val, ctx, dev, use_skel=True, free_only=True,
                                            next_features=nf_spec, use_rrole=False)
                    rec["val_wtc_free_norrole"] = round(wp_nr, 4)
            emit(rec)
            if sel_metric < best - 1e-4:
                best, bad = sel_metric, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    stopped_early = True
                    emit({"event": "early_stop", "step": step, "best_val_ppl": round(best, 4)})
                    break

    model.load_state_dict(best_state)
    final = {}
    for name, ps in (("validation", by["validation"]), ("test", by["test"])):
        final[f"{name}_ppl_skel"] = round(evaluate_dim(model, ps, ctx, dev, use_skel=True,
                                                       next_features=nf_spec, use_rrole=use_rrole_feat)[0], 4)
        final[f"{name}_ppl_noskel"] = round(evaluate_dim(model, ps, ctx, dev, use_skel=False,
                                                         next_features=nf_spec, use_rrole=use_rrole_feat)[0], 4)
        fug = [(p, bd) for p, bd in ps if p["corpus"] == "fugue"]
        if fug:
            final[f"{name}_fugue_ppl_skel"] = round(evaluate_dim(model, fug, ctx, dev, use_skel=True,
                                                                 next_features=nf_spec, use_rrole=use_rrole_feat)[0], 4)
            if use_rrole_feat:
                final[f"{name}_fugue_ppl_norrole"] = round(evaluate_dim(model, fug, ctx, dev, use_skel=True,
                                                                        next_features=nf_spec, use_rrole=False)[0], 4)
        wtc = [(p, bd) for p, bd in ps if p["piece_id"].startswith("bach_wtc")]
        if wtc:
            final[f"{name}_wtc_free_skel"] = round(evaluate_dim(model, wtc, ctx, dev, use_skel=True, free_only=True,
                                                                next_features=nf_spec, use_rrole=use_rrole_feat)[0], 4)
            final[f"{name}_wtc_free_noskel"] = round(evaluate_dim(model, wtc, ctx, dev, use_skel=False, free_only=True,
                                                                  next_features=nf_spec, use_rrole=use_rrole_feat)[0], 4)
            if use_rrole_feat:
                final[f"{name}_wtc_free_norrole"] = round(evaluate_dim(model, wtc, ctx, dev, use_skel=True, free_only=True,
                                                                       next_features=nf_spec, use_rrole=False)[0], 4)

    torch.save({
        "state": model.state_dict(), "config": cfg, "vocab": VOCAB,
        "cur_features": CUR_FEATURES, "next_features": nf_spec,
        "n_attrs": N_ATTRS, "params": params, "steps_run": step,
        "stopped_early": stopped_early, "best_val_ppl": best,
        "final": final, "data_hash": _data_hash(pieces), "git_sha": _git_sha(root),
    }, out)
    emit({"event": "done", "steps_run": step, "stopped_early": stopped_early,
          "best_val_ppl": round(best, 4), **final, "checkpoint": str(out)})
    log.close()
    return final


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/diminution_v1.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = _repo_root()
    cfg = yaml.safe_load((root / args.config).read_text())
    if args.max_steps:
        cfg["optim"]["max_steps"] = args.max_steps
    if args.out:
        cfg["out"] = args.out
    train_diminution(cfg, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
