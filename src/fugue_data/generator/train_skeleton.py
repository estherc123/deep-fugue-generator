"""Train Stage 2: Beat-Level Contrapuntal Skeleton Transformer.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.train_skeleton \
        --config config/skeleton_v1.yaml

Trains on all ~900+ polyphonic Baroque pieces (fugues + chorales + inventions +
suites + Corelli/Couperin/Scarlatti) with random transposition (-5..+6),
Bass-first voice ordering, full-piece beat-level context (ctx=2048 fits 98.5%
of pieces in one window), and exact joint NLL over (pitch, attr).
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
from .model_skeleton import SkeletonGenerator
from .skeleton import (N_ATTRS, N_NOTES, SKEL_FEATURES, bass_first_order,
                       piece_beat_data)
from .train import _data_hash, _git_sha, _repo_root


def _shift_ok_skel(p: dict, bd: dict, shift: int) -> bool:
    tok = bd["skel_tok"]
    notes = tok[(tok >= NOTE0) & (tok < NOTE0 + N_NOTES)]
    if bd["subject_b"] is not None:
        sn = bd["subject_b"][(bd["subject_b"] >= NOTE0) & (bd["subject_b"] < NOTE0 + N_NOTES)]
        notes = np.concatenate([notes, sn])
    if not len(notes):
        return True
    lo, hi = int(notes.min()) + shift, int(notes.max()) + shift
    return lo >= NOTE0 and hi < NOTE0 + N_NOTES


def _beat_arrays(p: dict, bd: dict, plan: bool, local_key: bool = True,
                 chords: bool = True):
    """Flatten beat-level piece into Bass-first (tok, attr, feats)."""
    B, nv = bd["n_beats"], int(p["nv"])
    order = bass_first_order(nv)
    # Reorder columns from [0..nv-1] to Bass-first [nv-1, 0, 1, .., nv-2]
    tok = bd["skel_tok"][:, order].reshape(-1).astype(np.int64)
    attr = bd["skel_attr"][:, order].reshape(-1).astype(np.int64)
    f = {k: np.zeros(B * nv, dtype=np.int64) for k in SKEL_FEATURES}
    # Canonical voice id (1 = soprano .. nv = bass)
    f["voice"][:] = np.tile(np.array([v + 1 for v in order], dtype=np.int64), B)
    for k in ("beat", "bar", "prog"):
        f[k][:] = np.repeat(bd["feats_b"][k], nv)
    f["seg"][:] = SEG["music"]

    if plan:
        for k in ("key", "next_key", "to_key", "area", "next_area", "to_area"):
            if k in bd["feats_b"] and (local_key or k.endswith("area")):
                f[k][:] = np.repeat(bd["feats_b"][k], nv)
        if chords:
            for k in ("chord", "next_chord", "bass"):
                if k in bd["feats_b"]:
                    f[k][:] = np.repeat(bd["feats_b"][k], nv)
        f["seq"][:] = bd["seq_b"][:, order].reshape(-1)
        f["active"][:] = bd["active_b"][:, order].reshape(-1)
        if p.get("cad_from") == "detected":
            for k in ("to_cad", "cad_key", "pedal"):
                f[k][:] = np.repeat(bd["feats_b"][k], nv)
    if plan and p.get("has_plan"):
        f["role"][:] = bd["role_b"][:, order].reshape(-1)
        f["pnote"][:] = bd["pnote_b"][:, order].reshape(-1)
        f["pattr"][:] = bd["pattr_b"][:, order].reshape(-1)
        f["epc"][:] = bd["epc_b"][:, order].reshape(-1)
        for k in ("to_entry", "to_cad", "cad_key", "pedal"):
            f[k][:] = np.repeat(bd["feats_b"][k], nv)
    return tok, attr, f


def build_skeleton_sequence(p: dict, bd: dict, start_beat: int, ctx: int,
                            shift: int, plan: bool, local_key: bool = True,
                            mem: float = 0.0, chords: bool = True):
    """Build (tok, attr, feats, loss_mask) of length <= ctx + 1."""
    tonic = (int(p["tonic"]) + shift) % 12
    use_plan = plan and bool(p.get("has_plan"))
    pre = prefix_tokens(p, tonic, use_plan)
    pre_seg = [SEG["prefix"]] * len(pre)
    if use_plan and bd["subject_b"] is not None:
        subj = [int(t) for t in bd["subject_b"]]
        pre += [STOI["SUBJ"]] + subj + [STOI["/SUBJ"]]
        pre_seg += [SEG["subject"]] * (len(subj) + 2)
    pre += [STOI["<SEP>"]]
    pre_seg += [SEG["prefix"]]

    tok, attr, f = _beat_arrays(p, bd, plan, local_key, chords=chords)
    nv = int(p["nv"])
    room = ((ctx + 1 - len(pre)) // nv) * nv
    a = start_beat * nv
    M = int(mem * room / nv) * nv if mem else 0
    if M and a > M:
        sl = np.concatenate([np.arange(M), np.arange(a, min(len(tok), a + room - M))])
    else:
        M = 0
        sl = np.arange(a, min(len(tok), a + room))

    seq = np.concatenate([np.array(pre, dtype=np.int64), tok[sl]])
    seq_attr = np.concatenate([np.zeros(len(pre), dtype=np.int64), attr[sl]])
    feats = {}
    for k in SKEL_FEATURES:
        pre_f = np.zeros(len(pre), dtype=np.int64)
        if k == "seg":
            pre_f[:] = pre_seg
        feats[k] = np.concatenate([pre_f, f[k][sl]])

    if shift:
        notes = (seq >= NOTE0) & (seq < NOTE0 + N_NOTES)
        seq = np.where(notes, np.clip(seq + shift, NOTE0, NOTE0 + N_NOTES - 1), seq)
        feats["pnote"] = np.where(
            feats["pnote"] >= 2,
            np.clip(feats["pnote"] + shift, 2, 2 + N_NOTES - 1),
            feats["pnote"],
        )

    loss = np.zeros(len(seq), dtype=bool)
    loss[len(pre) + M:] = True
    return seq, seq_attr, feats, loss


def collate_skel(items, ctx: int, dev):
    b = len(items)
    x = torch.full((b, ctx), STOI["<PAD>"], dtype=torch.long)
    xa = torch.zeros((b, ctx), dtype=torch.long)
    yp = torch.full((b, ctx), -100, dtype=torch.long)
    ya = torch.full((b, ctx), -100, dtype=torch.long)
    fx = {k: torch.zeros((b, ctx), dtype=torch.long) for k in SKEL_FEATURES}

    for i, (seq, attr, feats, loss) in enumerate(items):
        n = min(len(seq) - 1, ctx)
        x[i, :n] = torch.from_numpy(seq[:n])
        xa[i, :n] = torch.from_numpy(attr[:n])
        tgt_p = torch.from_numpy(seq[1:n + 1]).clone()
        tgt_a = torch.from_numpy(attr[1:n + 1]).clone()
        lm = torch.from_numpy(loss[1:n + 1])
        tgt_p[~lm] = -100
        # Attribute loss only on sounding notes where loss_mask is True
        sounding = lm & (tgt_p >= NOTE0) & (tgt_p < NOTE0 + N_NOTES)
        tgt_a[~sounding] = -100
        yp[i, :n] = tgt_p
        ya[i, :n] = tgt_a
        for k in SKEL_FEATURES:
            fx[k][i, :n] = torch.from_numpy(feats[k][1:n + 1])

    return (
        x.to(dev, non_blocking=True),
        xa.to(dev, non_blocking=True),
        {k: v.to(dev, non_blocking=True) for k, v in fx.items()},
        yp.to(dev, non_blocking=True),
        ya.to(dev, non_blocking=True),
    )


@torch.no_grad()
def evaluate_skel(model, pairs, ctx: int, dev: str, plan: bool = True, bs: int = 16,
                  free_only: bool = False):
    model.eval()
    items = []
    for p, bd in pairs:
        b = 0
        nv = int(p["nv"])
        order = bass_first_order(nv)
        pnote_flat = bd["pnote_b"][:, order].reshape(-1)
        while b < bd["n_beats"]:
            seq, attr, feats, loss = build_skeleton_sequence(
                p, bd, b, ctx, 0, plan, mem=getattr(model, "mem", 0.0)
            )
            used_tok = int(loss.sum())
            if free_only:
                a = b * nv
                pn = pnote_flat[a:a + used_tok]
                loss[len(seq) - used_tok:] &= (pn == 0)
            items.append((seq, attr, feats, loss))
            b += max(1, used_tok // nv)

    nll_p = n_p = nll_a = n_a = 0.0
    for i in range(0, len(items), bs):
        x, xa, fx, yp, ya = collate_skel(items[i:i + bs], ctx, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            plog, alog = model(x, xa, fx, target_pitch=yp)
        lp = F.cross_entropy(plog.float().reshape(-1, plog.size(-1)), yp.reshape(-1),
                             ignore_index=-100, reduction="sum")
        la = F.cross_entropy(alog.float().reshape(-1, alog.size(-1)), ya.reshape(-1),
                             ignore_index=-100, reduction="sum")
        nll_p += lp.item()
        n_p += int((yp != -100).sum())
        nll_a += la.item()
        n_a += int((ya != -100).sum())
    model.train()
    ppl_p = math.exp(nll_p / max(1, n_p))
    ppl_a = math.exp(nll_a / max(1, n_a))
    joint_nll = (nll_p + nll_a) / max(1, n_p)
    return {"pitch_ppl": ppl_p, "attr_ppl": ppl_a, "joint_nll": joint_nll,
            "n_pitch": int(n_p), "n_attr": int(n_a)}


def train_skeleton(cfg: dict, root: Path | None = None) -> dict:
    root = root or _repo_root()
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.time()
    pieces = load_corpus(root, baroque=cfg.get("baroque", True),
                         labels=cfg.get("labels", True),
                         exclude_sources=tuple(cfg.get("exclude_sources", ())))
    pairs_all = [(p, piece_beat_data(p)) for p in pieces]
    by = {s: [(p, bd) for p, bd in pairs_all if p["split"] == s]
          for s in ("train", "validation", "test")}
    tr = by["train"]
    cw = cfg.get("corpus_weight", {})
    weights = np.array([bd["n_beats"] * p["nv"] * cw.get(p["corpus"], 1.0)
                        for p, bd in tr], dtype=float)
    weights /= weights.sum()

    m = cfg["model"]
    ctx = m["ctx"]
    model = SkeletonGenerator(len(VOCAB), m["d"], m["layers"], m["heads"],
                              ctx, m["dropout"]).to(dev)
    model.mem = cfg.get("memory", 0.0)
    params = sum(p.numel() for p in model.parameters())
    o = cfg["optim"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], betas=(0.9, 0.95),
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
        "event": "start", "stage": "skeleton_v1", "params": params, "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "train_beat_tokens": int(sum(bd["n_beats"] * p["nv"] for p, bd in tr)),
        "pieces": {k: len(v) for k, v in by.items()}, "config": cfg,
    })

    best, best_state, bad, stopped_early = float("inf"), None, 0, False
    step = 0
    for step in range(1, o["max_steps"] + 1):
        items = []
        for _ in range(o["batch"]):
            p, bd = tr[rng.choice(len(tr), p=weights)]
            room_beats = max(1, (ctx - 100) // int(p["nv"]))
            if bd["n_beats"] <= room_beats:
                start = 0
            else:
                start = int(rng.integers(0, max(1, bd["n_beats"] - room_beats // 2)))
            shift = int(rng.integers(-5, 7))
            if not _shift_ok_skel(p, bd, shift):
                shift = 0
            plan = rng.random() >= cfg.get("plan_dropout", 0.15)
            chords = rng.random() >= cfg.get("chord_dropout", 0.10)
            lk = rng.random() >= cfg.get("key_dropout", 0.20)
            mm = cfg.get("memory", 0.0) if rng.random() < cfg.get("memory_p", 1.0) else 0.0
            items.append(build_skeleton_sequence(p, bd, start, ctx, shift, plan, lk, mem=mm, chords=chords))

        x, xa, fx, yp, ya = collate_skel(items, ctx, dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            plog, alog = model(x, xa, fx, target_pitch=yp)
        ls = float(cfg.get("label_smoothing", 0.0))
        lp = F.cross_entropy(plog.float().reshape(-1, plog.size(-1)), yp.reshape(-1),
                             ignore_index=-100, label_smoothing=ls)
        la = F.cross_entropy(alog.float().reshape(-1, alog.size(-1)), ya.reshape(-1),
                             ignore_index=-100, label_smoothing=ls)
        loss = lp + la

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % cfg["log_every"] == 0:
            emit({"event": "train", "step": step, "loss": round(loss.item(), 4),
                  "loss_p": round(lp.item(), 4), "loss_a": round(la.item(), 4),
                  "lr": round(lr_at(step), 6)})
        if step % cfg["eval_every"] == 0 or step == o["max_steps"]:
            ev = evaluate_skel(model, by["validation"], ctx, dev)
            wtc_val = [(p, bd) for p, bd in by["validation"] if p["piece_id"].startswith("bach_wtc")]
            ev_wtc = evaluate_skel(model, wtc_val, ctx, dev, free_only=True) if wtc_val else None
            rec = {
                "event": "eval", "step": step,
                "val_joint_nll": round(ev["joint_nll"], 4),
                "val_pitch_ppl": round(ev["pitch_ppl"], 4),
                "val_attr_ppl": round(ev["attr_ppl"], 4),
                "train_loss": round(loss.item(), 4),
            }
            if ev_wtc:
                rec["val_wtc_free_pitch_ppl"] = round(ev_wtc["pitch_ppl"], 4)
                rec["val_wtc_free_attr_ppl"] = round(ev_wtc["attr_ppl"], 4)
            emit(rec)
            if ev["joint_nll"] < best - 1e-4:
                best, bad = ev["joint_nll"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    stopped_early = True
                    emit({"event": "early_stop", "step": step, "best_val_joint_nll": round(best, 4)})
                    break

    model.load_state_dict(best_state)
    final = {}
    for name, ps in (("validation", by["validation"]), ("test", by["test"])):
        ev = evaluate_skel(model, ps, ctx, dev)
        final[f"{name}_joint_nll"] = round(ev["joint_nll"], 4)
        final[f"{name}_pitch_ppl"] = round(ev["pitch_ppl"], 4)
        final[f"{name}_attr_ppl"] = round(ev["attr_ppl"], 4)
        for corpus in ("fugue", "chorale", "other"):
            sub = [(p, bd) for p, bd in ps if p["corpus"] == corpus]
            if sub:
                ec = evaluate_skel(model, sub, ctx, dev)
                final[f"{name}_pitch_ppl_{corpus}"] = round(ec["pitch_ppl"], 4)
        wtc = [(p, bd) for p, bd in ps if p["piece_id"].startswith("bach_wtc")]
        if wtc:
            ew = evaluate_skel(model, wtc, ctx, dev, free_only=True)
            ew_np = evaluate_skel(model, wtc, ctx, dev, plan=False, free_only=True)
            final[f"{name}_wtc_free_pitch_ppl"] = round(ew["pitch_ppl"], 4)
            final[f"{name}_wtc_free_attr_ppl"] = round(ew["attr_ppl"], 4)
            final[f"{name}_wtc_free_noplan_pitch_ppl"] = round(ew_np["pitch_ppl"], 4)

    torch.save({
        "state": model.state_dict(), "config": cfg, "vocab": VOCAB,
        "features": SKEL_FEATURES, "n_attrs": N_ATTRS, "params": params,
        "steps_run": step, "stopped_early": stopped_early,
        "best_val_joint_nll": best, "final": final,
        "data_hash": _data_hash(pieces), "git_sha": _git_sha(root),
    }, out)
    emit({"event": "done", "steps_run": step, "stopped_early": stopped_early,
          "best_val_joint_nll": round(best, 4), **final, "checkpoint": str(out)})
    log.close()
    return final


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/skeleton_v1.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = _repo_root()
    cfg = yaml.safe_load((root / args.config).read_text())
    if args.max_steps:
        cfg["optim"]["max_steps"] = args.max_steps
    if args.out:
        cfg["out"] = args.out
    train_skeleton(cfg, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
