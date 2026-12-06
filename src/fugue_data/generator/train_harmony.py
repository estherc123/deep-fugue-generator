"""Train the Stage 1.5 Neural Bach Phrase Chord Generator (`BachPhraseHarmonyNet` v3).

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.train_harmony \
        --epochs 30 --out data/models/harmony_bach_v3.pt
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
from torch.utils.data import DataLoader, Dataset

from .bach_phrase_dataset import N_STATES, id_to_state
from .model_harmony import BOS_CHORD, CTX_LEN, MAX_PHRASE_LEN, PAD_CHORD, BachPhraseHarmonyNet

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "data" / "bach_phrases" / "phrases.pt"
DEFAULT_OUT = ROOT / "data" / "models" / "harmony_bach_v3.pt"


def _bits_to_vec(masks: np.ndarray) -> np.ndarray:
    L = len(masks)
    out = np.zeros((L, 12), dtype=np.float32)
    for b in range(12):
        out[:, b] = ((masks >> b) & 1).astype(np.float32)
    return out


class BachPhraseDataset(Dataset):
    def __init__(self, phrases: list[dict], train: bool = True, pin_mode: str = "random"):
        self.phrases = phrases
        self.train = train
        self.pin_mode = pin_mode  # "random", "none", "top"

    def __len__(self) -> int:
        return len(self.phrases)

    def __getitem__(self, idx: int) -> dict:
        p = self.phrases[idx]
        cids = p["chord_ids"].astype(np.int64)
        L = min(len(cids), MAX_PHRASE_LEN)
        cids = cids[:L]
        key_rel = p["key_rel"][:L].astype(np.int64)
        minor = p["minor"][:L].astype(np.int64)
        beat_pos = p["beat_pos"][:L].astype(np.int64)
        next_key_rel = p["next_key_rel"][:L].astype(np.int64)
        next_minor = p["next_minor"][:L].astype(np.int64)
        dist_to_mod = p["dist_to_mod"][:L].astype(np.int64)
        pedal_pc = p["pedal_pc"][:L].astype(np.int64)

        pin_on = np.zeros((L, 12), dtype=np.float32)
        pin_wk = np.zeros((L, 12), dtype=np.float32)

        def add_voice(on_arr, wk_arr, keep_mask):
            for u in range(L):
                if not keep_mask[u]:
                    continue
                pc = int(on_arr[u])
                if 0 <= pc < 12:
                    pin_on[u, pc] = 1.0
            pin_wk[keep_mask] = np.maximum(pin_wk[keep_mask], _bits_to_vec(wk_arr[:L])[keep_mask])

        if self.pin_mode == "none":
            mode = "none"
        elif self.pin_mode == "top":
            mode = "top_full"
        else:
            r = np.random.random()
            if r < 0.35:
                mode = "none"
            elif r < 0.70:
                mode = "top"
            elif r < 0.90:
                mode = "alt"
            else:
                mode = "both"

        if mode == "top_full":
            add_voice(p["top_on"], p["top_wk"], np.ones(L, dtype=bool))
        elif mode in ("top", "alt", "both"):
            if np.random.random() < 0.55 or L <= 8:
                km = np.ones(L, dtype=bool)
            else:
                span = np.random.randint(max(4, L // 3), L)
                st = np.random.randint(0, L - span + 1)
                km = np.zeros(L, dtype=bool)
                km[st:st + span] = True
            if mode in ("top", "both"):
                add_voice(p["top_on"], p["top_wk"], km)
            if mode in ("alt", "both"):
                add_voice(p["alt_on"], p["alt_wk"], km)

        prev_chord = int(p["prev_chord"])
        prev_chords = p["prev_chords"].astype(np.int64).copy()
        prev_key_rel = p["prev_key_rel"].astype(np.int64).copy()
        prev_minor = p["prev_minor"].astype(np.int64).copy()
        prev_beat_pos = p["prev_beat_pos"].astype(np.int64).copy()
        prev_len = int(p["prev_len"])
        genre_id = int(p["genre_id"])
        richness = int(p["richness"])

        if self.train:
            if np.random.random() < 0.30:
                genre_id = 0
            if np.random.random() < 0.25:
                richness = 3
            if np.random.random() < 0.15:
                # Simulate piece opening (no preceding phrase context)
                prev_chord = 0
                prev_len = 0
                prev_chords[:] = 0
                prev_key_rel[:] = 0
                prev_minor[:] = 0
                prev_beat_pos[:] = 0
            if np.random.random() < 0.15:
                # Occasionally drop pedal mask so model stays robust when pedals aren't explicitly tagged
                pedal_pc = np.full(L, -1, dtype=np.int64)

        # Build continuous causal decoder input of length CTX_LEN + L:
        #   slots 0..CTX_LEN-1 correspond to context pos -4..-1
        #   slot  CTX_LEN      has prev_chords[-1] (if prev_len > 0 else BOS_CHORD) -> predicts cids[0]!
        #   slot  CTX_LEN + u  has cids[u - 1]                                     -> predicts cids[u]!
        chord_in = np.full(CTX_LEN + L, PAD_CHORD, dtype=np.int64)
        if prev_len > 0:
            off = CTX_LEN - prev_len
            chord_in[off] = BOS_CHORD
            for j in range(1, prev_len):
                chord_in[off + j] = prev_chords[off + j - 1]
            chord_in[CTX_LEN] = prev_chords[CTX_LEN - 1]
        else:
            chord_in[CTX_LEN] = BOS_CHORD
        if L > 1:
            chord_in[CTX_LEN + 1:CTX_LEN + L] = cids[:-1]

        return {
            "chord_in": chord_in,
            "chord_tgt": cids,
            "key_rel": key_rel,
            "minor": minor,
            "beat_pos": beat_pos,
            "next_key_rel": next_key_rel,
            "next_minor": next_minor,
            "dist_to_mod": dist_to_mod,
            "pedal_pc": pedal_pc,
            "per_bar": int(p["per_bar"]),
            "length": L,
            "pin_onset": pin_on,
            "pin_weak": pin_wk,
            "prev_chord": prev_chord,
            "prev_chords": prev_chords,
            "prev_key_rel": prev_key_rel,
            "prev_minor": prev_minor,
            "prev_beat_pos": prev_beat_pos,
            "prev_len": prev_len,
            "end_key_rel": int(p["end_key_rel"]),
            "end_minor": int(p["end_minor"]),
            "cadence_id": int(p["cadence_id"]),
            "genre_id": genre_id,
            "richness": richness,
            "weight": 2.0 if p["is_expert"] else 1.0,
            "is_expert": int(p["is_expert"]),
        }


def collate_phrases(items: list[dict]) -> dict[str, torch.Tensor]:
    B = len(items)
    L_max = max(x["length"] for x in items)

    chord_in = torch.full((B, CTX_LEN + L_max), PAD_CHORD, dtype=torch.long)
    chord_tgt = torch.full((B, L_max), -100, dtype=torch.long)
    key_rel = torch.zeros((B, L_max), dtype=torch.long)
    minor = torch.zeros((B, L_max), dtype=torch.long)
    beat_pos = torch.zeros((B, L_max), dtype=torch.long)
    next_key_rel = torch.zeros((B, L_max), dtype=torch.long)
    next_minor = torch.zeros((B, L_max), dtype=torch.long)
    dist_to_mod = torch.full((B, L_max), 16, dtype=torch.long)
    pedal_pc = torch.full((B, L_max), -1, dtype=torch.long)
    pin_onset = torch.zeros((B, L_max, 12), dtype=torch.float32)
    pin_weak = torch.zeros((B, L_max, 12), dtype=torch.float32)

    for i, x in enumerate(items):
        L = x["length"]
        chord_in[i, :CTX_LEN + L] = torch.from_numpy(x["chord_in"])
        tgt = torch.from_numpy(x["chord_tgt"])
        tgt[tgt == 0] = -100
        chord_tgt[i, :L] = tgt
        key_rel[i, :L] = torch.from_numpy(x["key_rel"])
        minor[i, :L] = torch.from_numpy(x["minor"])
        beat_pos[i, :L] = torch.from_numpy(x["beat_pos"])
        next_key_rel[i, :L] = torch.from_numpy(x["next_key_rel"])
        next_minor[i, :L] = torch.from_numpy(x["next_minor"])
        dist_to_mod[i, :L] = torch.from_numpy(x["dist_to_mod"])
        pedal_pc[i, :L] = torch.from_numpy(x["pedal_pc"])
        pin_onset[i, :L] = torch.from_numpy(x["pin_onset"])
        pin_weak[i, :L] = torch.from_numpy(x["pin_weak"])

    return {
        "chord_in": chord_in,
        "chord_tgt": chord_tgt,
        "key_rel": key_rel,
        "minor": minor,
        "beat_pos": beat_pos,
        "next_key_rel": next_key_rel,
        "next_minor": next_minor,
        "dist_to_mod": dist_to_mod,
        "pedal_pc": pedal_pc,
        "per_bar": torch.tensor([x["per_bar"] for x in items], dtype=torch.long),
        "lengths": torch.tensor([x["length"] for x in items], dtype=torch.long),
        "pin_onset": pin_onset,
        "pin_weak": pin_weak,
        "prev_chord": torch.tensor([x["prev_chord"] for x in items], dtype=torch.long),
        "prev_chords": torch.stack([torch.from_numpy(x["prev_chords"]) for x in items]),
        "prev_key_rel": torch.stack([torch.from_numpy(x["prev_key_rel"]) for x in items]),
        "prev_minor": torch.stack([torch.from_numpy(x["prev_minor"]) for x in items]),
        "prev_beat_pos": torch.stack([torch.from_numpy(x["prev_beat_pos"]) for x in items]),
        "prev_len": torch.tensor([x["prev_len"] for x in items], dtype=torch.long),
        "end_key_rel": torch.tensor([x["end_key_rel"] for x in items], dtype=torch.long),
        "end_minor": torch.tensor([x["end_minor"] for x in items], dtype=torch.long),
        "cadence_id": torch.tensor([x["cadence_id"] for x in items], dtype=torch.long),
        "genre_id": torch.tensor([x["genre_id"] for x in items], dtype=torch.long),
        "richness": torch.tensor([x["richness"] for x in items], dtype=torch.long),
        "weight": torch.tensor([x["weight"] for x in items], dtype=torch.float32),
        "is_expert": torch.tensor([x["is_expert"] for x in items], dtype=torch.long),
    }


@torch.no_grad()
def evaluate(model: BachPhraseHarmonyNet, loader: DataLoader, dev: str) -> dict[str, float]:
    model.eval()
    tot_loss = 0.0
    tot_toks = 0
    exp_loss = 0.0
    exp_toks = 0
    seam_loss = 0.0
    seam_toks = 0
    top1 = 0
    top5 = 0
    root_ok = 0

    for batch in loader:
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            logits = model(batch).float()  # (B, L, N_STATES)
        tgt = batch["chord_tgt"]  # (B, L)
        valid = tgt >= 0
        if not valid.any():
            continue
        loss_per = F.cross_entropy(logits.view(-1, N_STATES), tgt.view(-1), ignore_index=-100, reduction="none").view_as(tgt)
        tot_loss += float(loss_per[valid].sum().item())
        tot_toks += int(valid.sum().item())

        is_exp = batch["is_expert"].unsqueeze(1).bool() & valid
        if is_exp.any():
            exp_loss += float(loss_per[is_exp].sum().item())
            exp_toks += int(is_exp.sum().item())

        # Track phrase-seam accuracy specifically (u=0 when prev_len > 0!)
        has_prev = (batch["prev_len"] > 0) & valid[:, 0]
        if has_prev.any():
            seam_loss += float(loss_per[has_prev, 0].sum().item())
            seam_toks += int(has_prev.sum().item())

        pred1 = logits.argmax(dim=-1)
        top1 += int(((pred1 == tgt) & valid).sum().item())
        pred5 = logits.topk(5, dim=-1).indices
        top5 += int(((pred5 == tgt.unsqueeze(-1)).any(dim=-1) & valid).sum().item())

        r_pred = (pred1 - 1) // 36
        r_tgt = (tgt - 1) // 36
        root_ok += int(((r_pred == r_tgt) & valid & (pred1 > 0)).sum().item())

    avg_loss = tot_loss / max(1, tot_toks)
    exp_avg = exp_loss / max(1, exp_toks) if exp_toks > 0 else avg_loss
    seam_avg = seam_loss / max(1, seam_toks) if seam_toks > 0 else avg_loss
    return {
        "nll": avg_loss,
        "ppl": math.exp(min(20.0, avg_loss)),
        "exp_ppl": math.exp(min(20.0, exp_avg)),
        "seam_ppl": math.exp(min(20.0, seam_avg)),
        "top1": top1 / max(1, tot_toks),
        "top5": top5 / max(1, tot_toks),
        "root_acc": root_ok / max(1, tot_toks),
        "tokens": tot_toks,
    }


def eval_hmm_baseline(val_phrases: list[dict]) -> dict[str, float]:
    from . import harmony as legacy_h

    m = legacy_h.load()
    tot_nll = 0.0
    tot_n = 0
    top1 = 0
    for p in val_phrases:
        cids = p["chord_ids"]
        minor = p["minor"]
        prev_legacy = None
        for u, cid in enumerate(cids):
            st = id_to_state(int(cid))
            if st is None:
                continue
            r, q, inv = st
            leg_id = legacy_h.SIDX[(r, q, 1 if inv >= 1 else 0)]
            mode = "minor" if minor[u] else "major"
            lp = m[mode]["log_init"] if prev_legacy is None else m[mode]["log_trans"][prev_legacy]
            tot_nll += float(-lp[leg_id])
            if int(np.argmax(lp)) == leg_id:
                top1 += 1
            tot_n += 1
            prev_legacy = leg_id
    avg = tot_nll / max(1, tot_n)
    return {"hmm_ppl_217state": math.exp(min(20.0, avg)), "hmm_top1": top1 / max(1, tot_n)}


def train(args) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    raw = torch.load(args.data, map_location="cpu", weights_only=False)
    phrases = raw["phrases"]
    train_ph = [p for p in phrases if p["split"] == "train"]
    val_ph = [p for p in phrases if p["split"] == "val"]
    print(f"Loaded {len(train_ph)} train phrases, {len(val_ph)} val phrases (device={dev})", flush=True)

    hmm_ref = eval_hmm_baseline(val_ph)
    print(f"Legacy HMM baseline (217-state): ppl={hmm_ref['hmm_ppl_217state']:.2f}, top1={hmm_ref['hmm_top1']*100:.1f}%", flush=True)

    tr_ds = BachPhraseDataset(train_ph, train=True, pin_mode="random")
    va_free_ds = BachPhraseDataset(val_ph, train=False, pin_mode="none")
    va_pin_ds = BachPhraseDataset(val_ph, train=False, pin_mode="top")

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                           collate_fn=collate_phrases, pin_memory=(dev == "cuda"))
    va_free_loader = DataLoader(va_free_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
                                collate_fn=collate_phrases, pin_memory=(dev == "cuda"))
    va_pin_loader = DataLoader(va_pin_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
                               collate_fn=collate_phrases, pin_memory=(dev == "cuda"))

    model = BachPhraseHarmonyNet(
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dropout=args.dropout,
        use_v3=True,
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BachPhraseHarmonyNet v3: {n_params/1e6:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    total_steps = args.epochs * len(tr_loader)
    warmup = max(50, total_steps // 15)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = 1e9
    best_metrics = {}
    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_n = 0
        for batch in tr_loader:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                logits = model(batch)
                tgt = batch["chord_tgt"]
                valid = tgt >= 0
                loss_tok = F.cross_entropy(
                    logits.float().view(-1, N_STATES),
                    tgt.view(-1),
                    ignore_index=-100,
                    label_smoothing=0.03,
                    reduction="none",
                ).view_as(tgt)
                w = batch["weight"].unsqueeze(1).expand_as(tgt)
                loss = (loss_tok * w * valid.float()).sum() / (w * valid.float()).sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item()) * int(valid.sum().item())
            ep_n += int(valid.sum().item())

        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            m_free = evaluate(model, va_free_loader, dev)
            m_pin = evaluate(model, va_pin_loader, dev)
            sel = 0.5 * (m_free["nll"] + m_pin["nll"])
            dt = time.time() - t0
            print(
                f"ep {ep:3d}/{args.epochs} ({dt:5.1f}s) | tr={ep_loss/max(1,ep_n):.3f} | "
                f"free: ppl={m_free['ppl']:5.2f} exp={m_free['exp_ppl']:4.2f} seam={m_free['seam_ppl']:5.2f} top1={m_free['top1']*100:4.1f}% | "
                f"pin: ppl={m_pin['ppl']:5.2f} exp={m_pin['exp_ppl']:4.2f} seam={m_pin['seam_ppl']:5.2f} top1={m_pin['top1']*100:4.1f}% root={m_pin['root_acc']*100:4.1f}%",
                flush=True,
            )
            if sel < best_score:
                best_score = sel
                best_metrics = {
                    "epoch": ep,
                    "val_free": m_free,
                    "val_pin": m_pin,
                    "hmm_baseline": hmm_ref,
                }
                torch.save({
                    "model_state": model.state_dict(),
                    "config": model.config(),
                    "metrics": best_metrics,
                    "dataset_stats": raw.get("stats", {}),
                }, out_path)

    print(f"\nBest checkpoint saved -> {out_path}")
    print(json.dumps(best_metrics, indent=2))
    return best_metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--enc-layers", type=int, default=3)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
