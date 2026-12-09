"""Train a transposition-invariant WTC phrase ranker on matched onset and register edits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .bach_rules import sounding
from .encode import encode_piece
from .train import _repo_root
from .voice_leading import VoiceLeadingScorer, WINDOW, pair_features


def edited_pair(p, rng, kind, snd, att):
    # Warm up the hold-age and motion channels before the scored window.
    base = int(rng.integers(0, len(snd) - 2 * WINDOW + 1))
    sl = slice(base, base + 2 * WINDOW)
    v, partner = rng.choice(p["nv"], size=2, replace=False)
    pair = tuple(sorted((v, partner)))
    pitches, attacks = snd[sl], att[sl]
    if np.mean(np.all(pitches[WINDOW:, pair] >= 0, axis=1)) < 0.5:
        return None
    onsets = np.flatnonzero(attacks[:, v])
    inner = onsets[(onsets >= WINDOW + 1) & (onsets < 2 * WINDOW - 2)]
    if len(inner) < 2:
        return None
    edited, changed = pitches.copy(), attacks.copy()
    t = int(rng.choice(inner[:-1]))
    if kind == "timing":
        # Shift one attack, extending the other note. Anchor pitches, ordered
        # pitches, attack count and the arrival at the window end are identical.
        shift = int(rng.choice([-1, 1]))
        if attacks[t + shift, v] or min(pitches[t - 1:t + 2, v]) < 0:
            return None
        edited[t if shift == 1 else t - 1, v] = pitches[t - 1 if shift == 1 else t, v]
        changed[t, v] = False
        changed[t + shift, v] = True
    else:
        end = int(rng.choice(inner[inner > t]))
        notes = edited[t:end, v]
        move = int(rng.choice([-12, 12]))
        if np.any(notes < 0) or notes.min() + move < 21 or notes.max() + move > 108:
            return None
        notes += move
        # Avoid teaching the scorer to solve the register task by crossing alone.
        upper, lower = edited[t:end, pair[0]], edited[t:end, pair[1]]
        if np.any((upper >= 0) & (lower >= 0) & (upper < lower)):
            return None
    args = (pair, p["feats"]["sub"][sl], p["feats"]["beat"][sl], p["role"][sl], p["to_cad"][sl])
    return [pair_features(s, a, *args)[WINDOW:] for s, a in
            [(pitches, attacks), (edited, changed)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = _repo_root()
    data = {"train": [], "validation": []}
    works = {split: [] for split in data}
    for line in (root / "manifests/splits.jsonl").read_text().splitlines():
        row = json.loads(line)
        name, split = row["piece_id"], row["split"]
        if split not in data or row["corpus"] != "wtc":
            continue
        score = json.loads((root / f"data/canonical/{name}.json").read_text())
        ap = root / f"data/annotations/{name}.json"
        lp = root / f"data/labels/{name}.json"
        ann = json.loads(ap.read_text())["annotations"] if ap.exists() else None
        labels = json.loads(lp.read_text()) if lp.exists() else None
        p = encode_piece(score, row, ann, labels)
        snd, att = sounding(p["grid"])
        rng = np.random.default_rng(np.frombuffer(name.encode(), dtype=np.uint8))
        for kind in ("timing", "register"):
            accepted = 0
            for _ in range(5000):
                example = edited_pair(p, rng, kind, snd, att)
                if example is not None:
                    data[split].append((kind, example))
                    accepted += 1
                if accepted == 120:
                    break
        works[split].append(name)

    torch.manual_seed(19)
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = VoiceLeadingScorer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    sets = {s: torch.from_numpy(np.array([x for _, x in rows])).to(dev) for s, rows in data.items()}
    kinds = np.array([k for k, _ in data["validation"]])
    best = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 17):
        for batch in torch.randperm(len(sets["train"])).split(128):
            real, edit = sets["train"][batch].unbind(1)
            pos, neg = model(real), model(edit)
            loss = F.softplus(neg - pos).mean() + 0.02 * ((pos + neg) / 2).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            real, edit = sets["validation"].unbind(1)
            margin = model(real) - model(edit)
            val_loss = F.softplus(-margin).mean().item()
            correct = ((margin > 0).float() + 0.5 * (margin == 0)).cpu().numpy()
        metrics = {k: float(correct[kinds == k].mean()) for k in ("timing", "register")}
        if val_loss < best:
            best = val_loss
            torch.save(dict(state=model.state_dict(), works=works, validation=metrics,
                            epoch=epoch, pairs={s: len(x) for s, x in sets.items()}), args.out)
        print(json.dumps(dict(epoch=epoch, val_loss=val_loss, **metrics)), flush=True)


if __name__ == "__main__":
    main()
