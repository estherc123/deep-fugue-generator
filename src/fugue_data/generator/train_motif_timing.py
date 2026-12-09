"""Fit the Stage 3 timing reward on training-split WTC fugues, using edited returns as controls."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .encode import encode_piece
from .motif_history import MotifHistory, WEIGHTS
from .train import _repo_root


def examples(piece, bar, rng):
    pairs = []

    def collect(history, event):
        prior = history.prior(event)
        if not prior:
            return
        kind = rng.choice(["voice", "time", "repetition"])
        edited = event
        edited_prior = prior
        if kind == "voice":
            voices = [v for v in range(history.voices) if v != event.voice]
            if not voices:
                return
            edited = replace(event, voice=int(rng.choice(voices)))
        elif kind == "time":
            offset = int(rng.integers(1, 2 * bar + 1)) * int(rng.choice([-1, 1]))
            edited = replace(event, onset=event.onset + offset, end=event.end + offset)
            if edited.onset < 0 or edited.end >= piece["n_steps"]:
                return
            edited_prior = [e for e in history.events[event.family]
                            if e.onset < edited.onset and e.end < edited.end]
        else:
            # An unchanged figure written several more times in the same voice.
            span = event.end - event.onset + 1
            spacing = max(span, bar // 2)
            added = []
            for i in range(1, int(rng.integers(3, 6))):
                onset = event.onset - i * spacing
                if onset >= 0 and all(e.voice != event.voice or
                                       e.end < onset or onset + span <= e.onset for e in prior):
                    added.append(replace(event, onset=onset, end=onset + span - 1))
            if not added:
                return
            edited_prior = prior + added
        if edited_prior:
            a = history.features(event, prior)
            b = history.features(edited, edited_prior)
            if not np.array_equal(a, b):
                pairs.append((a, b, kind))

    MotifHistory(piece["nv"], bar).observe(piece["grid"], collect)
    return pairs


def main():
    root = _repo_root()
    parts = defaultdict(list)
    works = defaultdict(int)
    for line in (root / "manifests/splits.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = row["piece_id"]
        if not name.startswith("bach_wtc") or "fugue" not in name:
            continue
        score = json.loads((root / f"data/canonical/{name}.json").read_text())
        piece = encode_piece(score, row, None)
        mm = score["meter_map"][0]
        bar = 16 * mm["numerator"] // mm["denominator"]
        # Independent reproducible corruption stream per work.
        rng = np.random.default_rng(np.frombuffer(name.encode(), dtype=np.uint8))
        parts[row["split"]].extend(examples(piece, bar, rng))
        works[row["split"]] += 1

    pos, neg, _ = zip(*parts["train"])
    torch.set_num_threads(2)
    x = torch.from_numpy(np.concatenate([pos, neg]))
    y = torch.repeat_interleave(torch.tensor([1., 0.]), len(pos))
    w = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, bias], max_iter=150, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = binary_cross_entropy_with_logits(x @ w + bias, y) + 0.002 * w.square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    weights = w.detach().numpy()
    with NamedTemporaryFile(dir=WEIGHTS.parent, suffix=".npz", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        np.savez_compressed(path, weights=weights, bias=np.float32(bias.item()))
        path.replace(WEIGHTS)
    finally:
        path.unlink(missing_ok=True)
    print("WTC works by split", dict(works))
    for split, pairs in parts.items():
        margins = np.array([(a - b) @ weights for a, b, _ in pairs])
        kinds = np.array([k for _, _, k in pairs])
        print(split, len(pairs), "pairs; real ranked higher (ties half credit)",
              {k: round(float(np.mean((m > 0) + 0.5 * (m == 0))), 3)
               for k in ["all", "time", "voice", "repetition"]
               for m in [margins if k == "all" else margins[kinds == k]]})


if __name__ == "__main__":
    main()
