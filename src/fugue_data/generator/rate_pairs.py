"""Excerpt pairs for the owner's preference ratings (the RL data).

For a composed fugue (a compositions_* folder written by compose2), the plan is
rebuilt from its meta, the generated music is kept up to a barline, and the
next BARS bars are composed twice from that same opening with the set's own
settings. The owner hears the two bars before the cut and then version A or B,
and picks one. A pair is exactly a DPO pair (dpo.py): one opening, two
continuations.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m fugue_data.generator.rate_pairs \
        --set data/review/compositions_v7f --n 40 --out data/review/rating

Writes OUT/pairs/<id>.npz (prefix grid, both continuations, plan settings),
OUT/site/audio/<id>_{a,b}.wav and OUT/site/pairs.json for the page.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .compose2 import DEFAULTS
from .encode import STEPS_PER_Q
from ..review.export_audio import QUARTER_SECONDS
from .form_planner import plan_piece, subject_from_piece
from .sample import generate, grid_to_score, load_model

ROOT = Path(__file__).resolve().parents[3]
LEAD_BARS = 2


def _render(grid, name, path):
    from ..review.export_audio import render_wav
    render_wav(grid_to_score(grid, name), path)


def note_list(grid, lead, fixed=None):
    """Piano-roll notes from `lead` on: [onset_q, dur_q, midi, voice, written_in]."""
    from .encode import MIDI_LO, NOTE0, STOI
    out = []
    n, nv = grid.shape
    for v in range(nv):
        cur = None
        for s in range(lead, n + 1):
            t = int(grid[s, v]) if s < n else -1
            if cur is not None and (s == n or t != STOI["HOLD"]):
                out.append([round((cur[0] - lead) / STEPS_PER_Q, 4), round((s - cur[0]) / STEPS_PER_Q, 4),
                            cur[1], v, cur[2]])
                cur = None
            if s < n and NOTE0 <= t < NOTE0 + 88:
                cur = (s, MIDI_LO + t - NOTE0, bool(fixed is not None and fixed[s, v]))
    return out


def make_pair(meta_path: Path, model, rng, bars: int, dev: str, subj_cache: dict):
    meta = json.loads(meta_path.read_text())
    pid, seed = meta["subject_from"], int(meta["seed"])
    if pid not in subj_cache:
        subj_cache[pid] = subject_from_piece(pid)
    subject, meter, mode, tonic, nv = subj_cache[pid]
    p = plan_piece(subject, meter, mode, tonic, nv, seed=seed, piece_id=meta["name"],
                   groups=meta.get("groups"), motives=bool(meta.get("episode_motives")),
                   paced=bool(meta.get("paced")), sevenths=bool(meta.get("sevenths")))
    form = p["form"]
    bar, n = form["bar"], form["n_steps"]
    ver = int(rng.integers(1, 3))
    g = np.load(meta_path.parent / f"generated_{ver}.npy")
    # a cut after the exposition, leaving room for the continuation and the coda
    expo_end = next(s["end"] for s in form["sections"] if s["type"] == "exposition")
    lo, hi = int(np.ceil(expo_end / bar)), n // bar - bars - 2
    if hi <= lo:
        return None
    b = int(rng.integers(lo, hi + 1))
    cut, stop = b * bar, (b + bars) * bar
    p["grid"] = p["grid"].copy()
    p["grid"][:cut] = g[:cut]
    keys = ("temperature", "key_bias", "chord_bias", "force_sequences", "no_crossing", "repeat_penalty",
            "melodic_rules", "bar_select", "copy_bias", "select_lambda", "scale_penalty", "beat_chord_bias",
            "no_hidden_fifths", "diss_rules", "spin_bias", "line_weight", "density_target",
            "harsh_rules", "function_bias", "vl12", "complement")
    cfg = {k: meta[k] for k in keys if k in meta and meta[k] is not None}
    cfg = {**{k: v for k, v in DEFAULTS.items() if k not in cfg}, **cfg}
    with torch.no_grad():
        grids, _ = generate(model, p, cut, 2, dev, seed=int(rng.integers(1 << 30)),
                            sequences=p["sequences"], copies=p.get("copies"),
                            climax=p.get("climax"), final_chord=p.get("final_chord"),
                            stop_step=stop, **cfg)
    a, bb = grids[0][:stop], grids[1][:stop]
    if (a[cut:] == bb[cut:]).all():
        return None
    from .sample import plan_tokens
    fixed = plan_tokens(p) >= 0
    return {"meta": meta, "form": form, "cut": cut, "stop": stop, "bar": bar, "a": a, "b": bb,
            "ver": ver, "cfg": cfg, "fixed": fixed[:stop]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--bars", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/review/rating")
    args = ap.parse_args(argv)
    dev = "cuda"
    out = ROOT / args.out
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    (out / "site" / "audio").mkdir(parents=True, exist_ok=True)
    listing = out / "site" / "pairs.json"
    pairs = json.loads(listing.read_text()) if listing.exists() else []
    metas = sorted((ROOT / args.set).glob("*/meta.json"))
    model_path = json.loads(metas[0].read_text())["model"]
    model, _ = load_model(ROOT / model_path, dev)
    rng = np.random.default_rng(args.seed)
    cache = {}
    made = 0
    while made < args.n:
        m = metas[int(rng.integers(len(metas)))]
        r = make_pair(m, model, rng, args.bars, dev, cache)
        if r is None:
            continue
        pid = f"{Path(args.set).name}__{m.parent.name}__b{r['cut'] // r['bar']}__{args.seed}_{made}"
        lead = max(0, r["cut"] - LEAD_BARS * r["bar"])
        np.savez_compressed(out / "pairs" / f"{pid}.npz", a=r["a"], b=r["b"], cut=r["cut"], stop=r["stop"],
                            meta=json.dumps(r["meta"], default=str), cfg=json.dumps(r["cfg"], default=str))
        for side in ("a", "b"):
            _render(r[side][lead:], f"{pid}_{side}", out / "site" / "audio" / f"{pid}_{side}.wav")
        import fcntl
        with open(out / "site" / ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            pairs = json.loads(listing.read_text()) if listing.exists() else []
            pairs.append({"id": pid, "piece": r["meta"]["subject_from"], "set": Path(args.set).name,
                      "bar": r["cut"] // r["bar"] + 1, "lead_bars": (r["cut"] - lead) / r["bar"],
                          "lead_seconds": (r["cut"] - lead) / STEPS_PER_Q * QUARTER_SECONDS, "meter": r["meta"]["meter"],
                          "cutQ": (r["cut"] - lead) / STEPS_PER_Q, "lengthQ": (r["stop"] - lead) / STEPS_PER_Q,
                          "barQ": r["bar"] / STEPS_PER_Q, "quarterSeconds": QUARTER_SECONDS,
                          "notes": {sd: note_list(r[sd], lead, r["fixed"]) for sd in ("a", "b")}})
            listing.write_text(json.dumps(pairs, indent=1))
        made += 1
        print(f"{made}/{args.n} {pid}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
