"""Compose a fugue with a decision planner, closed loop.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m fugue_data.generator.compose3 \\
        --subject-from bach_wtc1_fugue_02 --seed 1 --samples 2 --out data/review/compositions_v8p

The planner (llm_planner.LLMPolicy, or --decisions-from <piece> to replay
Bach's own decisions) decides one element at a time (decisions.py). The note
model composes behind it with a one-element lookahead: once element n+1 is
decided, the music is written up to the bar where n+1 starts, so the
lookahead features (to_entry, to_cad, next_area ...) already point at it.
The planner then reads the piece again, including the key areas the music
actually sounds in (keyareas.grid_areas), and decides the next element.

Each sample is its own piece (its own plan): it is saved as
<name>v<k>/generated_1.* so the review tools, which expect one plan per
folder, work unchanged.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from ..review.export_audio import render_wav
from ..review.render import write_midi
from .compose2 import DEFAULTS, audit_grid
from .decisions import Timeline, fmt, from_roman, roman
from .encode import STEPS_PER_Q
from .form_planner import describe, prune_strettos, realise_plan, stretto_options, subject_from_piece
from .keyareas import KEYS, grid_areas
from .sample import generate, grid_to_score, load_model, plan_tokens

ROOT = Path(__file__).resolve().parents[3]


def extras(rng, mode):
    """The finishing touches plan_form draws (not planner decisions yet)."""
    minor = mode == "minor"
    return {"picardy": bool(minor and rng.random() < 0.85), "neapolitan": bool(minor and rng.random() < 0.3),
            "dim7_into_final": bool(rng.random() < 0.6), "countersubject": bool(rng.random() < 0.65)}


def realise(tl: Timeline, subject, tonic, seed, extra, st_opts, piece_id, n_min=None):
    rng = np.random.default_rng(seed)
    S = tl.S
    form = tl.to_form(S, tonic, rng, st_opts, extra)
    if n_min and form["n_steps"] < n_min:
        # a partial plan: stretch the piece to the planned length so the
        # progress feature and the climax stay where the planner wants them
        n = n_min
        for sec in form["sections"]:
            if sec["type"] == "coda":
                sec["end"] = n
        form["cadences"] = [c for c in form["cadences"] if c["type"] != "final"] + \
            [{"step": n - tl.beat, "type": "final", "key": (0, tl.minor), "picardy": extra.get("picardy")}]
        form["n_steps"] = n
    form = prune_strettos(form, subject)
    return realise_plan(form, subject, rng, piece_id)


def cut(p: dict, end: int) -> dict:
    """The piece dict truncated to its first `end` steps."""
    n = p["n_steps"]
    q = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (n,):
            q[k] = v[:end]
        elif k == "feats":
            q[k] = {a: b[:end] for a, b in v.items()}
        else:
            q[k] = v
    q["n_steps"] = end
    if q.get("climax"):
        q["climax"] = {**q["climax"], "ceiling": q["climax"]["ceiling"][:end]}
    if q.get("final_chord") and q["final_chord"]["from"] >= end:
        q["final_chord"] = None
    q["sequences"] = [s for s in p.get("sequences", []) if s["start"] < end]
    q["copies"] = [c for c in p.get("copies", []) if c["start"] < end]
    return q


def heard_text(tl: Timeline, grid, upto, tonic):
    """'The music so far sounds in ...': the key areas of the composed bars."""
    if grid is None or upto < 2 * tl.bar:
        return None
    ar = grid_areas(grid[:upto], tl.bar, tonic, tl.minor)
    cur = ar[-1]
    since = len(ar) - 1
    while since > 0 and ar[since - 1] == cur:
        since -= 1
    t, mi = KEYS[cur]
    name = roman(((t - tonic) % 12, bool(mi)), tl.minor)
    planned = tl.area["name"] if tl.area else "?"
    agree = "as planned" if from_roman(planned, tl.minor) == ((t - tonic) % 12, bool(mi)) else f"planned {planned}"
    return f"Heard: the music composed so far (to bar {upto / tl.bar + 1:.0f}) sounds in {name} since bar {since + 1} ({agree})."


def fallback(tl: Timeline) -> dict:
    """A legal decision when the policy offers none: keep the form going and
    end it in the home key."""
    home = "i" if tl.minor else "I"
    if not tl.decisions:
        return {"op": "LENGTH", "bars": 40}
    if len(tl.decisions) == 1:
        return {"op": "AREA", "key": home}
    late = bool(tl.length) and tl.t >= 0.85 * tl.length * tl.bar
    if late and tl.area["key"] != (0, tl.minor):
        if not tl.area["items"]:
            return {"op": "ENTRY", "voice": (tl.entries[-1]["voice"] + 1) % tl.nv, "kind": "subject"}
        return {"op": "AREA", "key": home}
    if late and tl.entries and tl.entries[-1]["area_key"] == (0, tl.minor) and tl.area["items"][-1][0] == "entry":
        return {"op": "CODA", "bars": 2}
    if tl.in_expo:
        v = next(v for v in range(tl.nv) if v not in tl.entered)
        return {"op": "ENTRY", "voice": v, "kind": tl.expo_kind()}
    last = tl.area["items"][-1][0] if tl.area["items"] else None
    if last == "entry":
        return {"op": "EPISODE", "bars": 2, "seq": True, "rest": None}
    for v in sorted(range(tl.nv), key=lambda v: sum(e["voice"] == v for e in tl.entries)):
        d = {"op": "ENTRY", "voice": v, "kind": "subject"}
        if tl.legal(d) is None:
            return d
    return {"op": "EPISODE", "bars": 1, "seq": False, "rest": None}


class ReplayPolicy:
    """Bach's own decisions for a piece (to test the pipeline), skipping any the
    timeline refuses."""

    def __init__(self, decisions):
        self.dec = list(decisions)
        self.i = 0
        self.log = []

    def seed(self, s):
        pass

    def decide(self, tl, heard=None, stretto_ok=True, fallback=None):
        while self.i < len(self.dec):
            d = {k: v for k, v in self.dec[self.i].items() if not k.startswith("_")}
            self.i += 1
            if tl.legal(d, stretto_ok) is None:
                self.log.append({"decision": fmt(d)})
                return d
        return fallback(tl)


def compose_closed(policy, model, subject, meter, mode, tonic, nv, name, seed, out_root, cfg,
                   dev="cuda", closed=True, model_path="", subject_from=None, max_decisions=200, bars=None,
                   rails=True):
    S = int((subject[-1][0] + subject[-1][1] - subject[0][0]) * STEPS_PER_Q)
    s0 = int(subject[0][0] * STEPS_PER_Q)
    st_opts = stretto_options(subject, meter, tonic, mode)
    rng = np.random.default_rng(seed)
    extra = extras(rng, mode)
    tl = Timeline(meter, mode, nv, S, s0)
    tl.rails = rails
    policy.seed(seed)
    bar = tl.bar
    grid, t_done = None, 0
    chunks = []
    stats = {}
    s_steps = S
    target = len(subject) / (s_steps / bar) * nv * 0.7
    target = min(target, 1.6 * nv * bar / STEPS_PER_Q)
    cfg = {**cfg}
    cfg.setdefault("density_target", target)

    def compose_to(p, end):
        nonlocal grid, t_done, stats
        q = cut(p, end)
        prompt = q["prompt_steps"] if grid is None else t_done
        if grid is not None:
            q["grid"] = q["grid"].copy()
            q["grid"][:t_done] = grid[:t_done]
        if end - prompt < 1:
            return
        with torch.no_grad():
            g, st = generate(model, q, prompt, 1, dev, seed=seed + 7919 * len(chunks),
                             sequences=q["sequences"], copies=q.get("copies"), climax=q.get("climax"),
                             final_chord=q.get("final_chord"), warm_mask=2 * bar if t_done else 0, **cfg)
        grid = g[0]
        stats = st
        chunks.append((t_done, end))
        t_done = end

    timed = 0
    if bars:
        # the piece's scale is the caller's choice (like compose2 --groups);
        # the planner decides everything inside it
        tl.apply({"op": "LENGTH", "bars": int(bars)})
        policy.log.append({"decision": f"LENGTH {int(bars)}", "given": True})
    while not tl.done and len(tl.decisions) < max_decisions:
        heard = heard_text(tl, grid, t_done, tonic) if closed else None
        overdue = tl.length and tl.t > 1.3 * tl.length * bar
        d = fallback(tl) if overdue else policy.decide(tl, heard, bool(st_opts), fallback)
        if d is None or tl.legal(d, bool(st_opts)) is not None:
            d = fallback(tl)
        tl.apply(d)
        if d["op"] in ("ENTRY", "EPISODE"):
            timed += 1
            start = tl.entries[-1]["start"] if d["op"] == "ENTRY" else tl.episodes[-1]["start"]
            t_commit = (start // bar) * bar
            if closed and timed >= 2 and t_commit - max(t_done, s0 + S) >= bar:
                n_plan = max(tl.length * bar if tl.length else 0, tl.next_bar(tl.t) + 2 * bar)
                p = realise(tl, subject, tonic, seed, extra, st_opts, name, n_min=n_plan)
                compose_to(p, t_commit)
    if not tl.done:
        tl.apply({"op": "CODA", "bars": 2}) if tl.area["key"] == (0, tl.minor) else None
    p = realise(tl, subject, tonic, seed, extra, st_opts, name)
    n = p["n_steps"]
    compose_to(p, n)
    return save(tl, p, grid, policy, name, out_root, cfg, seed, model_path, subject_from, chunks, stats)


def save(tl, p, g, policy, name, out_root, cfg, seed, model_path, subject_from, chunks, stats):
    from .repair import repair
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    n = p["n_steps"]
    tonic, mode = p["tonic"], p["mode"]
    prompt = p["prompt_steps"]
    fixed = plan_tokens(p) >= 0
    keys = [((tonic + (int(kk) - 1) // 2) % 12, bool((int(kk) - 1) % 2)) if kk > 0
            else (tonic, mode == "minor") for kk in p["key"]]
    kw = {"meter": tuple(p["form"]["meter"]), "tonic": tonic, "mode": mode, "keys": keys}
    fc = p.get("final_chord") or {}
    g2, ch = repair(g, fixed, kw, p["form"]["bar"], start=prompt, final_from=fc.get("from"),
                    final_pcs=fc.get("pcs"), bass_pcs=fc.get("bass"))
    sc = grid_to_score(g2, f"{name}:gen1")
    render_wav(sc, out / "generated_1.wav")
    write_midi(sc, Fraction(0), Fraction(n, STEPS_PER_Q), out / "generated_1.mid")
    np.save(out / "generated_1.npy", g2)
    audit = audit_grid(g2, p, prompt, fixed)
    np.save(out / "forced.npy", plan_tokens(p))
    np.save(out / "plan_key.npy", p["key"])
    if "area" in p:
        np.save(out / "plan_area.npy", p["area"])
    (out / "plan.txt").write_text(describe(p["form"]) + "\n\ndecisions:\n" + "\n".join(p["form"]["decisions"]) + "\n")
    (out / "plan.json").write_text(json.dumps({
        "copies": p.get("copies", []), "sequences": p.get("sequences", []),
        "prompt_steps": prompt, "n_steps": n, "key": [int(x) for x in p["key"]],
        "chord": [int(x) for x in p["chord"]], "cadences": p["form"]["cadences"],
        "areas": p["form"].get("areas"), "decisions": p["form"]["decisions"],
        "climax_step": (p.get("climax") or {}).get("step")}, default=str))
    if subject_from and not (out / "bach.wav").exists():
        from .encode import load_corpus
        ref = next((x for x in load_corpus(ROOT, baroque=True, detect_entries=False)
                    if x["piece_id"] == subject_from), None)
        if ref is not None:
            render_wav(grid_to_score(ref["grid"], f"{subject_from}:bach"), out / "bach.wav")
    (out / "planner_log.json").write_text(json.dumps(getattr(policy, "log", []), indent=1, default=str))
    meta = {"name": name, "model": model_path, "seed": seed, "n_steps": n, "prompt_steps": prompt,
            "prompt_quarters": prompt / STEPS_PER_Q, "plan_source": "decision planner", "split": "composed",
            "voices": p["nv"], "meter": list(p["form"]["meter"]), "mode": mode, "tonic": tonic,
            "subject_from": subject_from, **cfg, "chunks": chunks, "audit": [audit], "repaired_notes": [ch],
            "stats": {k: v for k, v in (stats or {}).items() if not isinstance(v, list)},
            "form": {k: v for k, v in p["form"].items() if k != "stretto_options"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    policy.log = []
    return out, audit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject-from", required=True)
    ap.add_argument("--model", default="data/models/generator_v8_dpo.pt")
    ap.add_argument("--planner", default="llm", choices=["llm", "bach"])
    ap.add_argument("--decisions-from", help="with --planner bach: whose decisions to replay")
    ap.add_argument("--adapter", default="data/models/planner_llm_v3")
    ap.add_argument("--open-loop", action="store_true", help="plan the whole piece before composing")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--planner-temperature", type=float, default=1.0)
    ap.add_argument("--no-rails", action="store_true", help="without the saturation rail")
    ap.add_argument("--out", default="data/review/compositions_v8p")
    ap.add_argument("--bars", default="template",
                    help="planned length: a number, 'template' (compose2's plan length for this subject "
                         "and seed, for like-for-like comparison) or 'planner' (the planner decides)")
    args = ap.parse_args(argv)
    subject, meter, mode, tonic, nv = subject_from_piece(args.subject_from)
    model, _ = load_model(ROOT / args.model, "cuda")
    if args.planner == "llm":
        from .llm_planner import LLMPolicy
        policy = LLMPolicy(ROOT / args.adapter, temperature=args.planner_temperature)
    else:
        from .decisions import load_trajectories
        tr = next(t for t in load_trajectories(("train", "validation", "test"))
                  if t["piece_id"] == (args.decisions_from or args.subject_from))
    bars = None
    if args.bars == "template":
        from .form_planner import plan_piece
        tp = plan_piece(subject, meter, mode, tonic, nv, seed=args.seed, piece_id="t")
        bars = tp["n_steps"] // tp["form"]["bar"]
    elif args.bars != "planner":
        bars = int(args.bars)
    for k in range(1, args.samples + 1):
        if args.planner == "bach":
            policy = ReplayPolicy(tr["decisions"])
        name = f"{args.subject_from}_s{args.seed}v{k}"
        out, audit = compose_closed(policy, model, subject, meter, mode, tonic, nv, name,
                                    args.seed * 100 + k, ROOT / args.out, dict(DEFAULTS),
                                    closed=not args.open_loop, model_path=args.model,
                                    subject_from=args.subject_from, bars=bars, rails=not args.no_rails)
        print(out)
        print((out / "plan.txt").read_text())
        print(f"sample {k}: {audit['bars']} bars, forbidden {audit['forbidden'] or 'none'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
