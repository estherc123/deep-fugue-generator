"""Compose fugues with the hierarchical Stage 1 -> Stage 2 -> Stage 3 pipeline.

Two modes:
  1. End-to-end hierarchical composition (Macro Form -> Beat Skeleton -> 16th Diminution):
       CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.compose_hier \
           --subject-from bach_wtc1_fugue_02 --seed 1 --samples 2 --out data/review/smoke_hier

  2. Oracle Skeleton Test (Bach's REAL beat skeleton -> Stage 3 Diminution):
       CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv/bin/python -m fugue_data.generator.compose_hier \
           --oracle-piece bach_wtc1_fugue_02 --seed 1 --samples 2 --out data/review/smoke_oracle

Saves outputs in the exact `compose2.py` directory format (`generated_{1,2}.npy/.wav/.mid`,
`skeleton_{1,2}.wav`, `forced.npy`, `plan_key.npy`, `plan.txt`, `meta.json`) so all existing
metric scripts (`tools/metrics/measure.sh`, `lines.py`, `beat_intervals.py`, etc.) and the
listening page (`samples_site.py`) work seamlessly.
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
from .compose2 import audit_grid
from .encode import STEPS_PER_Q, STOI, load_corpus
from .form_planner import describe, plan_piece, subject_from_piece
from .model_diminution import load_diminution_model
from .model_skeleton import load_skeleton_model
from .repair import repair
from .sample import first_entry_end, grid_to_score, plan_tokens
from .sample_hier import forced_tokens_for_piece, generate_diminution, generate_skeleton
from .skeleton import piece_beat_data, skeleton_to_grid

ROOT = Path(__file__).resolve().parents[3]


def oracle_form_for_piece(p: dict, bd: dict) -> dict:
    """Build a lightweight form dict for oracle pieces including first-entry silence schedule.

    Derives each voice's first sounding / annotated-entry onset so Stage 3
    decoding, repair, and saved ``forced.npy`` keep voices silent before their
    first exposition entry while preserving every annotated entry note.
    """
    n, nv = int(p["n_steps"]), int(p["nv"])
    meter = (4, 4) if p["meter_tok"] == "METER_other" else tuple(int(x) for x in p["meter_tok"].split("_")[1:3])
    bar = int(Fraction(4 * meter[0], meter[1]) * STEPS_PER_Q)
    rest = STOI["REST"]
    grid = p.get("grid")
    pnote = p.get("pnote") if p.get("has_plan") else None

    entries = []
    for v in range(nv):
        cands = []
        if grid is not None:
            g_nz = np.flatnonzero(grid[:, v] != rest)
            if len(g_nz):
                cands.append(int(g_nz[0]))
        if pnote is not None:
            p_nz = np.flatnonzero(pnote[:, v] >= 2)
            if len(p_nz):
                cands.append(int(p_nz[0]))
        if cands:
            entries.append({"voice": v, "start": min(cands), "section": "exposition"})
    entries.sort(key=lambda e: (e["start"], e["voice"]))
    for idx, e in enumerate(entries):
        e["kind"] = "subject" if idx % 2 == 0 else "answer"

    prompt = first_entry_end(p) if p.get("has_plan") else 0
    s_first = entries[0]["start"] if entries else 0
    subj_steps = max(0, prompt - s_first) if prompt > s_first else 0
    expo_end = min(n, (entries[-1]["start"] + subj_steps) if entries else prompt)
    sections = [{"type": "exposition", "start": 0, "end": expo_end}] if expo_end > 0 else []

    return {
        "meter": list(meter), "bar": bar, "beat": bd["beat_steps"],
        "mode": p["mode"], "tonic": p["tonic"], "nv": nv, "n_steps": n,
        "entries": entries, "subject_steps": subj_steps, "sections": sections,
    }


def _save_outputs(out: Path, name: str, p: dict, grids: np.ndarray,
                  skels: list[tuple[np.ndarray, np.ndarray]], prompt: int,
                  reference: np.ndarray | None, extra_meta: dict,
                  plan_text: str, do_repair: bool = True):
    out.mkdir(parents=True, exist_ok=True)
    n = int(p["n_steps"])
    tonic, mode = int(p["tonic"]), p["mode"]
    bd = piece_beat_data(p)
    forced_arr = forced_tokens_for_piece(p)
    fixed = forced_arr >= 0
    keys = [((tonic + (int(kk) - 1) // 2) % 12, bool((int(kk) - 1) % 2)) if kk > 0
            else (tonic, mode == "minor") for kk in p["key"]]
    meter = tuple(p["form"]["meter"]) if p.get("form") else (
        (4, 4) if p["meter_tok"] == "METER_other" else tuple(int(x) for x in p["meter_tok"].split("_")[1:3])
    )
    bar_steps = int(p["form"]["bar"]) if p.get("form") else int(Fraction(4 * meter[0], meter[1]) * STEPS_PER_Q)
    kw = {"meter": meter, "tonic": tonic, "mode": mode, "keys": keys}
    fc = p.get("final_chord") or {}

    audits, repaired = [], []
    chords_arr = p.get("chord")
    bsteps = int(bd["beat_steps"])
    for k in range(len(grids)):
        if do_repair:
            g2, ch = repair(grids[k], fixed, kw, bar_steps, start=prompt,
                            final_from=fc.get("from"), final_pcs=fc.get("pcs"), bass_pcs=fc.get("bass"),
                            chords=chords_arr, beat_steps=bsteps, pedal=p.get("pedal"),
                            beat_ends=dict(zip(bd["starts"], bd["ends"])))
        else:
            g2, ch = grids[k], 0
        grids[k] = g2
        repaired.append(ch)
        sc = grid_to_score(g2, f"{name}:gen{k + 1}")
        render_wav(sc, out / f"generated_{k + 1}.wav")
        write_midi(sc, Fraction(0), Fraction(n, STEPS_PER_Q), out / f"generated_{k + 1}.mid")
        np.save(out / f"generated_{k + 1}.npy", g2)
        if p.get("form"):
            audits.append(audit_grid(g2, p, prompt, fixed))
        # Also save playable Stage 2 skeleton audio for listening / inspection!
        st, sa = skels[k]
        sg = skeleton_to_grid(st, sa, bd["starts"], bd["ends"], n)
        render_wav(grid_to_score(sg, f"{name}:skel{k + 1}"), out / f"skeleton_{k + 1}.wav")
        np.save(out / f"skeleton_{k + 1}.npy", np.stack([st, sa], axis=-1))

    np.save(out / "forced.npy", forced_arr)
    np.save(out / "plan_key.npy", p["key"])
    (out / "plan.json").write_text(json.dumps({
        "copies": p.get("copies", []), "sequences": p.get("sequences", []),
        "motif_log": p.get("motif_log", []),
        "prompt_steps": prompt, "n_steps": n,
        "key": [int(x) for x in p["key"]],
        "chord": [int(x) for x in p["chord"]] if "chord" in p else [1] * n,
        "beat_starts": bd["starts"].tolist(),
        "pedal": p["pedal"].tolist() if "pedal" in p else None,
        "final_chord": {k: (sorted(v) if isinstance(v, set) else v) for k, v in fc.items()},
        "cadences": p["form"].get("cadences", []) if p.get("form") else [],
        "climax_step": (p.get("climax") or {}).get("step"),
    }, default=str))
    (out / "plan.txt").write_text(plan_text)
    if reference is not None:
        render_wav(grid_to_score(reference, f"{name}:bach"), out / "bach.wav")

    meta = {
        "name": name, "n_steps": n, "prompt_steps": prompt,
        "prompt_quarters": prompt / STEPS_PER_Q, "voices": int(p["nv"]),
        "meter": list(meter), "mode": mode, "tonic": tonic,
        "split": "composed", "plan_source": "hierarchical",
        "audit": audits, "repaired_notes": repaired,
        **extra_meta,
    }
    if p.get("form"):
        meta["form"] = {k: v for k, v in p["form"].items() if k != "stretto_options"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return audits


def compose_hierarchical(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_root = ROOT / args.out

    if args.oracle_piece:
        # Oracle test: feed Bach's real beat skeleton into Stage 3
        dim_model, _ = load_diminution_model(ROOT / args.dim_model, dev)
        p = next(x for x in load_corpus(ROOT, baroque=True, labels=True)
                 if x["piece_id"] == args.oracle_piece)
        bd = piece_beat_data(p)
        prompt = first_entry_end(p) if p.get("has_plan") else 0
        # Attach form dict with oracle first-entry schedule so pre-entry silence is enforced
        p["form"] = oracle_form_for_piece(p, bd)
        grids, dstats = generate_diminution(
            dim_model, p, bd["skel_tok"], bd["skel_attr"], prompt,
            n_samples=args.samples, dev=dev, temperature=args.dim_temp,
            skel_guidance=args.skel_guidance, bar_select=args.bar_select,
            motif_timing_weight=args.motif_timing_weight,
            skel_adherence_w=args.skel_adherence, seed=args.seed, bd=bd,
        )
        name = args.name or f"{args.oracle_piece}_oracle_s{args.seed}"
        skels = [(bd["skel_tok"], bd["skel_attr"]) for _ in range(args.samples)]
        audits = _save_outputs(
            out_root / name, name, p, grids, skels, prompt, p["grid"],
            {"mode_hier": "oracle", "dim_model": args.dim_model, "seed": args.seed,
             "dim_stats": dstats, "subject_from": args.oracle_piece},
            f"Oracle Bach skeleton for {args.oracle_piece}\n",
        )
        print(out_root / name, "dim_stats:", dstats)
        for k, a in enumerate(audits, 1):
            print(f"  sample {k}: {a['bars']} bars, forbidden {a['forbidden'] or 'none'}; per 100 bars {a['per_100_bars']}")
        return

    # Full Stage 1 -> Stage 2 -> Stage 3 composition
    skel_model, _ = load_skeleton_model(ROOT / args.skel_model, dev)
    dim_model, _ = load_diminution_model(ROOT / args.dim_model, dev)

    if args.subject_from:
        subject, meter, mode, tonic, nv = subject_from_piece(args.subject_from)
        ref = next(x for x in load_corpus(ROOT, baroque=True, detect_entries=False)
                   if x["piece_id"] == args.subject_from)["grid"]
        name = args.name or f"{args.subject_from}_s{args.seed}"
    else:
        from .compose import parse_subject
        subject = parse_subject(args.subject, start=Fraction(args.subject_start))
        meter = tuple(int(x) for x in args.meter.split("/"))
        mode = args.mode
        tonic = (subject[0][2] % 12) if args.tonic is None else int(args.tonic)
        nv = int(args.voices)
        ref = None
        name = args.name or f"orig_{mode}_s{args.seed}"

    # Stage 1 + 1.5: Macro form + subject-fitted chord progression (neural Bach or legacy HMM)
    p = plan_piece(subject, meter, mode, tonic, nv, seed=args.seed, piece_id=name,
                   groups=args.groups, motives=args.motives, paced=True,
                   sevenths=True, smooth_harmony=True, varied_motives=args.varied_motives,
                   harmony_model=args.harmony_model, harmony_richness=args.harmony_richness,
                   harmony_genre=args.harmony_genre,
                   free_episode_harmony=args.free_episode_harmony)
    bd = piece_beat_data(p)
    prompt_steps = int(p["prompt_steps"])
    prompt_beats = int(np.searchsorted(bd["starts"], prompt_steps, side="left"))

    # Stage 2: Beat-level contrapuntal skeleton
    skel_toks, skel_attrs, sstats = generate_skeleton(
        skel_model, p, prompt_beats, n_samples=args.samples, dev=dev,
        temperature=args.skel_temp, guidance=args.plan_guidance,
        key_bias=args.key_bias, phrase_select=args.phrase_select,
        seed=args.seed, bd=bd,
    )

    # Stage 3: 16th-note diminution for each generated skeleton
    grids = []
    dstats_all = []
    for k in range(args.samples):
        g_k, ds_k = generate_diminution(
            dim_model, p, skel_toks[k], skel_attrs[k], prompt_steps,
            n_samples=1, dev=dev, temperature=args.dim_temp,
            skel_guidance=args.skel_guidance, bar_select=args.bar_select,
            motif_timing_weight=args.motif_timing_weight,
            skel_adherence_w=args.skel_adherence, seed=args.seed * 100 + k, bd=bd,
        )
        grids.append(g_k[0])
        dstats_all.append(ds_k)
    grids = np.stack(grids, axis=0)
    skels = [(skel_toks[k], skel_attrs[k]) for k in range(args.samples)]

    audits = _save_outputs(
        out_root / name, name, p, grids, skels, prompt_steps, ref,
        {"mode_hier": "stage1_2_3", "skel_model": args.skel_model, "dim_model": args.dim_model,
         "harmony_model": args.harmony_model, "harmony_richness": args.harmony_richness,
         "harmony_genre": args.harmony_genre, "free_episode_harmony": args.free_episode_harmony,
         "seed": args.seed, "subject_from": args.subject_from, "motives": args.motives,
         "varied_motives": args.varied_motives, "motif_log": p.get("motif_log", []),
         "skel_stats": sstats, "dim_stats": dstats_all},
        describe(p["form"]) + "\n",
        do_repair=not args.no_repair,
    )
    print(out_root / name)
    print(describe(p["form"]))
    print("Stage 2 stats:", sstats)
    print("Stage 3 stats:", dstats_all)
    for k, a in enumerate(audits, 1):
        print(f"  sample {k}: {a['bars']} bars, forbidden {a['forbidden'] or 'none'}; per 100 bars {a['per_100_bars']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--subject-from", help="compose a fugue from this held-out subject (Stage 1 -> 2 -> 3)")
    g.add_argument("--subject", help='original subject, e.g. "D3:1 A3:1 F3:1/2 E3:1/4 D3:1/4 ..."')
    g.add_argument("--oracle-piece", help="feed Bach's real beat skeleton into Stage 3")
    ap.add_argument("--subject-start", default="0", help='pickup onset in quarters, e.g. "5/2"')
    ap.add_argument("--meter", default="4/4")
    ap.add_argument("--mode", default="minor", choices=["major", "minor"])
    ap.add_argument("--tonic", type=int, default=None)
    ap.add_argument("--voices", type=int, default=3)
    ap.add_argument("--skel-model", default="data/models/skeleton_v3.pt")
    ap.add_argument("--dim-model", default="data/models/diminution_v1.pt")
    ap.add_argument("--harmony-model", default=None,
                    help="Stage 1.5 Neural Bach Phrase Chord Generator checkpoint (optional; replaces HMM)")
    ap.add_argument("--harmony-richness", type=int, default=2, choices=[0, 1, 2, 3],
                    help="0=diatonic, 1=standard, 2=chromatic/adventurous, 3=any")
    ap.add_argument("--harmony-genre", default="any",
                    help="Optional Bach genre conditioning: any, chorale, fugue, prelude, keyboard, organ, concerto_orch, chamber_solo, vocal")
    ap.add_argument("--free-episode-harmony", action="store_true",
                    help="Let Stage 1.5 neural chord generator invent episode progressions freely instead of rigid formulaic sequence chords")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--groups", type=int, default=None)
    ap.add_argument("--motives", action="store_true", help="use legacy episode motives")
    ap.add_argument("--varied-motives", action=argparse.BooleanOptionalAction, default=None,
                    help="develop subject fragments across episodes (default)")
    ap.add_argument("--skel-temp", type=float, default=0.85)
    ap.add_argument("--motif-timing-weight", type=float, default=0.5,
                    help="Weight of the learned WTC motif timing reward in bar selection (0 disables)")
    ap.add_argument("--dim-temp", type=float, default=0.85)
    ap.add_argument("--plan-guidance", type=float, default=1.25)
    ap.add_argument("--skel-guidance", type=float, default=1.0)
    ap.add_argument("--key-bias", type=float, default=0.5)
    ap.add_argument("--phrase-select", type=int, default=8)
    ap.add_argument("--bar-select", type=int, default=8)
    ap.add_argument("--skel-adherence", type=float, default=1.5)
    ap.add_argument("--no-repair", action="store_true",
                    help="Skip post-hoc repair pass (for ablation studies)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="data/review/smoke_hier")
    args = ap.parse_args(argv)
    if args.varied_motives is None:
        args.varied_motives = not args.motives
    compose_hierarchical(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
