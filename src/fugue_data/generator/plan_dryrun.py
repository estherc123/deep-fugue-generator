"""Plans only (no notes): the decision planner on the test subjects, for form statistics.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m fugue_data.generator.plan_dryrun OUT_JSON --temperature 1.0
Then: planstats on the JSON (tools/metrics/planstats.py --json OUT_JSON).
"""
import argparse
import json
from pathlib import Path

from .compose3 import fallback
from .decisions import Timeline, fmt
from .form_planner import plan_piece, stretto_options, subject_from_piece
from .encode import STEPS_PER_Q

TEST = ["bach_wtc1_fugue_02", "bach_wtc1_fugue_03", "bach_wtc2_fugue_01", "bach_wtc2_fugue_17", "bach_wtc2_fugue_19",
        "bach_wtc2_fugue_22", "kernscores-organ_O08C", "kernscores-organ_VNoordt_F1", "kernscores-organ_bwv533",
        "kernscores-organ_bwv543"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--adapter", default="data/models/planner_llm_v1")
    ap.add_argument("--no-rails", action="store_true")
    a = ap.parse_args()
    from .llm_planner import LLMPolicy
    pol = LLMPolicy(Path(a.adapter), temperature=a.temperature)
    res = []
    for pid in TEST:
        subject, meter, mode, tonic, nv = subject_from_piece(pid)
        S = int((subject[-1][0] + subject[-1][1] - subject[0][0]) * STEPS_PER_Q)
        s0 = int(subject[0][0] * STEPS_PER_Q)
        st = bool(stretto_options(subject, meter, tonic, mode))
        for seed in range(1, a.seeds + 1):
            tp = plan_piece(subject, meter, mode, tonic, nv, seed=seed, piece_id="t")
            bars = tp["n_steps"] // tp["form"]["bar"]
            tl = Timeline(meter, mode, nv, S, s0)
            tl.rails = not a.no_rails
            pol.seed(seed)
            tl.apply({"op": "LENGTH", "bars": bars})
            while not tl.done and len(tl.decisions) < 200:
                over = tl.t > 1.3 * bars * tl.bar
                d = fallback(tl) if over else pol.decide(tl, None, st, fallback)
                tl.apply(d)
            res.append({"piece": pid, "seed": seed, "meter": list(meter), "mode": mode, "nv": nv,
                        "subject_steps": S, "s0": s0, "bars": bars, "end_bar": tl.t / tl.bar,
                        "decisions": [fmt(d) for d in tl.decisions]})
            print(pid, seed, bars, f"ended at bar {tl.t / tl.bar:.0f}", len(tl.decisions), "decisions", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
