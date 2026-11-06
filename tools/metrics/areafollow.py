"""Share of bars whose heard key area (keyareas on the notes) is the planned one.

Usage: areafollow.py DIR...   (compose3 sets: plan_area.npy; compose2 sets: the
planned key with tonicizations, plan_key.npy, as the nearest thing)."""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.keyareas import KEYS, grid_areas

for d in sys.argv[1:]:
    ok = n = 0
    for m in sorted(glob.glob(d + "/*/meta.json")):
        meta = json.load(open(m)); f = Path(m).parent
        bar = int(4 * meta["meter"][0] / meta["meter"][1] * 4); t = meta["tonic"]
        plan = np.load(f / ("plan_area.npy" if (f / "plan_area.npy").exists() else "plan_key.npy"))
        pr = meta["prompt_steps"]
        for g in sorted(f.glob("generated_*.npy")):
            ar = grid_areas(np.load(g), bar, t, meta["mode"] == "minor")
            for b, k in enumerate(ar):
                s = b * bar + bar // 2
                if s < pr or s >= len(plan) or plan[s] < 1:
                    continue
                tt, mi = KEYS[k]
                ok += int(plan[s]) == 1 + 2 * ((tt - t) % 12) + mi
                n += 1
    print(f"{d.rstrip('/').split('/')[-1]}: heard key area = planned in {ok / n:.1%} of {n} bars")
