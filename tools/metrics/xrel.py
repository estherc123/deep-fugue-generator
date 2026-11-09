"""Simultaneous cross relation: a chromatically altered note (raised or lowered
scale degree of the local key) sounding against its own natural form in
another voice (F# against F in C major). Per 100 bars."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
SHARP = {False: {1, 6, 8}, True: {4, 6, 9}}     # chromatic pcs read as raised degrees
FLAT = {False: {3, 10}, True: {1}}
def natural_of(rel, minor):
    if rel in SHARP[minor]: return (rel - 1) % 12
    if rel in FLAT[minor]: return (rel + 1) % 12
    return None
def count(g, key, tonic, bar, c):
    snd, att = sounding(g); n = len(snd)
    c["bars"] += n / bar
    for s in range(n):
        if not att[s].any(): continue
        k = int(key[min(s, len(key) - 1)])
        if k <= 0: continue
        d, mn = (k - 1) // 2, bool((k - 1) % 2)
        t = (tonic + d) % 12
        pcs = {int(x) % 12 for x in snd[s] if x >= 0}
        for p in pcs:
            nat = natural_of((p - t) % 12, mn)
            if nat is not None and (t + nat) % 12 in pcs:
                c["x"] += 1; break
new = lambda: {"x": 0, "bars": 0}
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        count(p["grid"], p["key"], p["tonic"], int(16 * num / den), c)
    print(f"Bach: {100*c['x']/c['bars']:.1f} per 100 bars")
else:
    for d in sys.argv[1:]:
        c = new()
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]; key = np.load(m.replace("meta.json", "plan_key.npy"))
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")):
                count(np.load(x), key, f["tonic"], f["bar"], c)
        print(f"{d.split('_')[-1]}: {100*c['x']/c['bars']:.1f} per 100 bars")
