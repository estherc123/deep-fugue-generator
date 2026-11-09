"""Leaps (> 2 semitones) landing on a note outside the local key's scale
(natural + harmonic minor 7th + melodic minor 6th in minor). Bach WTC vs sets."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def count(g, key, tonic, c):
    snd, att = sounding(g); n, nv = snd.shape
    for v in range(nv):
        last = None
        for s in range(n):
            if att[s, v] and snd[s, v] >= 0:
                x = int(snd[s, v])
                if last is not None and abs(x - last) > 2:
                    k = int(key[min(s, len(key) - 1)])
                    if k > 0:
                        d, mn = (k - 1) // 2, (k - 1) % 2
                        t = (tonic + d) % 12
                        sc = {(t + y) % 12 for y in ((0, 2, 3, 5, 7, 8, 9, 10, 11) if mn else (0, 2, 4, 5, 7, 9, 11))}
                        c["leaps"] += 1; c["chrom"] += x % 12 not in sc
                last = x
            elif snd[s, v] < 0:
                last = None
def show(name, c): print(f"{name:8s} leaps {c['leaps']}, onto a note outside the key {100*c['chrom']/c['leaps']:.1f}%")
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = {"leaps": 0, "chrom": 0}
    for p in load_corpus(Path("."), detect_entries=False):
        if p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): count(p["grid"], p["key"], p["tonic"], c)
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = {"leaps": 0, "chrom": 0}
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]; key = np.load(m.replace("meta.json", "plan_key.npy"))
            F = np.load(m.replace("meta.json", "forced.npy")) >= 0
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")):
                g = np.load(x).copy(); g[F] = 2  # written-in notes are not the model's (REST id masks them)
                count(np.load(x), key, f["tonic"], c)
        show(d.split("_")[-1], c)
