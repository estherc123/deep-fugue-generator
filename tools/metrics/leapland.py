"""Leaps (> 2 semitones) that land on a dissonance against another sounding
voice (2nd, tritone, 7th, or a 4th over the lowest voice). Bach WTC vs sets.
Usage: leapland.py bach | DIR..."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def count(g, c):
    snd, att = sounding(g); n, nv = snd.shape
    last = [-1] * nv
    for s in range(n):
        for v in range(nv):
            if not att[s, v] or snd[s, v] < 0:
                if snd[s, v] < 0 and s and snd[s - 1, v] >= 0: last[v] = int(snd[s - 1, v])
                continue
            x = int(snd[s, v]); p = int(snd[s - 1, v]) if s and snd[s - 1, v] >= 0 else last[v]
            if p >= 0 and abs(x - p) > 2:
                c["leaps"] += 1
                oth = [int(snd[s, w]) for w in range(nv) if w != v and snd[s, w] >= 0]
                if oth:
                    low = min(oth + [x])
                    bad = any(abs(x - y) % 12 in (1, 2, 6, 10, 11) or (abs(x - y) % 12 == 5 and low in (x, y)) for y in oth)
                    c["bad"] += bad
                    if bad:
                        # the voice's next event: a note a step away, else unresolved
                        t = s + 1
                        while t < n and not att[t, v] and snd[t, v] >= 0: t += 1
                        nx = int(snd[t, v]) if t < n and snd[t, v] >= 0 else None
                        c["unres"] += not (nx is not None and 1 <= abs(nx - x) <= 2)
            last[v] = x
def show(name, c): print(f"{name:10s} leaps {c['leaps']:6d}, landing on a dissonance {100*c['bad']/c['leaps']:.1f}%, of those not left by step {100*c['unres']/max(1,c['bad']):.1f}%")
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = {"leaps": 0, "bad": 0, "unres": 0}
    for p in load_corpus(Path("."), detect_entries=False):
        if p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): count(p["grid"], c)
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = {"leaps": 0, "bad": 0, "unres": 0}
        for x in glob.glob(f"{d}/*/generated_*.npy"): count(np.load(x), c)
        show(d.split("_")[-1], c)
