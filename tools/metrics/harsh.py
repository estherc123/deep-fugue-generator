"""Time-weighted dissonance: share of sounding time (16th steps with 2+ voices)
in which some pair forms a harsh interval (minor 2nd / major 7th / minor 9th),
a tritone, or a mild one (major 2nd / minor 7th), and how long harsh ones last.
Bach WTC vs composed sets (and rating pairs)."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def count(g, c, a=0):
    snd, _ = sounding(g)
    snd = snd[a:]
    runs = []
    run = 0
    for row in snd:
        ps = [int(x) for x in row if x >= 0]
        if len(ps) < 2: run = 0; continue
        ics = {abs(p - q) % 12 for i, p in enumerate(ps) for q in ps[i + 1:]}
        c["t"] += 1
        h = bool(ics & {1, 11}); c["harsh"] += h; c["tri"] += 6 in ics; c["mild"] += bool(ics & {2, 10})
        c["any"] += bool(ics & {1, 2, 6, 10, 11})
        if h: run += 1
        elif run: runs.append(run); run = 0
    c["runs"] += runs
def show(name, c):
    r = np.array(c["runs"] or [0])
    print(f"{name:12s} time with a harsh 2nd/7th {100*c['harsh']/c['t']:.1f}%  tritone {100*c['tri']/c['t']:.1f}%  "
          f"mild 2nd/7th {100*c['mild']/c['t']:.1f}%  any {100*c['any']/c['t']:.1f}%  harsh lasting >= a quarter {100*(r>=4).sum()/max(1,len(r)):.0f}% (mean {r.mean():.1f} 16ths)")
new = lambda: {"t": 0, "harsh": 0, "tri": 0, "mild": 0, "any": 0, "runs": []}
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): count(p["grid"], c)
    show("Bach", c)
elif sys.argv[1] == "pairs":
    c = new()
    for f in glob.glob("data/review/rating/pairs/*.npz"):
        z = np.load(f); cut = int(z["cut"])
        for sd in ("a", "b"): count(z[sd], c, cut)
    show("rating pairs", c)
else:
    for d in sys.argv[1:]:
        c = new()
        for x in glob.glob(f"{d}/*/generated_*.npy"): count(np.load(x), c)
        show(d.split("_")[-1], c)
