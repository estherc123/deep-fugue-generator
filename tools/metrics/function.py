"""Harmonic function on the beat: bass moves by 4th/5th between beats with a
change; share of beats whose sonority is a dominant 7th / diminished chord
(tritone present) followed next beat by a sonority whose bass is a 4th above
or 5th below (V7 -> I type resolution). Bach WTC vs sets."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def run(g, beat, c):
    snd, _ = sounding(g)
    prev = None
    for s in range(0, len(snd), beat):
        ps = [int(x) for x in snd[s] if x >= 0]
        if len(ps) < 3: prev = None; continue
        b = min(ps); pcs = {p % 12 for p in ps}
        tri = any((p - q) % 12 == 6 for p in pcs for q in pcs)
        if prev is not None:
            pb, ptri = prev
            mv = (b - pb) % 12
            if mv:
                c["moves"] += 1; c["fifth"] += mv in (5, 7)
            if ptri:
                c["tri"] += 1; c["tri_res"] += mv == 5 or mv in (1,) # up a 4th (V->I) or up a semitone (vii->I)
        c["beats"] += 1; c["tri_beats"] += tri
        prev = (b, tri)
def show(name, c):
    print(f"{name:10s} bass moves by 4th/5th {100*c['fifth']/c['moves']:.0f}%  beats with a tritone {100*c['tri_beats']/c['beats']:.0f}%  "
          f"tritone beat followed by a resolving bass (up 4th / up semitone) {100*c['tri_res']/max(1,c['tri']):.0f}%")
new = lambda: dict(moves=0, fifth=0, tri=0, tri_res=0, beats=0, tri_beats=0)
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
        run(p["grid"], beat, c)
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = new()
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")): run(np.load(x), f["beat"], c)
        show(d.split("_")[-1], c)
