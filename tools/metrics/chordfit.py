"""Share of on-beat sonorities (3+ voices) that spell a triad or seventh chord."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
T = [{0,4,7},{0,3,7},{0,3,6},{0,4,8},{0,4,7,10},{0,4,7,11},{0,3,7,10},{0,3,6,10},{0,3,6,9}]
def fits(pcs):
    return any(pcs <= {(r + x) % 12 for x in t} for r in range(12) for t in T)
def run(grids):
    st = {}
    for g, beat, bar in grids:
        snd, _ = sounding(g)
        for t in range(0, len(snd), beat):
            ps = [int(x) for x in snd[t] if x >= 0]
            k = min(4, len(ps))
            if k < 3: continue
            strong = t % bar == 0
            a = st.setdefault((k, strong), [0, 0]); a[0] += 1; a[1] += fits({p % 12 for p in ps})
    return st
def show(name, st):
    print(name, "  ".join(f"{k}v {'downbeat' if s else 'beat'}: {100*b/a:.0f}% of {a}" for (k, s), (a, b) in sorted(st.items())))
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    gs = []
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_")
        num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
        gs.append((p["grid"], beat, bar))
    show("Bach", run(gs))
else:
    for d in sys.argv[1:]:
        gs = []
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]
            gs += [(np.load(x), f["beat"], f["bar"]) for x in glob.glob(m.replace("meta.json", "generated_*.npy"))]
        show(d.split("_")[-1], run(gs))
