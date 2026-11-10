"""Rhythmic complementarity: at each 16th step with an attack, how many voices
attack together; share of steps where 3+ voices attack at once; share of beats
where some voice holds through while another moves in 16ths. Bach vs sets."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def scan(g, beat, c):
    snd, att = sounding(g); n, nv = snd.shape
    for s in range(n):
        live = int((snd[s] >= 0).sum())
        if live < 3: continue
        k = int(att[s].sum())
        if k == 0: continue
        c["steps"] += 1; c["multi"] += k >= 3; c["two"] += k == 2
    for b in range(0, n - beat, beat):
        live = (snd[b:b + beat] >= 0).all(0)
        if live.sum() < 3: continue
        atts = att[b:b + beat].sum(0)
        c["beats"] += 1
        c["hold_vs_run"] += bool(((atts <= 1) & live).any() and ((atts >= 3) & live).any())
        c["all_run"] += bool(((atts >= 2) | ~live).all())
def show(nm, c):
    print(f"{nm:8s} attack steps with 3+ voices striking together {100*c['multi']/c['steps']:.0f}% (2 together {100*c['two']/c['steps']:.0f}%);  "
          f"beats where one voice holds while another runs {100*c['hold_vs_run']/c['beats']:.0f}%;  beats where every voice moves {100*c['all_run']/c['beats']:.0f}%")
new = lambda: dict(steps=0, multi=0, two=0, beats=0, hold_vs_run=0, all_run=0)
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
        scan(p["grid"], beat, c)
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = new()
        for m in glob.glob(d + "/*/meta.json"):
            f = json.load(open(m))["form"]
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")): scan(np.load(x), f["beat"], c)
        show(d.split("_")[-1], c)
