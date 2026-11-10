"""The first note of each subject entry (after the opening one): is it
dissonant (2nd, 7th, tritone; 4th against the bass) with another sounding voice?
Bach WTC (labelled entries) vs composed sets."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def check(g, ents, c):
    snd, _ = sounding(g)
    for v, st in ents[1:]:
        if st >= len(snd) or snd[st, v] < 0: continue
        x = int(snd[st, v])
        oth = [int(snd[st, w]) for w in range(snd.shape[1]) if w != v and snd[st, w] >= 0]
        if not oth: continue
        low = min(oth + [x])
        bad = any(abs(x - y) % 12 in (1, 2, 6, 10, 11) or (abs(x - y) % 12 == 5 and low in (x, y)) for y in oth)
        c["n"] += 1; c["bad"] += bad
def show(nm, c): print(f"{nm:8s} entries {c['n']}, first note dissonant with another voice {100*c['bad']/c['n']:.0f}%")
if sys.argv[1] == "bach":
    from fugue_data.generator.decisions import load_trajectories
    from fugue_data.generator.encode import load_corpus
    G = {p["piece_id"]: p["grid"] for p in load_corpus(Path("."), detect_entries=False) if p["piece_id"].startswith(("bach_wtc1", "bach_wtc2"))}
    c = {"n": 0, "bad": 0}
    for t in load_trajectories(("train", "validation", "test")):
        if t["piece_id"] in G:
            check(G[t["piece_id"]], sorted((d["voice"], d["_e"]["start"]) for d in t["decisions"] if d["op"] == "ENTRY"), c) if False else \
            check(G[t["piece_id"]], [(d["voice"], d["_e"]["start"]) for d in sorted((d for d in t["decisions"] if d["op"] == "ENTRY"), key=lambda d: d["_e"]["start"])], c)
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = {"n": 0, "bad": 0}
        for m in glob.glob(d + "/*/meta.json"):
            f = json.load(open(m))["form"]
            ents = [(e["voice"], e["start"]) for e in sorted(f["entries"], key=lambda e: e["start"])]
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")): check(np.load(x), ents, c)
        show(d.split("_")[-1], c)
