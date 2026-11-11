"""Per beat: how many voices are 'active' (2+ attacks in the beat); share of
beats with 0/1/2/3+ active voices among beats with 3+ voices sounding; and
leap share (> 4 semitones) of free melodic intervals. For Bach pieces by id,
or composed sets (optionally filtered by subject name)."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def scan(g, beat, c, F=None):
    snd, att = sounding(g); n, nv = snd.shape
    for b in range(0, n - beat + 1, beat):
        live = (snd[b:b + beat] >= 0).any(0)
        if live.sum() < 3: continue
        a = att[b:b + beat].sum(0)
        k = int(((a >= 2) & live).sum())
        c["beats"] += 1; c[min(k, 3)] += 1
    for v in range(nv):
        last = None
        for s in range(n):
            if att[s, v] and snd[s, v] >= 0:
                x = int(snd[s, v])
                if last is not None and (F is None or not F[s, v]):
                    c["iv"] += 1; c["leap"] += abs(x - last) > 4
                last = x
            elif snd[s, v] < 0: last = None
def show(nm, c):
    B = c["beats"]
    print(f"{nm:26s} active voices per beat: 0 {100*c[0]/B:.0f}%  1 {100*c[1]/B:.0f}%  2 {100*c[2]/B:.0f}%  3+ {100*c[3]/B:.0f}%;  leaps > 4 semitones {100*c['leap']/c['iv']:.0f}%")
new = lambda: {0: 0, 1: 0, 2: 0, 3: 0, "beats": 0, "iv": 0, "leap": 0}
args = sys.argv[1:]
flt = None
if "--only" in args:
    i = args.index("--only"); flt = args[i + 1]; args = args[:i] + args[i + 2:]
for a in args:
    if a.startswith("bach") or a.startswith("kernscores"):
        from fugue_data.generator.encode import load_corpus
        c = new()
        for p in load_corpus(Path("."), baroque=True, detect_entries=False):
            if not p["piece_id"].startswith(a): continue
            mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
            bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
            scan(p["grid"], beat, c, np.isin(p["role"], (2, 3)))
        show(a + " (Bach)", c)
    else:
        c = new()
        for m in glob.glob(a + "/*/meta.json"):
            if flt and flt not in m: continue
            f = json.load(open(m))["form"]; F = np.load(m.replace("meta.json", "forced.npy")) >= 0
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")): scan(np.load(x), f["beat"], c, F)
        show(a.split("_")[-1] + (f" {flt}" if flt else ""), c)
