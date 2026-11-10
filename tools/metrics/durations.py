"""Note lengths (free material for composed sets): share of 16ths, 8ths, quarters+,
and attacks per voice per beat. Bach WTC vs sets."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.encode import NOTE0, STOI
def scan(g, beat, c, F=None):
    n, nv = g.shape
    for v in range(nv):
        s = 0
        while s < n:
            t = g[s, v]
            if NOTE0 <= t < NOTE0 + 88:
                e = s + 1
                while e < n and g[e, v] == STOI["HOLD"]: e += 1
                if F is None or not F[s, v]:
                    d = e - s
                    c["n"] += 1; c["d16"] += d == 1; c["d8"] += d in (2, 3); c["dq"] += d >= 4; c["steps"] += d
                s = e
            else: s += 1
    c["voicebeats"] += n * nv / beat
def show(nm, c):
    print(f"{nm:8s} 16ths {100*c['d16']/c['n']:.0f}%  8ths {100*c['d8']/c['n']:.0f}%  quarter+ {100*c['dq']/c['n']:.0f}%  mean {c['steps']/c['n']/4:.2f} quarters")
new = lambda: dict(n=0, d16=0, d8=0, dq=0, steps=0, voicebeats=0)
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
        scan(p["grid"], beat, c, np.isin(p["role"], (2, 3)))
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = new()
        for m in glob.glob(d + "/*/meta.json"):
            f = json.load(open(m))["form"]; F = np.load(m.replace("meta.json", "forced.npy")) >= 0
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")): scan(np.load(x), f["beat"], c, F)
        show(d.split("_")[-1], c)
