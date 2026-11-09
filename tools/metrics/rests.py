"""Rests after a voice's first entry (Bach WTC vs composed) and chromatic semitone clashes."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def rests(g, bar, c):
    snd, att = sounding(g); n, nv = snd.shape
    for v in range(nv):
        on = np.flatnonzero(snd[:, v] >= 0)
        if not len(on): continue
        a, b = on[0], on[-1]
        c["voice_bars"] += (b - a) / bar
        s = a
        while s <= b:
            if snd[s, v] < 0:
                e = s
                while e <= b and snd[e, v] < 0: e += 1
                L = (e - s) / bar
                for k in ("ge1", "ge2", "ge3"):
                    if L >= {"ge1": 1, "ge2": 2, "ge3": 3}[k]: c[k] += 1
                c["rest_bars"] += L
                s = e
            else: s += 1
def chrom(g, key, tonic, c):
    snd, att = sounding(g); n, nv = snd.shape
    for s in range(n):
        if not att[s].any(): continue
        k = int(key[min(s, len(key) - 1)])
        if k <= 0: continue
        d, mn = (k - 1) // 2, (k - 1) % 2
        t = (tonic + d) % 12
        sc = {(t + x) % 12 for x in ([0, 2, 3, 5, 7, 8, 10, 11] if mn else [0, 2, 4, 5, 7, 9, 11])}
        ps = [int(x) for x in snd[s] if x >= 0]
        c["att"] += 1
        bad = any(abs(p - q) % 12 in (1, 11) and ((p % 12 in sc) != (q % 12 in sc))
                  for i, p in enumerate(ps) for q in ps[i + 1:])
        c["chrom"] += bad
def show(name, c):
    vb = c["voice_bars"] / 100
    print(f"{name:8s} rests >=1 bar per 100 voice-bars {c['ge1']/vb:.1f}, >=2 bars {c['ge2']/vb:.1f}, >=3 bars {c['ge3']/vb:.1f}; "
          f"share of voice time resting {100*c['rest_bars']/c['voice_bars']:.1f}%; chromatic semitone clash at {100*c['chrom']/max(1,c['att']):.2f}% of attacks")
new = lambda: dict(voice_bars=0, rest_bars=0, ge1=0, ge2=0, ge3=0, att=0, chrom=0)
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        rests(p["grid"], int(16 * num / den), c); chrom(p["grid"], p["key"], p["tonic"], c)
    show("Bach", c)
else:
    for d in sys.argv[1:]:
        c = new()
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]; key = np.load(m.replace("meta.json", "plan_key.npy"))
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")):
                g = np.load(x); rests(g, f["bar"], c); chrom(g, key, f["tonic"], c)
        show(d.split("_")[-1], c)
