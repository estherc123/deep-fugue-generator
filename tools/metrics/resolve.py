"""Dissonance resolution: Bach WTC vs composed sets, by number of sounding voices."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
DISS = {1, 2, 6, 10, 11}

def diss(ps, i, j):
    a, b = ps[i], ps[j]
    if a < 0 or b < 0: return False
    iv = abs(a - b) % 12
    if iv in DISS: return True
    lo = min(x for x in ps if x >= 0)
    return iv == 5 and lo in (a, b) and sum(x >= 0 for x in ps) >= 2

def piece(g, beat, stats):
    snd, _ = sounding(g); n, nv = snd.shape
    for t in range(0, n, beat):
        k = min(4, int((snd[t] >= 0).sum()))
        stats.setdefault(k, {"n": 0, "res": 0, "long": 0, "strong": 0, "strong_res": 0, "beats": 0})["beats"] += 1
    for i in range(nv):
        for j in range(i + 1, nv):
            t = 1
            while t < n:
                ps = snd[t]
                if diss(ps, i, j) and not diss(snd[t - 1], i, j):
                    t0 = t
                    while t < n and diss(snd[t], i, j) and snd[t][i] == snd[t0][i] and snd[t][j] == snd[t0][j]:
                        t += 1
                    k = int((snd[t0] >= 0).sum())
                    k = min(k, 4)
                    dur = (t - t0) / beat
                    strong = t0 % beat == 0
                    res = False
                    if t < n and snd[t][i] >= 0 and snd[t][j] >= 0 and not diss(snd[t], i, j):
                        mv = [abs(int(snd[t][v]) - int(snd[t0][v])) for v in (i, j)]
                        res = any(0 < m <= 2 for m in mv)
                    # approach: which voice made the dissonance (changed at t0), and how
                    app = "?"
                    for v, o in ((i, j), (j, i)):
                        if snd[t0][v] != snd[t0 - 1][v]:
                            if snd[t0 - 1][v] < 0: app = "entry"
                            else:
                                m = abs(int(snd[t0][v]) - int(snd[t0 - 1][v]))
                                app = "step" if m <= 2 else "leap"
                            break
                    else:
                        app = "held"
                    if snd[t0][i] != snd[t0 - 1][i] and snd[t0][j] != snd[t0 - 1][j]:
                        app = "both move"
                    s = stats.setdefault(k, {"n": 0, "res": 0, "long": 0, "strong": 0, "strong_res": 0, "beats": 0})
                    s[app] = s.get(app, 0) + 1
                    if app == "leap" and strong: s["leap_strong"] = s.get("leap_strong", 0) + 1
                    s["n"] += 1; s["res"] += res and dur <= 1; s["long"] += dur > 1
                    s["strong"] += strong; s["strong_res"] += strong and res and dur <= 1
                else:
                    t += 1
    return n

def show(name, stats, steps_beats):
    for k in sorted(stats):
        s = stats[k]
        if k < 3: continue
        print(f"{name:22s} {k} voices: dissonances {s['n']:6d}, resolved by step within a beat {100*s['res']/s['n']:4.0f}%, "
              f"held > 1 beat {100*s['long']/s['n']:4.0f}%, on the beat {100*s['strong']/s['n']:3.0f}% "
              f"(of those resolved {100*s['strong_res']/max(1,s['strong']):3.0f}%)")
        print("      per beat %.2f; approached: " % (s["n"] / max(1, s["beats"])) + ", ".join(
            f"{a} {100*s.get(a,0)/s['n']:.0f}%" for a in ("step", "held", "leap", "both move", "entry"))
            + f"; leapt into on the beat {100*s.get('leap_strong',0)/s['n']:.1f}%")

if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    st = {}
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_")
        num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        bar = int(16 * num / den) * 1  # steps per bar at 16th resolution
        bar = p["grid"].shape[0] and int(4 * num * 4 / den)
        beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
        piece(p["grid"], beat, st)
    show("Bach WTC", st, 0)
else:
    for d in sys.argv[1:]:
        st = {}
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]
            for gfile in glob.glob(m.replace("meta.json", "generated_*.npy")):
                piece(np.load(gfile), f["beat"], st)
        show(d.split("_")[-1], st, 0)
