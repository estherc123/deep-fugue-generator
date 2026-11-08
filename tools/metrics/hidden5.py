"""Pseudo-parallel fifths per 100 bars: Bach WTC vs composed sets.
hid: both voices move in the same direction into a P5 (or P12) from another interval (any pair)
hid_leap: same, at least one voice leaps (>2 semitones)
hid_out: same, outer voices
beat5: the same pair is a P5 on two consecutive beats, both voices having moved in between (not already par5)
anti5: contrary motion from a P5 to a P5 (counted inside par5 by the audit; shown separately)"""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding
def piece(g, beat, bar, c):
    snd, att = sounding(g); n, nv = snd.shape
    c["bars"] += n / bar
    for a in range(nv):
        for b in range(a + 1, nv):
            prev = None
            for s in range(n):
                if snd[s, a] < 0 or snd[s, b] < 0:
                    prev = None; continue
                if not (att[s, a] or att[s, b]): continue
                cur = (int(snd[s, a]), int(snd[s, b]))
                if prev is not None and cur[0] != prev[0] and cur[1] != prev[1]:
                    da, db = cur[0] - prev[0], cur[1] - prev[1]
                    i0, i1 = abs(prev[0] - prev[1]) % 12, abs(cur[0] - cur[1]) % 12
                    if i1 == 7 and i0 not in (0, 7) and da * db > 0:
                        c["hid"] += 1
                        if max(abs(da), abs(db)) > 2: c["hid_leap"] += 1
                        live = np.flatnonzero(snd[s] >= 0)
                        if a == live[0] and b == live[-1]: c["hid_out"] += 1
                    if i0 == i1 == 7 and da * db < 0: c["anti5"] += 1
                prev = cur
            # consecutive beats
            for s in range(beat, n, beat):
                p0, p1 = snd[s - beat], snd[s]
                if min(p0[a], p0[b], p1[a], p1[b]) < 0: continue
                if abs(int(p0[a]) - int(p0[b])) % 12 == 7 and abs(int(p1[a]) - int(p1[b])) % 12 == 7 \
                        and p0[a] != p1[a] and p0[b] != p1[b]:
                    # skip if it is a direct parallel (no intermediate attack in either voice)
                    mid = att[s - beat + 1:s, a].any() or att[s - beat + 1:s, b].any()
                    if mid: c["beat5"] += 1
KEYS = ("hid", "hid_leap", "hid_out", "beat5", "anti5")
def show(name, c):
    print(f"{name:10s} per 100 bars: " + "  ".join(f"{k} {100 * c[k] / c['bars']:.1f}" for k in KEYS))
def new(): return {k: 0 for k in KEYS + ("bars",)}
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    for nvf in (3, 4):
        c = new()
        for p in load_corpus(Path("."), detect_entries=False):
            if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")) or p["nv"] != nvf: continue
            mt = p["meter_tok"].split("_")
            num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
            bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
            piece(p["grid"], beat, bar, c)
        show(f"Bach {nvf}v", c)
else:
    for d in sys.argv[1:]:
        for nvf in (3, 4):
            c = new()
            for m in glob.glob(f"{d}/*/meta.json"):
                f = json.load(open(m))["form"]
                if f["nv"] != nvf: continue
                for x in glob.glob(m.replace("meta.json", "generated_*.npy")):
                    piece(np.load(x), f["beat"], f["bar"], c)
            show(d.split("_")[-1] + f" {nvf}v", c)
