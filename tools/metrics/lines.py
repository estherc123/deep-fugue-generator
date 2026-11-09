"""Line quality per voice (free material only for composed sets): how much each
voice "sings". Bach WTC vs composed sets.
- step%: melodic intervals of 1-2 semitones
- run: mean length (notes) of same-direction motion
- rhythm changes: share of consecutive notes with a different duration
- figure recurrence: share of one-beat figures (interval + rhythm pattern)
  that occur again in the same voice within the next 4 bars
Usage: lines.py bach | DIR..."""
import sys, glob, json, numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from fugue_data.generator.encode import NOTE0, STOI
def notes(col):
    out = []
    for s, t in enumerate(col):
        if NOTE0 <= t < NOTE0 + 88: out.append([s, 1, int(t)])
        elif t == STOI["HOLD"] and out and out[-1][0] + out[-1][1] == s: out[-1][1] += 1
    return out
def piece(g, beat, bar, c, mask=None):
    for v in range(g.shape[1]):
        ns = notes(g[:, v])
        if mask is not None:
            ns = [x for x in ns if not mask[x[0], v]]
        if len(ns) < 8: continue
        iv = [b[2] - a[2] for a, b in zip(ns, ns[1:]) if b[0] == a[0] + a[1]]
        iv = [x for x in iv if x != 0]
        c["iv"] += len(iv); c["step"] += sum(1 <= abs(x) <= 2 for x in iv)
        run, runs = 1, []
        for a, b in zip(iv, iv[1:]):
            if np.sign(a) == np.sign(b): run += 1
            else: runs.append(run); run = 1
        runs.append(run); c["runs"] += sum(runs); c["nruns"] += len(runs)
        d = [x[1] for x in ns]
        c["dur"] += len(d) - 1; c["dchg"] += sum(a != b for a, b in zip(d, d[1:]))
        # one-beat figures starting on a beat
        figs = {}
        by_beat = {}
        for x in ns: by_beat.setdefault(x[0] // beat, []).append(x)
        for b, xs in by_beat.items():
            if len(xs) < 2 or xs[0][0] % beat: continue
            f = tuple((x[0] - b * beat, y[2] - x[2]) for x, y in zip(xs, xs[1:]))
            figs[b] = f
        keys = sorted(figs)
        win = 4 * bar // beat
        for b in keys:
            c["figs"] += 1
            c["rec"] += any(figs.get(b2) == figs[b] for b2 in range(b + 1, b + win + 1))
def show(name, c):
    print(f"{name:10s} step {100*c['step']/c['iv']:.0f}%  run {c['runs']/c['nruns']:.2f} notes  "
          f"rhythm changes {100*c['dchg']/c['dur']:.0f}%  figure recurrence {100*c['rec']/c['figs']:.0f}%")
new = lambda: dict(iv=0, step=0, runs=0, nruns=0, dur=0, dchg=0, figs=0, rec=0)
if sys.argv[1] == "bach":
    from fugue_data.generator.encode import load_corpus
    c = new()
    for p in load_corpus(Path("."), detect_entries=False):
        if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
        mt = p["meter_tok"].split("_"); num, den = (int(mt[1]), int(mt[2])) if len(mt) == 3 else (4, 4)
        bar = int(16 * num / den); beat = bar // (num // 3) if den == 8 and num % 3 == 0 else bar // num
        piece(p["grid"], beat, bar, c, mask=np.isin(p["role"], (2, 3)))
    show("Bach free", c)
else:
    for d in sys.argv[1:]:
        c = new()
        for m in glob.glob(f"{d}/*/meta.json"):
            f = json.load(open(m))["form"]; F = np.load(m.replace("meta.json", "forced.npy")) >= 0
            for x in glob.glob(m.replace("meta.json", "generated_*.npy")):
                piece(np.load(x), f["beat"], f["bar"], c, mask=F)
        show(d.split("_")[-1] + " free", c)
