"""Vertical intervals on the beat (rule VI-1 in research/bach_fugue_rules.md).

For every beat onset (and separately downbeats, beats where some voice attacks,
off-beat attack points for contrast) count the interval class between every pair
of sounding voices and between the outer pair (highest vs lowest sounding pitch),
the share of beats on which every pair is consonant, the outer pair's 3rd/6th
share, cadence-arrival beats vs the rest, 2-voice vs fuller texture, and how the
dissonances on the beat are treated (prepared / suspension-like, accented step
dissonance = accented passing or neighbour tone, leapt-to = appoggiatura, other).

usage:  PYTHONPATH=src .venv/bin/python tools/metrics/beat_intervals.py bach | DIR...
  bach   Bach's WTC fugues from the corpus (beat phase from the corpus bar/beat
         features, so anacruses are handled; cadence arrivals from the labels)
  DIR    a composed set (*/generated_[12].npy, */meta.json form.beat/bar/cadences);
         the prompt (meta prompt_steps) is skipped.
  --all  in DIR mode, keep the prompt.
"""
import sys, glob, json
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.bach_rules import sounding

CLS = ["P1/P8", "3rd", "6th", "P5", "P4", "2nd", "7th", "TT"]
IC2CLS = {0: "P1/P8", 1: "2nd", 2: "2nd", 3: "3rd", 4: "3rd", 5: "P4", 6: "TT",
          7: "P5", 8: "6th", 9: "6th", 10: "7th", 11: "7th"}
IMPERF = {3, 4, 8, 9}
PERF = {0, 7}


def beat_len(num, den):
    bar = 16 * num // den
    beat = bar // (num // 3) if den in (8, 16) and num % 3 == 0 and num > 3 else bar // num
    if den == 8 and num == 3:
        beat = bar                      # 3/8: one beat per bar
    return bar, max(1, beat)


def new():
    return {k: Counter() for k in ("all", "outer", "att", "outer_att", "down", "outer_down",
                                   "off", "outer_off", "outer_cad", "outer_nocad",
                                   "outer_2v", "outer_3v", "diss", "beats", "span", "uni")}


def next_change(snd, s, v, lim):
    """(step offset, semitone move) of voice v's next pitch change after s within lim, else None."""
    p = snd[s, v]
    for k in range(s + 1, min(len(snd), s + lim + 1)):
        q = snd[k, v]
        if q != p:
            return (k - s, int(q) - int(p)) if q >= 0 else None
    return None


def prepared(snd, att, s, v):
    return s > 0 and snd[s - 1, v] == snd[s, v] and snd[s, v] >= 0


def approach(snd, s, v):
    for k in range(s - 1, -1, -1):
        if snd[k, v] != snd[s, v]:
            return None if snd[k, v] < 0 else int(snd[s, v]) - int(snd[k, v])
    return None


def classify_diss(snd, att, s, a, b, beat):
    """Treatment of a dissonant pair (voices a, b) at beat onset s.  The voice that
    moves first is taken as the dissonant one: a prepared (held / re-struck) note that
    steps down before the other moves is a suspension; an attacked note that leaves by
    step first is an accented passing/neighbour tone (stepped to) or an appoggiatura
    (leapt to)."""
    nc = {v: next_change(snd, s, v, 2 * beat) for v in (a, b)}
    first = sorted((v for v in (a, b) if nc[v]), key=lambda v: nc[v][0])
    for v in first:
        w = b if v == a else a
        if nc[w] and nc[w][0] < nc[v][0]:
            continue
        mv = nc[v][1]
        if prepared(snd, att, s, v):
            if -2 <= mv < 0:
                return "suspension (prepared, resolves down by step)"
            if 0 < mv <= 2:
                return "prepared, resolves up by step (retardation / held 7th rising)"
        elif 1 <= abs(mv) <= 2 and nc[v][0] <= beat:
            ap = approach(snd, s, v)
            return ("appoggiatura (leapt to, left by step)" if ap is not None and abs(ap) > 2
                    else "accented passing/neighbour (step in, step out)")
    if nc[a] and nc[b] and nc[a][0] == nc[b][0]:
        return "both move together (chord change: 7th/TT chord tones, 6/4)"
    return "other (chordal 7th/TT held, pedal, left by leap, or unresolved within 2 beats)"


def count(g, c, bar, beat, phase=0, start=0, cads=()):
    snd, att = sounding(g)
    cads = set(cads)
    n = len(snd)
    prev_outer_imp = None
    for s in range(start, n):
        pos = (s - phase) % bar
        on_beat = pos % beat == 0
        ps = [(int(snd[s, v]), v) for v in range(snd.shape[1]) if snd[s, v] >= 0]
        if len(ps) < 2:
            if on_beat: prev_outer_imp = None
            continue
        any_att = bool(att[s].any())
        if not on_beat and not any_att:
            continue
        lo = min(p for p, _ in ps); hi = max(p for p, _ in ps)
        oic = (hi - lo) % 12
        ocl = IC2CLS[oic]
        if not on_beat:
            c["outer_off"][ocl] += 1
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    if att[s, ps[i][1]] or att[s, ps[j][1]]:
                        c["off"][IC2CLS[abs(ps[i][0] - ps[j][0]) % 12]] += 1
            continue
        down = pos == 0
        c["beats"]["n"] += 1
        c["outer"][ocl] += 1
        c["span"]["unison" if hi == lo else "P8" if hi - lo == 12 else ">=P15" if oic == 0 else "P5" if hi - lo == 7 else "P12+" if oic == 7 else "x"] += 1
        if any_att: c["outer_att"][ocl] += 1
        if down: c["outer_down"][ocl] += 1
        near_cad = any(0 <= k - s <= beat for k in cads)   # arrival beat or within a beat before
        c["outer_cad" if near_cad else "outer_nocad"][ocl] += 1
        c["outer_2v" if len(ps) == 2 else "outer_3v"][ocl] += 1
        allcons = True; allimp_or_upper4 = True
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                (p, a), (q, b) = ps[i], ps[j]
                ic = abs(p - q) % 12
                cl = IC2CLS[ic]
                c["all"][cl] += 1
                if p == q: c["uni"]["unison"] += 1
                if att[s, a] or att[s, b]: c["att"][cl] += 1
                if down: c["down"][cl] += 1
                with_bass = min(p, q) == lo
                diss = ic in (1, 2, 6, 10, 11) or (ic == 5 and with_bass)
                if diss:
                    allcons = False
                    c["diss"][classify_diss(snd, att, s, a, b, beat)] += 1
                    c["diss"]["n"] += 1
        c["beats"]["allcons"] += allcons
        c["beats"]["outer_imp"] += oic in IMPERF
        c["beats"]["outer_perf"] += oic in PERF
        if len(ps) == 2: c["beats"]["n2"] += 1; c["beats"]["imp2"] += oic in IMPERF
        imp = oic in IMPERF
        if prev_outer_imp is not None:
            c["beats"]["trans"] += 1
            c["beats"]["imp_imp"] += prev_outer_imp and imp
            c["beats"]["imp_prev"] += prev_outer_imp
        prev_outer_imp = imp


def dist(cn):
    t = sum(cn.values()) or 1
    return "  ".join(f"{k} {100 * cn[k] / t:4.1f}" for k in CLS) + f"   (n={sum(cn.values())})"


def show(name, c):
    b = c["beats"]; n = max(1, b["n"])
    print(f"=== {name}: {b['n']} beats with 2+ voices sounding")
    for k, lab in (("all", "all pairs, beat onsets"), ("att", "all pairs, >=1 of the two attacks"),
                   ("down", "all pairs, downbeats"), ("off", "all pairs, off-beat attacks (contrast)"),
                   ("outer", "outer pair, beat onsets"), ("outer_att", "outer, a voice attacks"),
                   ("outer_down", "outer, downbeats"), ("outer_off", "outer, off-beat attacks"),
                   ("outer_2v", "outer, 2-voice beats"), ("outer_3v", "outer, 3+ voices"),
                   ("outer_cad", "outer, cadence arrival (+1 beat before)"), ("outer_nocad", "outer, not cadential")):
        print(f"  {lab:42s} {dist(c[k])}")
    print(f"  beats with every pair consonant (P4 vs lowest = dissonant): {100 * b['allcons'] / n:.1f}%")
    print(f"  outer pair 3rd/6th (incl. compounds): {100 * b['outer_imp'] / n:.1f}%   perfect: {100 * b['outer_perf'] / n:.1f}%"
          f"   2-voice beats 3rd/6th: {100 * b['imp2'] / max(1, b['n2']):.1f}%")
    print(f"  outer 3rd/6th followed by 3rd/6th on the next beat: {100 * b['imp_imp'] / max(1, b['imp_prev']):.1f}%")
    sp = c["span"]
    print(f"  outer perfect by size (% of beats): unison {100 * sp['unison'] / n:.1f}  octave {100 * sp['P8'] / n:.1f}  "
          f"2+ octaves {100 * sp['>=P15'] / n:.1f}  P5 {100 * sp['P5'] / n:.1f}  P12+ {100 * sp['P12+'] / n:.1f};  "
          f"exact unisons among all beat pairs {100 * c['uni']['unison'] / max(1, sum(c['all'].values())):.1f}%")
    if c.get("piece"):
        r = np.array(c["piece"])
        print(f"  per piece outer 3rd/6th: median {np.median(r):.1f}%  range {r.min():.1f}-{r.max():.1f}%  (n={len(r)})")
    d = c["diss"]; dn = max(1, d["n"])
    print(f"  dissonant pairs on beats: {d['n']} ({100 * d['n'] / max(1, sum(c['all'].values())):.1f}% of pairs); treatment:")
    for k, v in d.most_common():
        if k != "n": print(f"     {100 * v / dn:5.1f}%  {k}")


def main(args):
    if "bach" in args:
        from fugue_data.generator.encode import load_corpus
        c = new()
        for p in load_corpus(Path("."), detect_entries=False):
            if not p["piece_id"].startswith(("bach_wtc1", "bach_wtc2")): continue
            num, den = map(int, p["meter_tok"].split("_")[1:])
            bar, beat = beat_len(num, den)
            f = p["feats"]
            ds = np.flatnonzero((f["beat"] == 1) & (f["sub"] == 1))
            phase = int(ds[0]) % bar if len(ds) else 0
            cads = np.flatnonzero(p["to_cad"] == 1)
            n0, i0 = c["beats"]["n"], c["beats"]["outer_imp"]
            count(p["grid"], c, bar, beat, phase, 0, cads)
            c.setdefault("piece", []).append(100 * (c["beats"]["outer_imp"] - i0) / max(1, c["beats"]["n"] - n0))
        show("Bach WTC fugues", c)
    keep_prompt = "--all" in args
    for d in [a for a in args if a not in ("--all", "bach")]:
        c = new()
        for m in sorted(glob.glob(f"{d}/*/meta.json")):
            meta = json.load(open(m)); fm = meta["form"]
            st = 0 if keep_prompt else int(meta.get("prompt_steps", 0))
            cads = [x["step"] for x in fm.get("cadences", [])]
            for x in sorted(glob.glob(str(Path(m).parent / "generated_*.npy"))):
                n0, i0 = c["beats"]["n"], c["beats"]["outer_imp"]
                count(np.load(x), c, fm["bar"], fm["beat"], 0, st, cads)
                c.setdefault("piece", []).append(100 * (c["beats"]["outer_imp"] - i0) / max(1, c["beats"]["n"] - n0))
        show(d.rstrip("/").split("/")[-1], c)


if __name__ == "__main__":
    main(sys.argv[1:] or ["bach"])
