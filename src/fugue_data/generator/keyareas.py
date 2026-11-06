"""Key areas: a smoothed key segmentation (tonicizations folded into their area).

`local_keys` (encode.py) reads the key off a 3-bar Krumhansl window per bar; on
Bach it changes about 4 times per 10 bars, median region 2 bars, because every
tonicization (an answer in the dominant, a secondary dominant in a sequence)
moves the window. A key *area* is the larger unit a planner decides: "the next
section is in III". Here: per-bar Krumhansl correlations for the 24 keys, then
Viterbi with a cost for switching key (more for distant keys) and a bonus for a
key confirmed by a cadence. The costs are calibrated against the DCML experts'
`localkey` labels (`calibrate`).

Keys are (tonic pc, minor). `segment` returns one key per bar.
"""
from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .labels import KK_MAJOR, KK_MINOR, STEPS_PER_Q, _local_tonic, _pc_hist, notes_from_grid, notes_from_score

KEYS = [(t, m) for m in (0, 1) for t in range(12)]          # index = 12 * minor + tonic
_PROF = []
for _t, _m in KEYS:
    _PROF.append(np.roll(np.array(KK_MINOR if _m else KK_MAJOR, dtype=float), _t))
_PROF = np.array(_PROF)
_PROF = (_PROF - _PROF.mean(1, keepdims=True)) / _PROF.std(1, keepdims=True)

# defaults from `calibrate` (see progress/generator.md, "key areas")
SWITCH = 1.5          # cost of a key change (DCML best 2.0; fugues modulate more: Algomus cadence keys)
DIST = 1.0            # extra cost per step on the circle of fifths (key signatures)
WINDOW = 0            # bars either side added to each bar's histogram (weight HALF)
HALF = 0.5
CAD_BONUS = 1.0       # a cadence in key k at bar b


def _sig(k):
    """Key signature (fifths) of key index k."""
    t, m = KEYS[k]
    return ((t + 3) * 7 % 12 if m else t * 7 % 12)          # fifths mod 12


def _fifths_dist():
    d = np.zeros((24, 24))
    for i in range(24):
        for j in range(24):
            a = (_sig(i) - _sig(j)) % 12
            d[i, j] = min(a, 12 - a)
    return d


_FD = _fifths_dist()


def bar_scores(voices, n_steps: int, bar_steps: int, window: int = WINDOW, half: float = HALF) -> np.ndarray:
    """(n_bars, 24) Pearson correlation of each bar's pitch-class histogram
    (neighbouring bars weighted `half`) with the 24 Krumhansl profiles; 0 for silent bars."""
    nb = max(1, -(-n_steps // bar_steps))
    H = np.array([_pc_hist(voices, b * bar_steps, (b + 1) * bar_steps) for b in range(nb)])
    out = np.zeros((nb, 24))
    for b in range(nb):
        h = H[b].copy()
        for w in range(1, window + 1):
            if b - w >= 0:
                h += half * H[b - w]
            if b + w < nb:
                h += half * H[b + w]
        if h.sum() == 0 or h.std() == 0:
            continue
        z = (h - h.mean()) / h.std()
        out[b] = _PROF @ z / 12
    return out


def segment(scores: np.ndarray, switch: float = SWITCH, dist: float = DIST, scale: float = 4.0,
            cad: dict | None = None, cad_bonus: float = CAD_BONUS, home: int | None = None) -> list[int]:
    """Viterbi key index per bar. cad: {bar: key index} of detected cadences.
    home: key index the piece must start and end in (its global key)."""
    nb = len(scores)
    emit = scale * scores
    if cad:
        for b, k in cad.items():
            if 0 <= b < nb:
                emit[b, k] += cad_bonus
    T = -(switch + dist * _FD)
    np.fill_diagonal(T, 0.0)
    V = emit[0].copy()
    if home is not None:
        V += np.where(np.arange(24) == home, 0.0, -switch)
    bp = np.zeros((nb, 24), dtype=np.int16)
    for b in range(1, nb):
        a = V[:, None] + T
        bp[b] = a.argmax(0)
        V = a.max(0) + emit[b]
    if home is not None:
        V = V + np.where(np.arange(24) == home, 0.0, -switch)
    k = int(V.argmax())
    out = [k] * nb
    for b in range(nb - 1, 0, -1):
        out[b] = k
        k = int(bp[b, k])
    out[0] = k
    return out


def areas_from_keys(keys: list[int], bar_steps: int) -> list[dict]:
    """[{start_bar, end_bar, key: (tonic, minor)}] runs of the per-bar keys."""
    out = []
    for b, k in enumerate(keys):
        if out and out[-1]["k"] == k:
            out[-1]["end_bar"] = b + 1
        else:
            out.append({"start_bar": b, "end_bar": b + 1, "k": k})
    for a in out:
        a["key"] = KEYS[a.pop("k")]
    return out


def key_index(tonic: int, minor: bool) -> int:
    return 12 * int(bool(minor)) + tonic % 12


ENTRY_BONUS = 0.0     # a fugue entry at a non-dominant level names its key (see entry_evidence)


def entry_evidence(entries, tonic: int, minor: bool, nb: int, bar_steps: int, scores=None,
                   bonus: float = ENTRY_BONUS) -> np.ndarray:
    """(n_bars, 24) bonus for the key an entry is in. An entry at the subject's
    level or a level other than the fifth names its key (mode: the better
    Krumhansl fit of the two over the entry); one at the fifth is ambiguous
    (an answer in the area, or the subject in the dominant) and adds nothing."""
    ev = np.zeros((nb, 24))
    for e in entries or ():
        if not e.get("complete", True):
            continue
        lvl = int(e.get("transpose", 0)) % 12
        if lvl in (5, 7):
            continue
        t = (tonic + lvl) % 12
        b0, b1 = e["start"] // bar_steps, max(e["start"] // bar_steps + 1, -(-e["end"] // bar_steps))
        b1 = min(nb, b1)
        if b0 >= nb:
            continue
        if lvl == 0:
            ks = [key_index(t, minor)]
        elif scores is not None:
            ks = [max((key_index(t, False), key_index(t, True)), key=lambda k: scores[b0:b1, k].sum())]
        else:
            ks = [key_index(t, minor)]
        for k in ks:
            ev[b0:b1, k] += bonus
    return ev


def piece_areas(voices, n_steps: int, bar_steps: int, tonic: int, minor: bool,
                cadences: list | None = None, entries: list | None = None,
                entry_bonus: float | None = None, **kw) -> list[int]:
    """Per-bar key index of a piece (home key forced at both ends)."""
    sc = bar_scores(voices, n_steps, bar_steps)
    if entries:
        sc = sc + entry_evidence(entries, tonic, minor, len(sc), bar_steps, sc,
                                 ENTRY_BONUS if entry_bonus is None else entry_bonus) / kw.get("scale", 4.0)
    cad = {}
    for c in cadences or ():
        if c.get("type") in ("PAC", "IAC"):
            cad[c["step"] // bar_steps] = key_index(c["key_pc"], c["minor"])
    return segment(sc, cad=cad, home=key_index(tonic, minor), **kw)


def grid_areas(grid: np.ndarray, bar_steps: int, tonic: int, minor: bool, **kw) -> list[int]:
    return piece_areas(notes_from_grid(grid), len(grid), bar_steps, tonic, minor, **kw)


# --------------------------------------------------------------------------- #
# Calibration against DCML localkey
# --------------------------------------------------------------------------- #
def dcml_pieces(root: Path):
    """(voices, n_steps, bar_steps, tonic, minor, gold per-bar key index, cadences)."""
    from .labels import cadences, chords, harmonic_unit
    rows = [json.loads(l) for l in (root / "manifests" / "baroque_manifest.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("harmonies") and r["status"] == "ok"]
    for r in rows:
        f = root / "data" / "canonical_baroque" / f"{r['piece_id']}.json"
        if not f.exists():
            continue
        score = json.loads(f.read_text())
        with (root / r["harmonies"]).open() as fh:
            hs = [h for h in csv.DictReader(fh, delimiter="\t") if h["quarterbeats"] not in ("", None)]
        if len(hs) < 8:
            continue
        mm = (score.get("meter_map") or [{"numerator": 4, "denominator": 4}])[0]
        meter = (mm["numerator"], mm["denominator"])
        bar_steps = int(Fraction(4 * meter[0], meter[1]) * STEPS_PER_Q)
        n_steps = int(Fraction(score["quarter_length_total"]) * STEPS_PER_Q)
        voices = notes_from_score(score)
        try:
            gk = [(int(Fraction(h["quarterbeats"]) * STEPS_PER_Q), _local_tonic(h["globalkey"], h["localkey"]))
                  for h in hs]
            home = _local_tonic(hs[0]["globalkey"], "i" if hs[0]["globalkey"][0].islower() else "I")
        except (KeyError, IndexError, ValueError):
            continue
        nb = -(-n_steps // bar_steps)
        gold, k = [], 0
        for b in range(nb):
            mid = b * bar_steps + bar_steps // 2
            while k + 1 < len(gk) and gk[k + 1][0] <= mid:
                k += 1
            gold.append(key_index(*gk[k][1]))
        unit = harmonic_unit(meter)
        ch = chords(voices, n_steps, unit, bar_steps)
        cads = cadences(ch, voices, unit, bar_steps, meter, home[0])
        yield r["piece_id"], voices, n_steps, bar_steps, home[0], home[1], gold, cads


def region_stats(seqs):
    lens, changes, bars = [], 0, 0
    for s in seqs:
        r = areas_from_keys(s, 1)
        lens += [a["end_bar"] - a["start_bar"] for a in r]
        changes += len(r) - 1
        bars += len(s)
    lens = np.array(lens)
    return {"changes_per_10": 10 * changes / bars, "median": float(np.median(lens)), "mean": float(lens.mean())}


def boundary_f1(gold, pred, tol=1):
    gb = [b for b in range(1, len(gold)) if gold[b] != gold[b - 1]]
    pb = [b for b in range(1, len(pred)) if pred[b] != pred[b - 1]]
    hg = sum(any(abs(g - p) <= tol for p in pb) for g in gb)
    hp = sum(any(abs(g - p) <= tol for g in gb) for p in pb)
    return hg, len(gb), hp, len(pb)


def calibrate(root: Path, grid=None, out: Path | None = None):
    data = list(dcml_pieces(root))
    print(f"{len(data)} DCML pieces, {sum(len(d[6]) for d in data)} bars")
    scores = {d[0]: bar_scores(d[1], d[2], d[3]) for d in data}
    golds = [d[6] for d in data]
    gs = region_stats(golds)
    print(f"gold: changes/10 bars {gs['changes_per_10']:.2f}, median region {gs['median']:.1f}, mean {gs['mean']:.1f}")
    grid = grid or [(sw, di, cb) for sw in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0) for di in (0.0, 0.25, 0.5, 1.0)
                    for cb in (0.0, 1.0, 2.0)]
    res = []
    for sw, di, cb in grid:
        preds, acc, n, bf = [], 0, 0, np.zeros(4)
        for d in data:
            pid, _, _, _, tonic, minor, gold, cads = d
            cad = {c["step"] // d[3]: key_index(c["key_pc"], c["minor"]) for c in cads if c["type"] in ("PAC", "IAC")}
            p = segment(scores[pid], sw, di, cad=cad, cad_bonus=cb, home=key_index(tonic, minor))
            preds.append(p)
            acc += sum(int(a == b) for a, b in zip(p, gold))
            n += len(gold)
            bf += boundary_f1(gold, p)
        st = region_stats(preds)
        rec, prec = bf[0] / max(1, bf[1]), bf[2] / max(1, bf[3])
        f1 = 2 * rec * prec / max(1e-9, rec + prec)
        res.append({"switch": sw, "dist": di, "cad_bonus": cb, "bar_acc": acc / n, "boundary_f1": f1,
                    "boundary_p": prec, "boundary_r": rec, **st})
    res.sort(key=lambda r: -(r["bar_acc"] + 0.5 * r["boundary_f1"]))
    for r in res[:12]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    # the 3-bar window used today (local_keys), for reference
    from .encode import local_keys  # noqa: F401  (same estimator as the bar scores with window 1, half 1)
    acc = n = 0
    preds = []
    for d in data:
        sc = bar_scores(d[1], d[2], d[3], window=1, half=1.0)
        p = [int(x) for x in sc.argmax(1)]
        preds.append(p)
        acc += sum(int(a == b) for a, b in zip(p, d[6]))
        n += len(d[6])
    st = region_stats(preds)
    print(f"per-bar argmax (local_keys-like): bar_acc {acc / n:.3f}, changes/10 {st['changes_per_10']:.2f}, median {st['median']:.1f}")
    if out:
        out.write_text(json.dumps({"gold": gs, "results": res}, indent=1))
    return res


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parents[3]
    calibrate(root, out=Path(sys.argv[1]) if len(sys.argv) > 1 else None)
