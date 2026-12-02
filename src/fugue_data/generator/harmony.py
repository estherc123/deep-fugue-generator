"""Harmony planner: a chord for every harmonic unit, given the form plan.

    PYTHONPATH=src python -m fugue_data.generator.harmony fit      # -> data/models/harmony.json

A hidden Markov model over chords relative to the local key:

- **States**: (root relative to the local tonic, quality, inversion), with
  quality in labels.QUAL_NAMES and inversion 0 (root in the bass) or 1 (third
  in the bass); state "N" for no chord.
- **Transitions**: counted from the chord labels (labels.py) of every training
  piece, separately for major and minor local keys, with add-k smoothing. A
  chord repeating is a transition too, so harmonic rhythm comes with it.
- **Emissions**: notes the plan fixes (subject entries) should be chord tones
  of the unit they start in: a fixed note that is a chord tone scores 0, one
  that is not scores log(EMIT_NCT).
- **Constraints**: cadences fix their last chords (PAC: predominant -> V(7) ->
  I; HC: -> V), sequences fix their roots (descending fifths, rising 5-6,
  falling steps), pedals restrict chords to those that sound acceptable over
  the pedal tone.

Chords are drawn by forward filtering / backward sampling, so the progression
is a sample from the model given the constraints, not one fixed answer.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .labels import QUALS, QUAL_NAMES

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "data" / "models" / "harmony.json"
EMIT_NCT = 0.05          # a fixed note struck on the unit that is not a chord tone
EMIT_WEAK_NCT = 0.5
AUG2_CLASH = -3.0
CHROM_CLASH = -3.0      # one struck inside the unit (passing or neighbour tones are normal)
STATES = [(r, q, inv) for r in range(12) for q in QUAL_NAMES for inv in (0, 1)] + [None]
SIDX = {s: i for i, s in enumerate(STATES)}


def state_of(root, qual, bass, tonic):
    if root is None:
        return None
    r = (root - tonic) % 12
    inv = 1 if bass is not None and (bass - root) % 12 in (3, 4) else 0
    return (r, qual, inv)


def fit(out: Path = MODEL, k: float = 0.05) -> dict:
    splits = {}
    for f in ("splits.jsonl", "baroque_splits.jsonl"):
        for line in (ROOT / "manifests" / f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                splits[r["piece_id"]] = r["split"]
    S = len(STATES)
    counts = {"major": np.full((S, S), k), "minor": np.full((S, S), k)}
    init = {"major": np.full(S, k), "minor": np.full(S, k)}
    n_pieces = 0
    for f in sorted((ROOT / "data" / "labels").glob("*.json")):
        if splits.get(f.stem) != "train":
            continue
        lab = json.loads(f.read_text())
        ch, keys = lab["chords"], lab["chord_keys"]
        prev = None
        for (root, q, bass), (kt, minor) in zip(ch, keys):
            m = "minor" if minor else "major"
            st = SIDX[state_of(root, q, bass, kt)]
            if prev is None:
                init[m][st] += 1
            else:
                counts[m][prev, st] += 1
            prev = st
        n_pieces += 1
    model = {"states": [list(s) if s else None for s in STATES], "pieces": n_pieces}
    for m in ("major", "minor"):
        T = counts[m] / counts[m].sum(1, keepdims=True)
        model[m] = {"log_trans": np.log(T).round(4).tolist(),
                    "log_init": np.log(init[m] / init[m].sum()).round(4).tolist()}
    out.write_text(json.dumps(model))
    return model


_M = None


def load():
    global _M
    if _M is None:
        m = json.loads(MODEL.read_text())
        for mode in ("major", "minor"):
            m[mode]["log_trans"] = np.array(m[mode]["log_trans"])
            m[mode]["log_init"] = np.array(m[mode]["log_init"])
        _M = m
    return _M


def chord_pcs(state, tonic):
    r, q, inv = state
    return {(tonic + r + t) % 12 for t in QUALS[q]}


# Chords at home in a key: the diatonic ones plus the chromatic chords Bach
# uses routinely (secondary dominants and leading-tone chords;
# in minor the major V and the raised-6th chords of the melodic
# minor). (root relative to the tonic, qualities). Others are penalised by
# OUT_OF_KEY so they appear only when a constraint asks for them (the
# Neapolitan, a Picardy third): the chord
# labels the model was fitted on are ~75% accurate, and sampling from the raw
# table produced E minor in G minor and B major in E-flat major.
VOCAB = {
    "major": {0: ("maj", "maj7", "dom7"), 2: ("min", "min7", "maj", "dom7"),
              4: ("min", "min7", "maj", "dom7"), 5: ("maj", "maj7", "min"),
              7: ("maj", "dom7"), 9: ("min", "min7", "maj", "dom7"),
              11: ("dim", "hdim7", "dim7"), 6: ("dim", "dim7", "hdim7"),
              8: ("dim7",)},
    "minor": {0: ("min", "dom7"), 2: ("dim", "hdim7", "maj", "dom7", "min"),
              3: ("maj", "maj7"), 5: ("min", "min7", "maj"), 7: ("maj", "dom7", "min"),
              8: ("maj", "maj7"), 10: ("maj", "dom7"), 11: ("dim", "dim7", "hdim7"),
              6: ("dim", "dim7", "hdim7")},
}
OUT_OF_KEY = -6.0
MINOR_V = -1.5            # v (minor) as the dominant of a minor key: Bach uses V
_PRIOR = {}


def key_prior(minor: bool) -> np.ndarray:
    if minor not in _PRIOR:
        voc = VOCAB["minor" if minor else "major"]
        pr = np.zeros(len(STATES))
        for i, st in enumerate(STATES):
            if st is None:
                continue
            r, q, _ = st
            if q not in voc.get(r, ()):
                pr[i] = OUT_OF_KEY
            elif minor and r == 7 and q == "min":
                pr[i] = MINOR_V
        _PRIOR[minor] = pr
    return _PRIOR[minor]


SEVENTH_SHARE = {"dom7": 1.0, "hdim7": 0.6, "dim7": 0.8, "min7": 0.25, "maj7": 0.0}


def plan_chords(n_units: int, keys: list, fixed_notes: list, allowed: list | None,
                rng: np.random.Generator, temperature: float = 1.0,
                weak_notes: list | None = None, seventh_bonus: float = 0.0,
                stay_bonus: float = 0.0, per_bar_units: int = 2,
                bass_smooth: float = 0.0) -> list:
    """Sample one state per unit.

    keys[u] = (tonic_pc, minor); fixed_notes[u] = pitch classes the plan fixes
    at unit u (may be empty); allowed[u] = None or a set of state indices the
    unit must take (cadences, sequences, pedals); weak_notes[u] = pitch
    classes the plan fixes inside unit u, after its first step."""
    m = load()
    S = len(STATES)
    emit = np.zeros((n_units, S))
    cache = {}
    for u in range(n_units):
        kt, minor = keys[u]
        ext = {(kt + x) % 12 for x in ((0, 2, 3, 5, 7, 8, 9, 10, 11) if minor else (0, 2, 4, 5, 7, 9, 11))}
        for i, st in enumerate(STATES):
            if st is None:
                emit[u, i] = -20.0 if fixed_notes[u] else -3.0
                continue
            key = (kt, st)
            if key not in cache:
                cache[key] = chord_pcs(st, kt)
            pcs = cache[key]
            for pc in fixed_notes[u]:
                if pc not in pcs:
                    emit[u, i] += np.log(EMIT_NCT)
                    if pc not in ext and ((pc + 1) % 12 in pcs or (pc - 1) % 12 in pcs):
                        emit[u, i] += CHROM_CLASH
            for pc in (weak_notes[u] if weak_notes else ()):
                if pc not in pcs:
                    emit[u, i] += np.log(EMIT_WEAK_NCT)
                    # an entry note foreign to the key a semitone from a chord
                    # tone (B natural over B-flat major in G minor, where the
                    # next entry starts on a pickup)
                    if pc not in ext and ((pc + 1) % 12 in pcs or (pc - 1) % 12 in pcs):
                        emit[u, i] += CHROM_CLASH
                    # the leading tone against a chord holding the 6th degree
                    # (F# over E-flat in G minor): an augmented 2nd
                    if minor and (pc - kt) % 12 == 11 and (kt + 8) % 12 in pcs:
                        emit[u, i] += AUG2_CLASH
        emit[u] += key_prior(bool(minor))
        if seventh_bonus:
            # Bach's labelled chords are 43% sevenths (dom7 13%); the planner's 25%
            for i, st in enumerate(STATES):
                if st is not None and len(QUALS[st[1]]) == 4:
                    # mostly the dominant-function sevenths (V7, vii-half-dim / dim7)
                    emit[u, i] += seventh_bonus * SEVENTH_SHARE.get(st[1], 0.0)
        if bass_smooth > 0:
            # Gently favor first-inversion chords mid-phrase so the bass moves stepwise like Bach
            for i, st in enumerate(STATES):
                if st is not None and st[2] == 1:
                    emit[u, i] += 0.35 * bass_smooth
        if allowed is not None and allowed[u] is not None:
            mask = np.full(S, -np.inf)
            mask[list(allowed[u])] = 0
            emit[u] += mask
    # Precompute relative bass pitch class per state for stepwise bass-line smoothing
    bass_rel = np.full(S, -1, dtype=np.int16)
    is_root_pos = np.zeros(S, dtype=bool)
    if bass_smooth > 0:
        for i, st in enumerate(STATES):
            if st is not None:
                r, q, inv = st
                bass_rel[i] = r if inv == 0 else (r + QUALS[q][1]) % 12
                is_root_pos[i] = (inv == 0)
        br_diff = np.abs(bass_rel[:, None] - bass_rel[None, :]) % 12
        valid_b = (bass_rel[:, None] >= 0) & (bass_rel[None, :] >= 0)
        bass_step_mat = np.zeros((S, S), dtype=np.float64)
        bass_step_mat[valid_b & np.isin(br_diff, (1, 2, 10, 11))] += 0.9 * bass_smooth
        bass_step_mat[valid_b & np.isin(br_diff, (5, 7)) & is_root_pos[:, None] & is_root_pos[None, :]] -= 0.45 * bass_smooth
    else:
        bass_step_mat = None
    # Transitions are relative to the local key; across a key change, map the
    # previous state into the new key's frame by its absolute root.
    def trans(u):
        kt, minor = keys[u]
        T = m["minor" if minor else "major"]["log_trans"] / temperature
        if bass_step_mat is not None or (stay_bonus > 0 and per_bar_units > 1 and (u % per_bar_units != 0)):
            T = T.copy()
        if bass_step_mat is not None:
            T += bass_step_mat
        if stay_bonus > 0 and per_bar_units > 1 and (u % per_bar_units != 0) and (u == 0 or keys[u - 1][0] == kt):
            # Gently prolong harmony on weak subdivisions inside a bar (smoother harmonic rhythm)
            idx_d = np.arange(S)
            T[idx_d, idx_d] += stay_bonus
        if u > 0 and keys[u - 1][0] != kt:
            shift = (keys[u - 1][0] - kt) % 12
            perm = np.arange(S)
            for i, st in enumerate(STATES):
                if st is not None:
                    perm[i] = SIDX[((st[0] + shift) % 12, st[1], st[2])]
            out = np.full((S, S), -np.inf)
            out[np.arange(S)] = T[perm]
            return out
        return T
    alpha = np.zeros((n_units, S))
    kt0, minor0 = keys[0]
    alpha[0] = m["minor" if minor0 else "major"]["log_init"] + emit[0]
    Ts = [None] + [trans(u) for u in range(1, n_units)]
    for u in range(1, n_units):
        a = alpha[u - 1][:, None] + Ts[u]
        mx = a.max(0)
        alpha[u] = mx + np.log(np.exp(a - mx).sum(0) + 1e-300) + emit[u]
    states = [0] * n_units
    p = np.exp(alpha[-1] - alpha[-1].max())
    states[-1] = int(rng.choice(S, p=p / p.sum()))
    for u in range(n_units - 2, -1, -1):
        lp = alpha[u] + Ts[u + 1][:, states[u + 1]]
        p = np.exp(lp - lp.max())
        states[u] = int(rng.choice(S, p=p / p.sum()))
    return [STATES[s] for s in states]


def state_ids(r: int, quals, invs=(0, 1)) -> set:
    return {SIDX[(r % 12, q, i)] for q in quals for i in invs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.parse_args(argv)
    m = fit()
    print(f"fitted on {m['pieces']} training pieces -> {MODEL}")
    T = np.exp(np.array(m["major"]["log_trans"]))
    I = SIDX[(0, "maj", 0)]
    top = np.argsort(T[SIDX[(7, "dom7", 0)]])[::-1][:6]
    print("major: after V7 ->", [(STATES[t], round(float(T[SIDX[(7, 'dom7', 0)], t]), 3)) for t in top])
    top = np.argsort(T[SIDX[(5, "maj", 0)]])[::-1][:6]
    print("major: after IV ->", [(STATES[t], round(float(T[SIDX[(5, 'maj', 0)], t]), 3)) for t in top])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
