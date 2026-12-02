"""Proofreading pass: fix the forbidden-rule breaks the sampler let through.

The masks in `sample.generate` stop nearly every forbidden progression as it
is written, but a few slip past: a free note chosen before a written-in note
it could not see, a mask relaxed because every note was banned. A composer
would correct the wrong note; this does the same.

For every forbidden hit (bach_rules.FORBIDDEN), the notes involved that the
generator chose (never a written-in entry, pedal or final-chord constraint)
are each tried at nearby pitches (within a sixth either way). A change is kept
if it lowers the weighted rule cost of the surrounding bars (forbidden rules
weigh 20, the others 1, rules_select.rule_weights); ties go to the smaller
change. Repeated until no forbidden hit is left or nothing helps.
"""

from __future__ import annotations

import numpy as np

from .bach_rules import FORBIDDEN, check, notes
from .encode import MIDI_LO, NOTE0, STOI
from .labels import QUALS, QUAL_NAMES
from .rules_select import rule_weights

PAIR_RULES = {"par5", "par8", "hidden_outer", "crossing_bass", "lt_double"}


def _harm_penalty(g: np.ndarray, a: int, b: int, kw: dict,
                  chords: np.ndarray | None, beat_steps: int) -> float:
    """Extra harmonic safety cost (only active when chords is passed):
    prevents repair from introducing out-of-key notes, non-chord beat attacks,
    or harsh m2/M7 clashes across held notes."""
    if chords is None:
        return 0.0
    keys = kw.get("keys")
    tonic = int(kw.get("tonic", 0))
    mode = kw.get("mode", "major")
    rest, hold = STOI["REST"], STOI["HOLD"]
    n_notes = 88
    nv = g.shape[1]
    # Reconstruct sounding pitches on [a, b)
    snd = np.full((b - a, nv), -1, dtype=np.int16)
    for v in range(nv):
        cur = -1
        for t in range(a):
            tok = int(g[t, v])
            if tok == rest:
                cur = -1
            elif NOTE0 <= tok < NOTE0 + n_notes:
                cur = MIDI_LO + tok - NOTE0
        for t in range(a, b):
            tok = int(g[t, v])
            if tok == rest:
                cur = -1
            elif NOTE0 <= tok < NOTE0 + n_notes:
                cur = MIDI_LO + tok - NOTE0
            snd[t - a, v] = cur

    pen = 0.0
    for idx in range(b - a):
        t = a + idx
        c = int(chords[t]) if t < len(chords) else 0
        cpcs = None
        if c >= 2:
            qi = (c - 2) // 12
            rr = (c - 2) % 12
            if qi < len(QUAL_NAMES):
                cpcs = {(tonic + rr + iv) % 12 for iv in QUALS[QUAL_NAMES[qi]]}
        if keys is not None and t < len(keys):
            kt, kmin = keys[t]
        else:
            kt, kmin = tonic, (mode == "minor")
        sc = {(kt + x) % 12 for x in ((0, 2, 3, 5, 7, 8, 9, 10, 11) if kmin else (0, 2, 4, 5, 7, 9, 11))}

        live = [int(snd[idx, v]) for v in range(nv) if snd[idx, v] >= 0]
        on_beat = (beat_steps > 0 and (t % beat_steps == 0))
        for v in range(nv):
            m = int(snd[idx, v])
            if m < 0:
                continue
            pc = m % 12
            is_att = NOTE0 <= int(g[t, v]) < NOTE0 + n_notes
            if is_att and pc not in sc and (cpcs is None or pc not in cpcs):
                pen += 8.0
            if on_beat and cpcs is not None and pc not in cpcs:
                pen += 1.5
        # Harsh semitone / M7 clashes (especially on beats or sustained)
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                if abs(live[i] - live[j]) % 12 in (1, 11):
                    pen += 5.0 if on_beat else 2.5
    return pen


def _cost(g, a, b, kw, W, chords=None, beat_steps=4):
    hits = check(g[a:b], start=0, **{**kw, "keys": kw["keys"][a:b] if kw.get("keys") else None})
    base = sum(W.get(r, 1.0) for r, _, _ in hits)
    if chords is not None:
        base += _harm_penalty(g, a, b, kw, chords, beat_steps)
    return base, sum(1 for r, _, _ in hits if r in FORBIDDEN)


def repair(grid: np.ndarray, fixed: np.ndarray, kw: dict, bar: int, start: int = 0,
           max_passes: int = 4, final_from: int | None = None, final_pcs=None, bass_pcs=None,
           chords: np.ndarray | None = None, beat_steps: int = 4) -> tuple[np.ndarray, int]:
    """(repaired grid, notes changed). kw: check() keyword args (meter, tonic,
    mode, keys) for the whole grid."""
    g = grid.copy()
    W = rule_weights()
    W["final_cadence"] = 20.0
    changed = 0
    n, nv = g.shape
    for _ in range(max_passes):
        hits = [h for h in check(g, start=start, final=True, fixed=fixed, **kw) if h[0] in FORBIDDEN]
        if not hits:
            break
        improved = False
        ev = notes(g)
        for rule, s, v in hits:
            voices = [v]
            if rule in PAIR_RULES:
                voices += [w for w in range(nv) if w != v]
            cands = []
            for u in voices:
                k = next((j for j, e in enumerate(ev[u]) if e[0] <= s < e[1]), None)
                if k is None:
                    continue
                cands.append((u, ev[u][k]))
                if u == v and k > 0 and rule not in PAIR_RULES:
                    cands.append((u, ev[u][k - 1]))    # the free note leading into it
            for u, note in cands:
                if fixed[note[0], u]:
                    continue
                n0, n1, m = note
                a, b = max(0, n0 - bar), min(n, n1 + bar)
                base, base_f = _cost(g, a, b, kw, W, chords=chords, beat_steps=beat_steps)
                best = (base_f, base, 0, m)
                for dm in sorted(range(-9, 10), key=abs):
                    m2 = m + dm
                    if dm == 0 or not (36 <= m2 <= 86):
                        continue
                    if final_from is not None and n0 >= final_from:
                        ok = (bass_pcs if u == nv - 1 else final_pcs)
                        if m2 % 12 not in ok:
                            continue
                    g[n0, u] = NOTE0 + m2 - MIDI_LO
                    c, f = _cost(g, a, b, kw, W, chords=chords, beat_steps=beat_steps)
                    if (f < best[0]) or (f == best[0] and c < best[1] - 1e-9):
                        best = (f, c, dm, m2)
                    g[n0, u] = NOTE0 + m - MIDI_LO
                if best[2] != 0:
                    g[n0, u] = NOTE0 + best[3] - MIDI_LO
                    changed += 1
                    improved = True
                    ev = notes(g)
                    break
        if not improved:
            break
    return g, changed
