"""Form planner: decides the large events of a fugue from its subject alone.

    PYTHONPATH=src python -m fugue_data.generator.form_planner --subject-from bach_wtc1_fugue_02

The decisions and their probabilities come from research/bach_fugue_techniques.md
(§3, "Decision rules for the form planner"), corrected by what the project's
own labels measure on 108 training fugues (labels.py): episodes median 4 bars
(10-90%: 1-14), 3.3 voices on average in episodes, stretto in 43% of fugues,
inversion 20%, augmentation 6%, pedals at a median 75% of the piece.

Plan, in order:
1. **Exposition**: every voice enters once, subject / answer alternating; the
   answer is *tonal* (scale degree 5 in the subject's head is answered by 1,
   not 2: research/bach_fugue_rules.md FG-2); last entry in an outer voice;
   sometimes a one-bar codetta before the third entry.
2. **Middle section**: 2-4 entry groups in closely related keys (minor: III
   first p 0.6, then v, iv, VI, VII; major: vi p 0.45, V 0.35, iii/ii 0.2), no
   key twice, the group before the return in IV/iv with p 0.45. A group is one
   entry, or a subject-answer pair in its key (p 0.4). Voices rotate: never the
   voice of the previous entry; the first middle entry in an outer voice p 0.75.
   Inversion of the first middle entry p 0.2. A stretto group (two entries
   overlapping at an interval and delay that pass the rule checker) at
   0.5-0.75 when the subject admits one, p 0.6.
3. **Episodes** between groups: 2-6 bars; the voice that enters next rests
   (p 0.7); a sequence (p 0.6): descending fifths (0.5), rising 5-6 (0.25),
   falling 6-3 steps (0.25), restated by the top and bottom active voices;
   modulating to the next group's key with a cadence (PAC 0.65, IAC 0.35)
   that the next entry overlaps.
4. **Final section** at ~0.75-0.85: dominant pedal before the last entry (p 0.3);
   the final entry in the tonic, in the bass (0.45) or soprano (0.45) or an inner
   voice, after that voice rests a bar; then a coda of 2-3 bars over a tonic
   pedal (p 0.55) ending on a perfect cadence, with a Picardy third in minor
   (p 0.85).

The output is a piece dict for `sample.generate` (entries written in, key,
chord, bass, texture, cadence, pedal and sequence plans), plus the plan itself
for inspection (`p["form"]`).
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import harmony
from .encode import (CAD_KEYS, STEPS_PER_Q, _beat_q, _bucket, encode_piece, key_lookahead,
                     tonic_pc)
from .labels import QUAL_NAMES, cad_key_name, harmonic_unit
from .plan import MAJOR, MINOR, _from_degree, _to_degree, realise

ROOT = Path(__file__).resolve().parents[3]
CENTRES = {2: [70, 52], 3: [71, 62, 51], 4: [72, 65, 58, 50], 5: [74, 67, 61, 55, 48]}


# --------------------------------------------------------------------------- #
# Subject transformations
# --------------------------------------------------------------------------- #
def _scale(mode):
    return MAJOR if mode == "major" else MINOR


def tonal_answer(subject, home, mode, near):
    """Answer at the fifth, with degree 5 in the head answered by degree 1."""
    dom_mode = "major" if mode == "major" else "minor"
    real = realise(subject, home, mode, 7, dom_mode, near)
    sc = _scale(mode)
    out = list(real)
    for k, (_, _, m) in enumerate(subject[:4]):
        d, alt = _to_degree(m, home, sc)
        if d % 7 == 4 and alt == 0:
            out[k] = real[k] - 2                 # 5 -> 1 instead of 5 -> 2
        elif d % 7 not in (0, 4):
            break                                # the head ends at the first other degree
    return out


def tonal_head(subject, home, mode) -> int:
    """How many leading notes the tonal answer changes (0: a real answer)."""
    sc = _scale(mode)
    k_last = 0
    for k, (_, _, m) in enumerate(subject[:4]):
        d, alt = _to_degree(m, home, sc)
        if d % 7 == 4 and alt == 0:
            k_last = k + 1
        elif d % 7 not in (0, 4):
            break
    return k_last


def inverted(subject, home, mode):
    sc = _scale(mode)
    degs = [_to_degree(m, home, sc) for _, _, m in subject]
    D0 = degs[0][0]
    return [_from_degree(2 * D0 - D, 0, home, sc) for D, _ in degs]


_DIA_STEPS = {12: 7, -12: -7, 7: 4, -5: -3, 5: 3, -7: -4, 0: 0}


def diatonic_shift(pitches, key_pc, minor, iv):
    """Move a line by scale steps inside one key (a stretto at the fifth stays
    in the leader's key, as Bach's do, instead of sounding a second key against
    it). Alterations are dropped except the leading tone into the tonic."""
    sc = MINOR if minor else MAJOR
    st = _DIA_STEPS[iv]
    degs = [_to_degree(m, key_pc, sc) for m in pitches]
    out = []
    for i, (D, a) in enumerate(degs):
        T = D + st
        alt = a if st % 7 == 0 else 0
        if minor and T % 7 == 6 and i + 1 < len(degs) and (degs[i + 1][0] + st) % 7 == 0:
            alt = 1
        out.append(_from_degree(T, alt, key_pc, sc))
    return out


def _place(pitches, centre):
    """Octave-shift so the line's mean sits nearest the voice's centre."""
    mean = sum(pitches) / len(pitches)
    k = round((centre - mean) / 12)
    return [m + 12 * k for m in pitches]


# --------------------------------------------------------------------------- #
# Stretto admissibility
# --------------------------------------------------------------------------- #
def stretto_options(subject, meter, home, mode):
    """[(delay_steps, interval)] for which the subject against itself breaks no
    forbidden rule and has at most one unresolved strong-beat dissonance."""
    from .bach_rules import FORBIDDEN, check
    from .encode import MIDI_LO, NOTE0, STOI
    s_on = subject[0][0]
    rel = [(int((o - s_on) * STEPS_PER_Q), int(d * STEPS_PER_Q), m) for o, d, m in subject]
    shifted = {iv: diatonic_shift([m for _, _, m in subject], home, mode == "minor", iv)
               for iv in (12, -12, 7, -5, 5, -7)}
    L = rel[-1][0] + rel[-1][1]
    beat = int(_beat_q(meter) * STEPS_PER_Q)
    bar = int(Fraction(4 * meter[0], meter[1]) * STEPS_PER_Q)
    out = []
    for delay in range(beat, min(2 * bar, L - beat) + 1, beat):
        for iv in (12, -12, 7, -5, 5, -7):
            n = L + delay
            g = np.full((n, 2), STOI["REST"], dtype=np.int16)
            lead_hi = iv < 0                     # the leader is the upper voice
            for j, (s, d, m) in enumerate(rel):
                for (vv, off, tr) in ((0 if lead_hi else 1, 0, 0), (1 if lead_hi else 0, delay, iv)):
                    mm = shifted[iv][j] if tr else m
                    g[s + off, vv] = NOTE0 + mm - MIDI_LO
                    g[s + off + 1:s + off + d, vv] = STOI["HOLD"]
            hits = check(g, meter=meter, tonic=home, mode=mode, start=delay)
            bad = [h for h in hits if h[0] in FORBIDDEN and h[0] not in ("final_cadence", "range")]
            diss = [h for h in hits if h[0] == "strong_diss"]
            cross = any(g[s, 0] < g[s, 1] for s in range(delay, L) if g[s, 0] >= NOTE0 and g[s, 1] >= NOTE0)
            if not bad and len(diss) <= 1 and not cross:
                out.append((delay, iv))
    return out


# --------------------------------------------------------------------------- #
# The plan
# --------------------------------------------------------------------------- #
def _choose(rng, opts):
    keys, ps = zip(*opts)
    ps = np.array(ps, dtype=float)
    return keys[int(rng.choice(len(keys), p=ps / ps.sum()))]


def plan_form(subject, meter, mode, tonic, nv, rng, groups=None, paced=False,
              varied_motives=False) -> dict:
    """paced: Bach's pacing (tools/metrics/pace.py on the WTC): a codetta of
    1-3 bars before the third entry in about 60% of expositions (the answer
    itself follows the subject at once), fewer key areas with longer episodes
    (Bach: a key change every ~14 bars, v7 every ~9), and a sequence in most
    episodes of 3+ bars."""
    bar = int(Fraction(4 * meter[0], meter[1]) * STEPS_PER_Q)
    beat = int(_beat_q(meter) * STEPS_PER_Q)
    s_on = subject[0][0]
    s0 = int(s_on * STEPS_PER_Q)
    off = s0 % bar
    S = int((subject[-1][0] + subject[-1][1] - s_on) * STEPS_PER_Q)
    centres = CENTRES[nv]

    def next_slot(t, extra_bars=0):
        """First step >= t at the subject's metric position, plus whole bars."""
        k = math.ceil((t - off) / bar)
        return k * bar + off + extra_bars * bar

    entries, sections, cadences, pedals, sequences, rests = [], [], [], [], [], []
    # ---- 1. exposition --------------------------------------------------- #
    orders = {2: [(0, 1), (1, 0)], 3: [(1, 0, 2), (0, 1, 2), (2, 1, 0), (1, 2, 0)],
              4: [(1, 0, 2, 3), (1, 0, 3, 2), (2, 1, 0, 3), (0, 1, 2, 3), (3, 2, 1, 0), (2, 3, 1, 0)],
              5: [(1, 0, 2, 3, 4), (2, 1, 0, 3, 4), (0, 1, 2, 3, 4)]}[nv]
    order = orders[int(rng.integers(len(orders)))]
    if order[-1] not in (0, nv - 1) and rng.random() < 0.88:     # last entry in an outer voice
        order = next((o for o in orders if o[-1] in (0, nv - 1)), order)
    t = s0
    s_bars_exp = max(2, int(math.ceil(S / bar)))
    for k, v in enumerate(order):
        if varied_motives:
            cod = 0
            if k == 2:
                # Always give 2-3 bars of Bach exposition codetta/development between Answer #2
                # and Subject #3 (like WTC I #2 bars 5-6) modulating cleanly from V back to I!
                cod = int(rng.choice([2, 3, 3] if s_bars_exp >= 4 else [2, 2, 3]))
            elif k == 3 and rng.random() < 0.65:
                cod = int(rng.choice([2, 2, 3] if s_bars_exp >= 4 else [1, 2]))
            if cod:
                t2 = next_slot(t, cod)
                sections.append({"type": "episode", "start": t, "end": t2, "to_key": (0, mode == "minor"),
                                 "rest_voice": None, "codetta": True})
                t = t2
        elif paced:
            cod = 0
            if k == 2 and rng.random() < 0.65:
                cod = int(rng.choice([1, 2, 2, 3]))
            elif k == 3 and rng.random() < 0.3:
                cod = int(rng.choice([1, 2]))
            if cod:
                # the voices in so far develop the material before the next one enters
                t2 = next_slot(t, cod)
                sections.append({"type": "episode", "start": t, "end": t2, "to_key": (0, mode == "minor"),
                                 "rest_voice": None, "codetta": True})
                t = t2
        elif k == 2 and rng.random() < 0.25:
            t = next_slot(t, 1)                  # codetta before the third entry
        kind = "subject" if k % 2 == 0 else "answer"
        entries.append({"voice": v, "start": t, "kind": kind, "key": (0, mode == "minor"),
                        "section": "exposition"})
        t = t + S
    expo_end = t
    sections.append({"type": "exposition", "start": 0, "end": expo_end})

    # ---- 2. middle-section keys and groups ------------------------------- #
    if groups is None:
        if varied_motives:
            groups = int(rng.choice([3, 3, 4]))
        else:
            groups = int(rng.choice([2, 2, 3] if paced else [2, 3, 3, 4]))
    if mode == "minor":
        first = _choose(rng, [((3, False), 0.6), ((7, True), 0.2), ((5, True), 0.1), ((8, False), 0.1)])
        pool = [(3, False), (7, True), (5, True), (8, False), (10, False)]
        sub = (5, True)
    else:
        first = _choose(rng, [((9, True), 0.45), ((7, False), 0.35), ((4, True), 0.1), ((2, True), 0.1)])
        pool = [(9, True), (7, False), (4, True), (2, True), (5, False)]
        sub = (5, False)
    # a counter-exposition (I / V, answer first): Prout counts 13/48; here in
    # long fugues (5+ groups) only, decided without a random draw so default
    # plans are unchanged for a given seed
    counter = groups >= 5
    keys = [first]
    for g in range(1, groups):
        if g == groups - 1 and sub not in keys and rng.random() < 0.45:
            keys.append(sub)
            continue
        cands = [k for k in pool if k not in keys and k != sub]
        if not cands:                     # long fugues revisit keys, never twice running
            cands = [k for k in pool if k != keys[-1]]
        keys.append(cands[int(rng.integers(len(cands)))])
    if counter:
        keys = [(0, mode == "minor")] + keys
    st_opts = stretto_options(subject, meter, tonic, mode)
    st_head_len = None
    if not st_opts and varied_motives and len(subject) >= 6:
        # Fallback to Bach-style 60%-head stretto when the full subject admits no stretto (e.g. BWV 543)
        n_hd = max(4, int(len(subject) * 0.6))
        st_opts = stretto_options(subject[:n_hd], meter, tonic, mode)
        if st_opts:
            st_head_len = n_hd
    stretto_groups = set()
    p_stretto = 0.95 if varied_motives else 0.6
    if st_opts and len(keys) >= 2 and rng.random() < p_stretto:
        G = len(keys)
        stretto_groups.add(G - 1 if G >= 3 else 1)
        if G >= 5:                        # long fugues: a first stretto near 0.4-0.6 too
            stretto_groups.add(max(1 + int(counter), G // 2))
    invert_first = rng.random() < 0.2

    last_voice = order[-1]
    s_bars = max(2, int(math.ceil(S / bar)))
    # Scale episode development length to subject length so every entry gets real breathing room!
    # (e.g. 2-bar subject -> 4-6 bar episodes; 4-bar -> 5-7 bars; 5-bar BWV 543 -> 6-8 bars)
    ep_min = max(4, int(math.ceil(1.25 * s_bars))) if varied_motives else 3
    for g, key in enumerate(keys):
        # episode before the group
        if varied_motives:
            ep_bars = int(rng.choice([ep_min, ep_min, ep_min + 1, ep_min + 1, ep_min + 2]))
        elif paced:
            ep_bars = int(rng.choice([3, 4, 4, 5, 5, 6])) if (g > 0 or rng.random() < 0.85) else 0
        else:
            ep_bars = int(rng.choice([2, 3, 3, 4, 4, 5, 6])) if (g > 0 or rng.random() < 0.6) else 0
        start = next_slot(t, ep_bars)
        # the group's voices
        cand = [v for v in range(nv) if v != last_voice]
        if g == int(counter) and rng.random() < 0.75:
            outer = [v for v in cand if v in (0, nv - 1)]
            cand = outer or cand
        v1 = cand[int(rng.integers(len(cand)))]
        if ep_bars:
            # the next entry's voice rests before it (Bach: half his rests of a bar
            # or more end at that voice's entry; v7h had 40% more of them)
            sections.append({"type": "episode", "start": t, "end": start, "to_key": key,
                             "rest_voice": v1 if rng.random() < (0.45 if paced else 0.7) else None})
        grp = []
        if counter and g == 0:
            # counter-exposition: answer first, then the subject, in two voices
            grp.append({"voice": v1, "start": start, "kind": "answer", "key": key, "section": "counter"})
            v2c = [v for v in range(nv) if v != v1]
            v2 = v2c[int(rng.integers(len(v2c)))]
            s2 = next_slot(start + S)
            grp.append({"voice": v2, "start": s2, "kind": "subject", "key": key, "section": "counter"})
            entries += grp
            end = s2 + S
            sections.append({"type": "entries", "start": start, "end": end, "key": key, "counter": True})
            last_voice = v2
            t = end
            continue
        kind = "inverted" if (g == int(counter) and invert_first) else "subject"
        grp.append({"voice": v1, "start": start, "kind": kind, "key": key, "section": f"group{g}"})
        if g in stretto_groups:
            delay, iv = st_opts[int(rng.integers(len(st_opts)))]
            v2c = [v for v in range(nv) if v != v1]
            # the follower above the leader when the interval rises
            v2c = [v for v in v2c if (v < v1) == (iv > 0)] or v2c
            v2 = v2c[int(rng.integers(len(v2c)))]
            st_entry = {"voice": v2, "start": start + delay, "kind": "stretto", "key": key,
                        "interval": iv, "section": f"group{g}", "leader": len(entries)}
            if st_head_len is not None:
                st_entry["head_len"] = st_head_len
            grp.append(st_entry)
            end = start + delay + S
        elif rng.random() < (0.30 if varied_motives else (0.7 if paced else 0.4)):
            v2c = [v for v in range(nv) if v != v1]
            v2 = v2c[int(rng.integers(len(v2c)))]
            if varied_motives:
                # Always give at least 3+ bars of in-key development between paired middle entries
                br_bars = max(3, int(math.ceil(0.8 * s_bars)))
                s2 = next_slot(start + S, int(rng.choice([br_bars, br_bars + 1])))
                sections.append({"type": "episode", "start": start + S, "end": s2, "to_key": key,
                                 "rest_voice": v2 if rng.random() < 0.7 else None, "in_key": True})
            else:
                s2 = next_slot(start + S)
                if paced and rng.random() < 0.5:
                    # stay in the key: a short episode between the two entries
                    s2 = next_slot(start + S, int(rng.choice([2, 3])))
                    sections.append({"type": "episode", "start": start + S, "end": s2, "to_key": key,
                                     "rest_voice": v2 if rng.random() < 0.7 else None, "in_key": True})
            grp.append({"voice": v2, "start": s2, "kind": "answer", "key": key, "section": f"group{g}"})
            end = s2 + S
        else:
            end = start + S
        entries += grp
        sections.append({"type": "entries", "start": start, "end": end, "key": key})
        cadences.append({"step": start, "type": "PAC" if rng.random() < 0.65 else "IAC", "key": key})
        last_voice = grp[-1]["voice"]
        t = end

    # ---- 3. final section ------------------------------------------------ #
    fin_voice = _choose(rng, [(nv - 1, 0.45), (0, 0.45)] + [(v, 0.1 / max(1, nv - 2)) for v in range(1, nv - 1)])
    if fin_voice == last_voice:
        fin_voice = 0 if last_voice == nv - 1 else nv - 1
    ep_bars = int(rng.choice([max(4, ep_min - 1), ep_min, ep_min + 1] if varied_motives
                             else ([3, 4, 4, 5] if paced else [2, 3, 4])))
    dom_pedal = rng.random() < (0.75 if varied_motives else 0.3) and fin_voice != nv - 1
    start = next_slot(t, ep_bars)
    sections.append({"type": "episode", "start": t, "end": start, "to_key": (0, mode == "minor"),
                     "rest_voice": fin_voice, "final": True})
    if dom_pedal:
        pedals.append({"start": max(t, start - 2 * bar), "end": start, "degree": 7})
        cadences.append({"step": start, "type": "HC_before", "key": (0, mode == "minor")})
    else:
        cadences.append({"step": start, "type": "PAC", "key": (0, mode == "minor")})
    entries.append({"voice": fin_voice, "start": start, "kind": "subject", "key": (0, mode == "minor"),
                    "section": "final"})
    end = start + S
    sections.append({"type": "entries", "start": start, "end": end, "key": (0, mode == "minor"),
                     "final": True})
    # intensification before the end (techniques report §3 E22, F25)
    if rng.random() < 0.35:
        cadences.append({"step": end, "type": "DC", "key": (0, mode == "minor")})
    dim7_into_final = rng.random() < 0.6
    neapolitan = mode == "minor" and rng.random() < 0.3
    coda_bars = int(rng.choice([2, 2, 3]))
    n = math.ceil((end + coda_bars * bar) / bar) * bar
    tonic_pedal = (rng.random() < (0.85 if varied_motives else 0.55)) or (varied_motives and not dom_pedal)
    if tonic_pedal:
        pedals.append({"start": max(end, n - coda_bars * bar), "end": n, "degree": 0})
    sections.append({"type": "coda", "start": end, "end": n})
    picardy = mode == "minor" and rng.random() < 0.85
    countersubject = rng.random() < (0.90 if varied_motives else 0.65)  # 31/48 WTC fugues have one (Prout)
    cadences.append({"step": n - beat, "type": "final", "key": (0, mode == "minor"), "picardy": picardy})

    # sequences in episodes (mark alternating 4+ bar non-final episodes as `locked_sequence`
    # using clean 1-bar schemas — `fifths` (-1 deg/bar) or `rising56` (+1 deg/bar) — so
    # --free-episode-harmony gets BOTH audible 3-bar Baroque sequences AND free neural episodes!)
    seq_ep_cnt = 0
    for sec in sections:
        if varied_motives:
            nb = (sec["end"] - sec["start"]) // bar
            if sec["type"] != "episode" or nb < 2:
                continue
            p_seq = 0.90 if nb >= 3 else 0.55
            if rng.random() >= p_seq:
                continue
            if nb >= 4 and not sec.get("final") and not sec.get("codetta") and (seq_ep_cnt % 2 == 0):
                sec["sequence"] = _choose(rng, [("fifths", 0.55), ("rising56", 0.45)])
                sec["locked_sequence"] = True
                seq_ep_cnt += 1
            elif nb >= 3:
                sec["sequence"] = _choose(rng, [
                    ("fifths", 0.40), ("rising56", 0.35),
                    ("falling63", 0.15), ("rising_steps", 0.10),
                ])
                if not sec.get("final") and not sec.get("codetta"):
                    seq_ep_cnt += 1
            else:
                sec["sequence"] = _choose(rng, [
                    ("falling63", 0.45), ("rising_steps", 0.35), ("fifths", 0.20),
                ])
            continue
        if paced:
            # Bach: melodic sequences in ~14% of the bars after the exposition
            # (vs 4% in v7); units of 1-2 beats or a bar, three statements
            nb = (sec["end"] - sec["start"]) // bar
            if sec["type"] != "episode" or nb < 3 or rng.random() >= 0.85:
                continue
            if nb - 1 >= 3:
                sec["sequence"] = _choose(rng, [("fifths", 0.45), ("rising56", 0.25), ("falling63", 0.3)])
            else:
                sec["sequence"] = _choose(rng, [("falling63", 0.6), ("fifths", 0.4)])
            continue
        if sec["type"] != "episode" or sec["end"] - sec["start"] < 2 * bar or rng.random() >= 0.6:
            continue
        kind = _choose(rng, [("fifths", 0.5), ("rising56", 0.25), ("falling63", 0.25)])
        sec["sequence"] = kind
    return {"meter": list(meter), "mode": mode, "tonic": tonic, "nv": nv, "n_steps": n,
            "bar": bar, "beat": beat, "subject_steps": S, "order": list(order), "entries": entries,
            "sections": sections, "cadences": cadences, "pedals": pedals, "keys": keys,
            "stretto_options": st_opts[:8], "picardy": picardy, "neapolitan": neapolitan,
            "counter_exposition": counter, "paced": paced,
            "countersubject": countersubject,
            "dim7_into_final": dim7_into_final}



# --------------------------------------------------------------------------- #
# Episodes worked from the subject (research/bach_fugue_techniques.md 2.5, C9)
# --------------------------------------------------------------------------- #
def subject_fragments(subject, home, mode, beat_steps):
    """Head, tail and inverted head of the subject: [(name, [(onset_steps, dur_steps, midi)])],
    each 1-2 beats long (Bach's episodes work the head or tail in imitation)."""
    q = lambda x: int(Fraction(x) * STEPS_PER_Q)
    o0 = subject[0][0]
    notes = [(q(o - o0), q(d), m) for o, d, m in subject]

    def take(seq):
        out = []
        for n_ in seq:
            out.append(n_)
            span = out[-1][0] + out[-1][1] - out[0][0]
            if (span >= beat_steps and len(out) >= 3) or span >= 2 * beat_steps:
                break
        return out

    head = take(notes)
    tail = take(notes[::-1])[::-1]
    t0 = tail[0][0]
    tail = [(o - t0, d, m) for o, d, m in tail]
    sc = _scale(mode)
    degs = [_to_degree(m, home, sc) for _, _, m in head]
    inv = [(o, d, _from_degree(2 * degs[0][0] - D, 0, home, sc)) for (o, d, _), (D, _a) in zip(head, degs)]
    frags = [("head", head), ("tail", tail), ("head inverted", inv)]
    # a fragment longer than 2 beats or of one note is no motive
    return [(nm, fr) for nm, fr in frags if len(fr) >= 2 and fr[-1][0] + fr[-1][1] <= 2 * beat_steps + 2]


def _shift_degrees(pitches, from_key, to_key, minor_from, minor_to, st):
    """Move a line degree-for-degree from one key to another, plus st scale steps."""
    sf, stt = (MINOR if minor_from else MAJOR), (MINOR if minor_to else MAJOR)
    out = []
    for m in pitches:
        D, a = _to_degree(m, from_key, sf)
        out.append(_from_degree(D + st, a if st % 7 == 0 else 0, to_key, stt))
    return out


def episode_motives(p, form, subject, key_rel, seq_list, rng):
    """Work the episodes from the subject (research/bach_fugue_techniques.md
    2.5-2.7, C9-C12). Per episode the planner picks:
      - a fragment: the subject's head, tail or inverted head (written in), or
        the countersubject's head (restated from what the model wrote against
        the exposition's answer, as a soft copy);
      - a voice pair: a leader states it in every bar but the last, over the
        planned chord (so it rides the episode's sequence), and a second voice
        imitates it half a bar later;
    successive episodes cycle through the fragments; sometimes an episode
    repeats the previous one's fragment with the voices swapped (invertible
    counterpoint); before an entry, a head-only false entry may come in a
    voice other than the entering one, late in the last bar.
    Returns the countersubject copies to add (the copies list is built later)."""
    from .encode import MIDI_LO, NOTE0, STOI
    mode, tonic, nv, n = form["mode"], form["tonic"], form["nv"], form["n_steps"]
    bar, beat = form["bar"], form["beat"]
    centres = CENTRES[nv]
    frags = subject_fragments(subject, tonic, mode, beat)
    ents = form["entries"]
    cs_ok = bool(form.get("countersubject")) and len(ents) >= 2 and ents[1]["kind"] == "answer"
    if cs_ok:
        frags = frags + [("countersubject head", None)]
    if not frags or nv < 2:
        return []
    head = next((fr for nm, fr in frags if nm == "head"), None)
    cs_copies = []
    prev = None
    k_frag = int(rng.integers(len(frags)))

    def fits(v, t, dur):
        return (t + dur <= n and not (p["pnote"][t:t + dur, v] > 0).any()
                and (p["active"][t:t + dur, v] == 2).all()
                and not any(c["voice"] == v and c["start"] < t + dur and t < c["start"] + c["length"]
                            for c in cs_copies))

    def write(v, t, frag, st, kpc, kmin, src_mode_minor):
        pitches = _shift_degrees([m for _, _, m in frag], tonic, kpc, src_mode_minor, kmin, st)
        pitches = _place(pitches, centres[v])
        if min(pitches) < MIDI_LO or max(pitches) >= MIDI_LO + 88:
            return False
        for (o, d, _), m in zip(frag, pitches):
            s0 = t + o
            if s0 >= n:
                break
            p["pnote"][s0, v] = 2 + m - MIDI_LO
            p["pnote"][s0 + 1:min(n, s0 + d), v] = 1
            p["grid"][s0, v] = NOTE0 + m - MIDI_LO
            p["grid"][s0 + 1:min(n, s0 + d), v] = STOI["HOLD"]
        return True

    def chord_step(t):
        """(scale step of the chord root in the local key, key pc, minor) or None."""
        code = int(p["chord"][t])
        if code < 2:
            return None
        root = (tonic + (code - 2) % 12) % 12
        kd, kmin = key_rel[t]
        kpc = (tonic + kd) % 12
        sc = MINOR if kmin else MAJOR
        rel = (root - kpc) % 12
        return (sc.index(rel), kpc, kmin, root) if rel in sc else None

    first_in = {}
    for e in ents:
        first_in[e["voice"]] = min(first_in.get(e["voice"], n), e["start"])
    for sec in sorted([x for x in form["sections"] if x["type"] == "episode"], key=lambda x: x["start"]):
        a, b = sec["start"], sec["end"]
        n_units = (b - a) // bar - 1                     # the last bar is the approach
        # only voices that have entered (a codetta inside the exposition)
        act = [v for v in range(nv) if v != sec.get("rest_voice") and first_in.get(v, n) < a]
        kind = sec.get("sequence") if form.get("paced") else None
        if kind:
            # a real sequence: the unit (all active voices; the motive written in
            # for the leader, imitated by a second voice) is restated
            # literally, moved along the scale with the planned chord chain
            U, deg = {"fifths": (bar, -1), "rising56": (bar, 1)}.get(kind, (2 * beat, -2))
            # three statements at most (Bach: 210 of 230 detected sequences);
            # a fourth literal copy in every voice sounds mechanical
            k = min(3, (b - bar - a) // U)
            if k >= 2 and act:
                if prev is not None and rng.random() < 0.3 and all(v in act for v in prev[1]):
                    name, frag = prev[0]
                    lead, foll = prev[1][::-1]
                    swapped = True
                else:
                    name, frag = frags[k_frag % len(frags)]
                    k_frag += 1
                    pairs = [(x, y) for x in act for y in act if x != y] or [(act[0], act[0])]
                    fresh = [pr for pr in pairs if prev is None or set(pr) != set(prev[1])] or pairs
                    lead, foll = fresh[int(rng.integers(len(fresh)))]
                    swapped = False
                dur = (frag[-1][0] + frag[-1][1]) if frag else min(U // 2, 2 * beat)
                imitate = lead != foll and dur <= U // 2
                for v, t in ((lead, a), (foll, a + U // 2)):
                    if (v == foll and not imitate) or not fits(v, t, dur):
                        continue
                    cst = chord_step(t)
                    if cst is None:
                        continue
                    st, kpc, kmin, root = cst
                    if frag is None:
                        src_v, src_t = ents[0]["voice"], ents[1]["start"]
                        shift = (root - (tonic + 7)) % 12
                        shift += 12 * round((centres[v] - (centres[src_v] + shift)) / 12)
                        cs_copies.append({"voice": int(v), "start": int(t), "length": int(dur),
                                          "src_voice": int(src_v), "src_start": int(src_t), "shift": int(shift)})
                    else:
                        write(v, t, frag, st, kpc, kmin, mode == "minor")
                n_seq = 0
                for v in act:
                    L = (k - 1) * U
                    if fits(v, a + U, L):
                        cs_copies.append({"voice": int(v), "start": int(a + U), "length": int(L),
                                          "src_voice": int(v), "src_start": int(a), "shift": 2 * deg,
                                          "hard": True, "deg": deg})
                        n_seq += 1
                sec["motive"] = name + (" (voices swapped)" if swapped else "")
                sec["motive_voices"] = [lead, foll] if imitate else [lead]
                sec["statements"] = int(k)
                sec["unit_beats"] = U / beat
                sec["sequenced_voices"] = n_seq
                seq_list[:] = [q for q in seq_list if not (a <= q["start"] < b)]
                prev = ((name, frag), (lead, foll))
        elif n_units >= 1 and len(act) >= 2:
            if prev is not None and rng.random() < 0.3 and all(v in act for v in prev[1]):
                name, frag = prev[0]                         # the same material, voices swapped
                lead, foll = prev[1][::-1]
                swapped = True
            else:
                name, frag = frags[k_frag % len(frags)]
                k_frag += 1
                pairs = [(x, y) for x in act for y in act if x != y]
                fresh = [pr for pr in pairs if prev is None or set(pr) != set(prev[1])] or pairs
                lead, foll = fresh[int(rng.integers(len(fresh)))]
                swapped = False
            dur = (frag[-1][0] + frag[-1][1]) if frag else min(bar // 2, 2 * beat)
            imitate = dur <= bar // 2
            wrote = 0
            for j in range(min(4, n_units)):
                for v, t in ((lead, a + j * bar), (foll, a + j * bar + bar // 2)):
                    if (v == foll and not imitate) or t + dur > b - bar // 2 or not fits(v, t, dur):
                        continue
                    cst = chord_step(t)
                    if cst is None:
                        continue
                    st, kpc, kmin, root = cst
                    if frag is None:
                        # the countersubject's head: sounded against the answer (in the
                        # dominant), restated over this chord as a soft copy
                        src_v, src_t = ents[0]["voice"], ents[1]["start"]
                        shift = (root - (tonic + 7)) % 12
                        shift += 12 * round((centres[v] - (centres[src_v] + shift)) / 12)
                        cs_copies.append({"voice": int(v), "start": int(t), "length": int(dur),
                                          "src_voice": int(src_v), "src_start": int(src_t), "shift": int(shift)})
                        wrote += 1
                    elif write(v, t, frag, st, kpc, kmin, mode == "minor"):
                        wrote += 1
            if wrote:
                sec["motive"] = name + (" (voices swapped)" if swapped else "")
                sec["motive_voices"] = [lead, foll] if imitate else [lead]
                seq_list[:] = [q for q in seq_list if not (a <= q["start"] < b)]
                prev = ((name, frag), (lead, foll))
        # a false entry: the head alone, late in the last bar, in another voice
        nxt = next((e for e in ents if e["start"] >= b and e["start"] - b < bar), None)
        if head and nxt is not None and b - a >= 2 * bar and rng.random() < 0.5:
            hd = head[-1][0] + head[-1][1]
            t = b - bar // 2 - hd
            t -= t % beat
            cands = [v for v in range(nv) if v != nxt["voice"] and fits(v, t, hd)]
            if t >= a + bar and cands:
                v = cands[int(rng.integers(len(cands)))]
                kd, kmin = nxt["key"]
                if write(v, t, head, 0, (tonic + kd) % 12, kmin, mode == "minor"):
                    sec["false_entry"] = v
    return cs_copies

# --------------------------------------------------------------------------- #
# Realisation into a piece dict
# --------------------------------------------------------------------------- #
def entry_pitches(form: dict, subject) -> list[list[int]]:
    """The written-in pitches of every entry (realise_plan's entry lines)."""
    mode, tonic, nv = form["mode"], form["tonic"], form["nv"]
    centres = CENTRES[nv]
    voices_pitch_cache = {}
    out = []
    for k, e in enumerate(form["entries"]):
        kd, kmin = e["key"]
        kmode = "minor" if kmin else "major"
        if k == 0:
            pitches = _place([m for _, _, m in subject], centres[e["voice"]])
            pitches = [m for _, _, m in subject] if abs(np.mean(pitches) - np.mean([m for _, _, m in subject])) < 1 \
                else pitches
        elif e["kind"] == "answer" and e["section"] in ("exposition", "counter"):
            pitches = _place(tonal_answer(subject, tonic, mode, centres[e["voice"]]), centres[e["voice"]])
        elif e["kind"] == "answer":
            # local answer: the subject at the fifth of the group's key
            pitches = _place(realise(subject, tonic, mode, (kd + 7) % 12,
                                     "major" if not kmin or kd == 7 else kmode, centres[e["voice"]]),
                             centres[e["voice"]])
        elif e["kind"] == "inverted":
            inv = inverted(subject, tonic, mode)
            pitches = _place(realise([(o, d, m) for (o, d, _), m in zip(subject, inv)], tonic, mode,
                                     kd, kmode, centres[e["voice"]]), centres[e["voice"]])
        elif e["kind"] == "stretto":
            lead = form["entries"][e["leader"]]
            lp = voices_pitch_cache[e["leader"]]
            if e.get("real"):
                # an exact copy of the leader (the subject's own intervals)
                pitches = [m + e["interval"] for m in lp]
            else:
                pitches = diatonic_shift(lp, (tonic + kd) % 12, kmin, e["interval"])
            if form.get("areas"):
                # decision plans may follow any voice: keep the line in its own register
                pitches = _place(pitches, centres[e["voice"]])
        else:
            pitches = _place(realise(subject, tonic, mode, kd, kmode, centres[e["voice"]]),
                             centres[e["voice"]])
        pitches = [m + 12 * e.get("octave", 0) for m in pitches]
        voices_pitch_cache[k] = pitches
        out.append(pitches)
    return out


def vet_strettos(form: dict, subject, max_harsh: float = 0.10) -> dict:
    """Rule planner (paced plans): each stretto's follower is tried as an exact
    copy of the leader and as the in-key (diatonic) copy, at three octaves;
    the one with the fewest harsh clashes (minor 2nd / major 7th) over the
    overlap is kept if it breaks no forbidden rule and clashes at most
    max_harsh of the time (Bach's whole-texture rate ~9%). If the initial
    (delay, interval, voice) fails, other admissible stretto options and
    follower voices that fit inside the group window are tried before dropping."""
    from .bach_rules import FORBIDDEN, check
    from .encode import MIDI_LO, NOTE0, STOI
    S = form["subject_steps"]
    s_on = subject[0][0]
    rel = [(int((o - s_on) * STEPS_PER_Q), int(d * STEPS_PER_Q)) for o, d, _ in subject]
    meter, tonic, mode = tuple(form["meter"]), form["tonic"], form["mode"]
    nv = form["nv"]
    ents = form["entries"]
    drop = []

    def _eval_stretto(k_idx: int, e_obj: dict, L_obj: dict):
        best_loc = None
        n_L = int(L_obj["head_len"]) if L_obj.get("head_len") else len(rel)
        n_e = int(e_obj["head_len"]) if e_obj.get("head_len") else len(rel)
        S_e = (rel[n_e - 1][0] + rel[n_e - 1][1]) if n_e < len(rel) else S
        for real in (True, False):
            for octv in (0, -1, 1):
                e_obj["real"], e_obj["octave"] = real, octv
                P = entry_pitches(form, subject)
                if abs(np.mean(P[k_idx][:n_e]) - CENTRES[nv][e_obj["voice"]]) > 10:
                    continue
                lo, hi = L_obj["start"], max(L_obj["start"] + S, e_obj["start"] + S_e)
                g = np.full((hi - lo, 2), STOI["REST"], dtype=np.int16)
                if L_obj["voice"] < e_obj["voice"]:
                    pair = ((L_obj, P[e_obj["leader"]], n_L), (e_obj, P[k_idx], n_e))
                else:
                    pair = ((e_obj, P[k_idx], n_e), (L_obj, P[e_obj["leader"]], n_L))
                for col, (x, pp, nx) in enumerate(pair):
                    for (s_, d_), m in zip(rel[:nx], pp[:nx]):
                        t = x["start"] - lo + s_
                        if 0 <= t < len(g):
                            g[t, col] = NOTE0 + m - MIDI_LO
                            g[t + 1:min(len(g), t + d_), col] = STOI["HOLD"]
                st = e_obj["start"] - lo
                hits = check(g, meter=meter, tonic=tonic, mode=mode, start=st)
                if any(h[0] in FORBIDDEN and h[0] not in ("final_cadence", "range") for h in hits):
                    continue
                harsh = 0
                cur = [None, None]
                tot = 0
                ov_end = min(len(g), L_obj["start"] - lo + (rel[n_L - 1][0] + rel[n_L - 1][1]), e_obj["start"] - lo + S_e)
                for t in range(ov_end):
                    for c_ in (0, 1):
                        x = int(g[t, c_])
                        if NOTE0 <= x < NOTE0 + 88:
                            cur[c_] = x
                        elif x != STOI["HOLD"]:
                            cur[c_] = None
                    if t >= st and None not in cur:
                        tot += 1
                        harsh += abs(cur[0] - cur[1]) % 12 in (1, 11)
                        if cur[0] < cur[1]:
                            harsh += 100                     # crossing: reject
                if tot == 0:
                    continue
                share = harsh / max(1, tot)
                if best_loc is None or share < best_loc[0]:
                    best_loc = (share, real, octv)
        return best_loc

    # Pre-compute fallback options (full subject first, then 60%-head)
    all_full_opts = list(form.get("stretto_options") or [])
    n_hd_fb = max(4, int(len(subject) * 0.6)) if len(subject) >= 6 else None
    all_head_opts = None  # lazily computed only if full options fail

    for k, e in enumerate(ents):
        if e["kind"] != "stretto":
            continue
        L = ents[e["leader"]]
        # Find the maximum end step allowed before the next section starts
        next_starts = [s["start"] for s in form["sections"] if s["start"] > L["start"] + 1]
        max_end = min(next_starts) if next_starts else form["n_steps"]
        orig = dict(e)
        best = _eval_stretto(k, e, L)
        if best is None or best[0] > max_harsh:
            # Try all other admissible (delay, iv, follower_voice) options!
            best_cand = None  # (share, delay, iv, v2, real, octv, head_len)
            cand_sets = [(all_full_opts, None)]
            if form.get("varied_motives") and n_hd_fb is not None:
                if all_head_opts is None:
                    all_head_opts = stretto_options(subject[:n_hd_fb], meter, tonic, mode)
                cand_sets.append((all_head_opts, n_hd_fb))
            for opts_list, hlen in cand_sets:
                S_eff = (rel[hlen - 1][0] + rel[hlen - 1][1]) if hlen else S
                for delay, iv in opts_list:
                    if L["start"] + delay + S_eff > max_end:
                        continue
                    v2_list = [v for v in range(nv) if v != L["voice"]]
                    v2_pref = [v for v in v2_list if (v < L["voice"]) == (iv > 0)]
                    for v2 in (v2_pref + [v for v in v2_list if v not in v2_pref]):
                        e["voice"] = v2
                        e["start"] = L["start"] + delay
                        e["interval"] = iv
                        if hlen:
                            e["head_len"] = hlen
                        else:
                            e.pop("head_len", None)
                        res = _eval_stretto(k, e, L)
                        if res is not None and res[0] <= max_harsh:
                            if best_cand is None or res[0] < best_cand[0]:
                                best_cand = (res[0], delay, iv, v2, res[1], res[2], hlen)
                if best_cand is not None:
                    break
            if best_cand is not None:
                share, delay, iv, v2, real, octv, hlen = best_cand
                e["voice"], e["start"], e["interval"] = v2, L["start"] + delay, iv
                e["real"], e["octave"] = real, octv
                e["harsh_overlap"] = round(share, 3)
                if hlen:
                    e["head_len"] = hlen
                else:
                    e.pop("head_len", None)
                # Keep enclosing entries section end in sync
                S_eff = (rel[hlen - 1][0] + rel[hlen - 1][1]) if hlen else S
                for sec in form["sections"]:
                    if sec["type"] == "entries" and sec["start"] == L["start"]:
                        sec["end"] = max(sec["end"], L["start"] + delay + S_eff)
                best = (share, real, octv)
            else:
                # Restore original before dropping
                e.clear()
                e.update(orig)
        if best is None or best[0] > max_harsh:
            drop.append(k)
            e.pop("real", None)
            e["octave"] = 0
        else:
            e["real"], e["octave"] = best[1], best[2]
            e["harsh_overlap"] = round(best[0], 3)
    if drop:
        keep = [j for j in range(len(ents)) if j not in drop]
        new_index = {j: i for i, j in enumerate(keep)}
        out = []
        for j in keep:
            e = dict(ents[j])
            if e["kind"] == "stretto":
                e["leader"] = new_index[e["leader"]]
            out.append(e)
        form["entries"] = out
        form["dropped_strettos"] = len(drop)
    return form


def prune_strettos(form: dict, subject) -> dict:
    """Decision plans: a stretto is checked against every entry it overlaps
    (stretto_options checks only leader and follower); octave shifts are
    tried; a stretto that still breaks a forbidden rule is dropped."""
    from .bach_rules import FORBIDDEN, check
    from .encode import MIDI_LO, NOTE0, STOI
    S = form["subject_steps"]
    s_on = subject[0][0]
    rel = [(int((o - s_on) * STEPS_PER_Q), int(d * STEPS_PER_Q)) for o, d, _ in subject]
    meter, tonic, mode = tuple(form["meter"]), form["tonic"], form["mode"]

    def bad_pair(a, pa, b, pb):
        lo, hi = min(a["start"], b["start"]), max(a["start"], b["start"]) + S
        upper, lower = ((a, pa), (b, pb)) if a["voice"] < b["voice"] else ((b, pb), (a, pa))
        g = np.full((hi - lo, 2), STOI["REST"], dtype=np.int16)
        for col, (e, pp) in enumerate((upper, lower)):
            for (s_, d_), m in zip(rel, pp):
                t = e["start"] - lo + s_
                g[t, col] = NOTE0 + m - MIDI_LO
                g[t + 1:t + d_, col] = STOI["HOLD"]
        st = max(a["start"], b["start"]) - lo
        hits = check(g, meter=meter, tonic=tonic, mode=mode, start=st)
        if any(h[0] in FORBIDDEN and h[0] not in ("final_cadence", "range") for h in hits):
            return True
        return any(g[t, 0] < g[t, 1] for t in range(st, hi - lo)
                   if g[t, 0] >= NOTE0 and g[t, 1] >= NOTE0)

    ents = form["entries"]
    keep = list(range(len(ents)))
    for k, e in enumerate(ents):
        if e["kind"] != "stretto":
            continue
        ok = False
        for octv in (0, -1, 1):
            e["octave"] = octv
            P = entry_pitches(form, subject)
            if abs(np.mean(P[k]) - CENTRES[form["nv"]][e["voice"]]) > 9:
                continue                       # out of the voice's register
            others = [j for j in keep if j < k and ents[j]["start"] < e["start"] + S and e["start"] < ents[j]["start"] + S]
            if not any(bad_pair(e, P[k], ents[j], P[j]) for j in others):
                ok = True
                break
        if not ok:
            e["octave"] = 0
            keep.remove(k)
    if len(keep) < len(ents):
        new_index = {j: i for i, j in enumerate(keep)}
        out = []
        for j in keep:
            e = dict(ents[j])
            if e["kind"] == "stretto":
                if e["leader"] in new_index:
                    e["leader"] = new_index[e["leader"]]
                else:
                    e["kind"] = "subject"
                    e.pop("leader", None)
            out.append(e)
        form = {**form, "entries": out, "pruned_strettos": len(ents) - len(keep)}
    return form


SEVENTH_BONUS = 1.0


def realise_plan(form: dict, subject, rng, piece_id="planned") -> dict:
    meter = tuple(form["meter"])
    mode, tonic, nv, n = form["mode"], form["tonic"], form["nv"], form["n_steps"]
    bar, beat = form["bar"], form["beat"]
    centres = CENTRES[nv]
    s_on = subject[0][0]
    voices = {v: [] for v in range(nv)}
    ann = []
    entry_notes = []                           # (start_step, midi) for harmony emissions
    all_pitches = entry_pitches(form, subject)
    voices_pitch_cache = {}
    for k, e in enumerate(form["entries"]):
        pitches = all_pitches[k]
        voices_pitch_cache[k] = pitches
        shift = Fraction(e["start"], STEPS_PER_Q) - s_on
        n_lim = int(e["head_len"]) if e.get("head_len") else len(subject)
        for (o, d, _), m in zip(subject[:n_lim], pitches[:n_lim]):
            voices[e["voice"]].append({"onset_q": str(o + shift), "duration_q": str(d), "midi": int(m),
                                       "tie": None, "grace": False})
            entry_notes.append((int((o + shift) * STEPS_PER_Q), int(m)))
        ann.append({"type": "subject", "analytical_status": "accepted",
                    "voice_id": f"voice_{e['voice'] + 1}",
                    "onset_q": str(Fraction(e["start"], STEPS_PER_Q)),
                    "duration_q": str(Fraction(form["subject_steps"], STEPS_PER_Q)),
                    "entry_function": "answer" if e["kind"] == "answer" else "subject",
                    "source_name": "planner"})
    fifths = next(x for x in range(-7, 8) if tonic_pc(x, mode) == tonic)
    score = {"piece_id": piece_id, "movement_type": "fugue",
             "meter_map": [{"numerator": meter[0], "denominator": meter[1]}],
             "key_signature_map": [{"fifths": fifths}],
             "quarter_length_total": str(Fraction(n, STEPS_PER_Q)),
             "voices": [{"voice_id": f"voice_{v + 1}", "mean_midi": 100 - v, "notes": nts}
                        for v, nts in voices.items()]}
    p = encode_piece(score, {"split": "generated", "stratification_fields": {"mode": mode}}, ann)

    # ---- keys per step ---------------------------------------------------- #
    key_rel = [(0, mode == "minor")] * n
    for e in form["entries"]:
        if e["kind"] == "answer" and e["section"] in ("exposition", "counter"):
            # a tonal answer's head stays in the tonic (that is what answering
            # 5 with 1 does): only the notes it changed; the rest, and all of a
            # real answer, is in the dominant
            k = tonal_head(subject, tonic, mode)
            head = 0 if k == 0 or k >= len(subject) else \
                int((subject[k][0] - subject[0][0]) * STEPS_PER_Q)
            for s in range(e["start"] + head, min(n, e["start"] + form["subject_steps"])):
                key_rel[s] = (7, mode == "minor")
    areas = form.get("areas")              # decided key areas (decisions.py): [(start, key)]
    area_rel = None
    if areas:
        area_rel = [(0, mode == "minor")] * n
        for i, (a0, k) in enumerate(areas):
            a1 = areas[i + 1][0] if i + 1 < len(areas) else n
            for s in range(a0, min(a1, n)):
                area_rel[s] = tuple(k)
        # the local key is the area, except where an answer tonicizes its fifth (below)
        for s in range(n):
            if key_rel[s][0] == 0 and key_rel[s][1] == (mode == "minor"):
                key_rel[s] = area_rel[s]
    for sec in ([] if areas else form["sections"]):
        if sec["type"] == "entries":
            for s in range(sec["start"], sec["end"]):
                key_rel[s] = sec["key"]
        elif sec["type"] == "episode":
            prev = key_rel[sec["start"] - 1] if sec["start"] > 0 else (0, mode == "minor")
            # A locked sequential episode pivots cleanly to `to_key` from its start so
            # both its chords and polyphonic sequence transpose together in lockstep;
            # free neural episodes stay in `prev` for the first half and modulate smoothly!
            use_gradual = (not sec.get("sequence")) or (bool(form.get("free_episode_harmony")) and not bool(sec.get("locked_sequence")))
            mid = sec["start"] + (sec["end"] - sec["start"]) // 2 if use_gradual else sec["start"]
            # Snap modulation point cleanly to a barline when possible
            if use_gradual and bar > 0:
                mid = max(sec["start"] + bar, min(sec["end"] - bar, ((mid + bar // 2) // bar) * bar))
            for s in range(sec["start"], sec["end"]):
                key_rel[s] = prev if s < mid else sec["to_key"]
    for e in form["entries"]:
        if e["kind"] == "answer" and e["section"] not in ("exposition", "counter"):
            # a local answer is written in the dominant of the group's key
            # (realise above): the other voices must hear that key too
            kd, kmin = e["key"]
            ak = ((kd + 7) % 12, bool(kmin) and kd != 7)
            for s_ in range(e["start"], min(n, e["start"] + form["subject_steps"])):
                key_rel[s_] = ak
    p["key"] = np.array([1 + 2 * d + int(mn) for d, mn in key_rel], dtype=np.int16)
    p["next_key"], p["to_key"] = key_lookahead(p["key"])
    if area_rel is not None:
        p["area"] = np.array([1 + 2 * d + int(mn) for d, mn in area_rel], dtype=np.int16)
        p["next_area"], p["to_area"] = key_lookahead(p["area"])
    keys_abs = [((tonic + d) % 12, bool(mn)) for d, mn in key_rel]

    # ---- harmony ---------------------------------------------------------- #
    # In compound meters (6/8, 9/8, 12/8), align Stage 1.5 harmony with the
    # dotted-quarter beat (6 sixteenths) rather than eighth-note subdivisions (2)
    # so Stage 1.5 sees full compound-melody arpeggios and matches Stage 2's beat grid!
    unit = beat if (meter[1] >= 8 and meter[0] % 3 == 0 and meter[0] > 3) else harmonic_unit(meter)
    U = n // unit
    fixed = [set() for _ in range(U)]
    weak = [set() for _ in range(U)]           # entry notes struck inside a unit
    for s, m in entry_notes:
        if s // unit < U:
            (fixed if s % unit == 0 else weak)[s // unit].add(m % 12)
    for q in form["pedals"]:
        for u in range(q["start"] // unit, min(U, q["end"] // unit)):
            fixed[u].add((tonic + q["degree"]) % 12)
    allowed = [None] * U
    S_ = harmony.state_ids

    def put(u, sids):
        if 0 <= u < U:
            allowed[u] = sids if allowed[u] is None else (allowed[u] & sids) or sids

    for c in form["cadences"]:
        u = c["step"] // unit
        kd, kmin = c["key"]
        if c["type"] == "final":
            final_q = ("maj",) if (not kmin or c.get("picardy")) else ("min",)
            put(U - 1, S_(0, final_q, (0,)))
            put(U - 2, S_(0, final_q, (0,)) | S_(7, ("maj", "dom7"), (0,)))
            put(U - 3, S_(7, ("maj", "dom7"), (0,)))
            if form.get("neapolitan"):
                put(U - 4, S_(1, ("maj",), (1,)))                 # bII6
            else:
                put(U - 4, S_(2, ("min", "hdim7", "dim", "min7")) | S_(5, ("maj", "min")))
            continue
        if c["type"] == "DC":
            put(u, S_(8 if kmin else 9, ("maj",) if kmin else ("min",), (0,)))
            put(u - 1, S_(7, ("maj", "dom7"), (0,)))
            continue
        tq = ("min",) if kmin else ("maj",)
        # chords are relative to the local key: the cadence key is the key there
        if c["type"] == "HC":
            put(u, S_(7, ("maj",), (0,)))
            put(u - 1, S_(2, ("min", "hdim7", "dim", "min7"), (0, 1)) | S_(5, ("maj", "min"), (0, 1))
                | S_(0, tq, (0, 1)))
            continue
        if c["type"] == "HC_before":
            put(u - 1, S_(7, ("maj", "dom7"), (0,)))
            put(u - 2, S_(7, ("maj", "dom7"), (0,)) | S_(2, ("min", "hdim7", "dim"), (0, 1)) | S_(5, ("maj", "min"), (0, 1)))
        else:
            put(u, S_(0, tq, (0,) if c["type"] == "PAC" else (0, 1)))
            final_entry = kd == 0 and c["step"] == max(e["start"] for e in form["entries"])
            if final_entry and form.get("dim7_into_final"):
                put(u - 1, S_(11, ("dim7",), (0,)))               # vii°7 into the last entry
            else:
                put(u - 1, S_(7, ("dom7",) if form.get("sevenths") else ("maj", "dom7"), (0,)))
            put(u - 2, S_(2, ("min", "hdim7", "dim", "min7"), (0, 1)) | S_(5, ("maj", "min"), (0, 1))
                | S_(7, ("maj", "dom7"), (0,)))
    # Exposition entries beyond the opening solo: anchor the entry beat to tonic
    # (or dominant if the entry begins on scale degree 5) so the answer/subject
    # lands on crisp local tonic harmony rather than an ambiguous maj7 substitute!
    for e_i, e in enumerate(form["entries"]):
        if e_i == 0 or e.get("section") != "exposition":
            continue
        u_e = int(e["start"]) // unit
        if 0 <= u_e < U:
            kd_e, kmin_e = keys_abs[min(n - 1, int(e["start"]))]
            tq_e = ("min",) if kmin_e else ("maj",)
            # Allow tonic triad (root or 1st inv) or V if entry starts on scale degree 5/2
            ent_pcs = fixed[u_e]
            t_pcs = {kd_e, (kd_e + (3 if kmin_e else 4)) % 12, (kd_e + 7) % 12}
            if not ent_pcs or ent_pcs <= t_pcs:
                put(u_e, S_(0, tq_e, (0, 1)))

    # sequences: fix root motion per chord span in the episode's target key
    seq_list = []
    per_bar = max(1, bar // unit)
    for sec in form["sections"]:
        kind = sec.get("sequence")
        if not kind:
            continue
        a, b = sec["start"], sec["end"] - bar          # leave the last bar for the cadence
        if b - a < 2 * bar:
            continue
        sc = MINOR if sec["to_key"][1] else MAJOR
        n_bars = (b - a) // bar
        if sec.get("locked_sequence"):
            # Lock exactly 3 bars (Statements 0, 1, 2) to the sequential chord chain,
            # leaving the remaining bars of the episode for free neural Bach development & cadence!
            n_bars = min(3, n_bars)
            b = a + n_bars * bar
        if kind == "fifths":
            # two chords per bar, roots falling by diatonic fifths, landing on ii-V;
            # alternate root position & first inversion (Bach's classic smooth 5ths bass: I->IV6->vii°->iii6...)
            chain = [(1 + 4 * (2 * n_bars - 1 - j)) % 7 for j in range(2 * n_bars)]
            spans = [(a + j * (bar // 2), a + (j + 1) * (bar // 2), chain[j], j % 2) for j in range(2 * n_bars)]
            step = -2
        elif kind == "rising56":
            spans = []
            for j in range(n_bars):
                d0 = j % 7
                spans.append((a + j * bar, a + j * bar + bar // 2, d0, 0))
                spans.append((a + j * bar + bar // 2, a + (j + 1) * bar, (d0 + 5) % 7, 1))
            step = 2
        elif kind == "rising_steps":
            # ascending diatonic 6-3 chain, a chord per beat (mirrors falling63 upward!)
            spans = []
            nb = (b - a) // beat
            for j in range(nb):
                spans.append((a + j * beat, a + (j + 1) * beat, (j + 1) % 7, 1))
            step = 2
        else:                                               # falling 6-3 chain, a chord per beat
            spans = []
            nb = (b - a) // beat
            for j in range(nb):
                spans.append((a + j * beat, a + (j + 1) * beat, (4 - j) % 7, 1))
            step = -2
        if (not form.get("free_episode_harmony")) or bool(sec.get("locked_sequence")):
            for s_a, s_b, deg, inv in spans:
                r = sc[deg] if deg < len(sc) else sc[deg % 7]
                third = (sc[(deg + 2) % 7] - r) % 12
                fifth = (sc[(deg + 4) % 7] - r) % 12
                q = "maj" if third == 4 and fifth == 7 else "min" if third == 3 and fifth == 7 else \
                    "dim" if third == 3 and fifth == 6 else "aug"
                if form.get("sevenths") and kind == "fifths" and not sec.get("locked_sequence"):
                    # Clean triads/6th chords on locked_sequence fifths (avoid muddy maj7 -> maj7 chains!);
                    # reserve diatonic 7ths for non-locked sequences or true prepared suspensions!
                    sev = (sc[(deg + 6) % 7] - r) % 12
                    q = {("maj", 10): "dom7", ("min", 10): "min7",
                         ("dim", 10): "hdim7", ("dim", 9): "dim7"}.get((q, sev), q)
                for u in range(s_a // unit, min(U, max(s_a // unit + 1, s_b // unit))):
                    # the chain is in the target key; chord states are relative to
                    # the key in force at that unit
                    local = key_rel[min(n - 1, u * unit)][0]
                    r_loc = (sec["to_key"][0] + r - local) % 12
                    put(u, S_(r_loc, (q,), (inv,)))
        # the melodic restatement: top and bottom active voices
        active = [v for v in range(nv) if v != sec.get("rest_voice")]
        unit_steps = bar if kind != "falling63" else 2 * beat
        stm = (b - a) // unit_steps
        if stm >= 2:
            for v in (active[0], active[-1]):
                seq_list.append({"voice": v, "start": a, "unit": unit_steps, "statements": int(stm),
                                 "step": step})
    keys_u = [keys_abs[min(n - 1, u * unit)] for u in range(U)]
    if form.get("harmony_model"):
        from .harmony_neural import plan_chords_neural
        from .encode import MIDI_LO

        # Build phrase boundaries from Stage 1 cadences so the neural model plans
        # authentic Bach harmonic arcs directly into each cadence & key area!
        cad_cuts = []
        for c in sorted(form["cadences"], key=lambda x: x["step"]):
            cu = min(U - 1, max(0, int(c["step"] // unit)))
            ct = c["type"]
            ct_norm = "PAC" if ct in ("final", "PAC") else ("HC" if ct in ("HC", "HC_before") else ct)
            if ct_norm not in ("PAC", "IAC", "HC", "DC"):
                ct_norm = "none"
            cad_cuts.append((cu, ct_norm))
        p_bounds = []
        cur_s = 0
        for cu, ct_norm in cad_cuts:
            e_u = min(U, cu + 1)
            if e_u - cur_s >= 6:
                p_bounds.append((cur_s, e_u, ct_norm))
                cur_s = e_u
        if cur_s < U:
            p_bounds.append((cur_s, U, "PAC"))

        # Mark units occupied by forced subject/answer entries (so phrases NEVER split mid-subject!)
        # and Stage 1 section starts + explicit pedal pitch classes!
        entry_busy = np.zeros(U, dtype=bool)
        for e_ent in form["entries"]:
            u0_e = max(0, int(e_ent["start"] // unit))
            u1_e = min(U, int((e_ent["start"] + form["subject_steps"] + unit - 1) // unit))
            entry_busy[u0_e:u1_e] = True
        sec_starts = {max(0, min(U - 1, int(sec["start"] // unit))) for sec in form["sections"]}
        pedal_pcs_u = [-1] * U
        for q_ped in form["pedals"]:
            p_abs = (tonic + q_ped["degree"]) % 12
            for u_p in range(q_ped["start"] // unit, min(U, q_ped["end"] // unit)):
                pedal_pcs_u[u_p] = (p_abs - keys_u[u_p][0]) % 12

        pinned_bass = np.full(U, -1, dtype=int)
        for s in range(0, U * unit, beat):
            pn = int(p["pnote"][s, nv - 1])
            if pn >= 2 and pedal_pcs_u[s // unit] < 0:
                pinned_bass[s // unit] = (MIDI_LO + pn - 2) % 12

        states = plan_chords_neural(
            U, keys_u, fixed, allowed, rng,
            ckpt_path=form["harmony_model"],
            weak_notes=weak,
            seventh_bonus=0.30 if form.get("sevenths") else 0.0,
            per_bar_units=per_bar,
            bass_smooth=1.0 if form.get("smooth_harmony") else 0.0,
            phrase_bounds=p_bounds,
            genre=form.get("harmony_genre", "any"),
            richness=int(form.get("harmony_richness", 2)),
            adaptive_richness=True,
            pedal_pcs=pedal_pcs_u, pinned_bass=pinned_bass,
            entry_busy=entry_busy,
            section_starts=sec_starts,
            n_candidates=16,
        )
    else:
        states = harmony.plan_chords(
            U, keys_u, fixed, allowed, rng,
            weak_notes=weak, seventh_bonus=SEVENTH_BONUS if form.get("sevenths") else 0.0,
            stay_bonus=1.0 if form.get("smooth_harmony") else 0.0,
            per_bar_units=per_bar,
            bass_smooth=1.0 if form.get("smooth_harmony") else 0.0,
        )
    chord = np.ones(n, dtype=np.int16)
    bass = np.ones(n, dtype=np.int16)
    for u, st in enumerate(states):
        if st is None:
            continue
        kt = keys_abs[min(n - 1, u * unit)][0]
        r, q, inv = st
        root = (kt + r) % 12
        code = 2 + 12 * QUAL_NAMES.index(q) + (root - tonic) % 12
        tones_q = harmony.QUALS[q]
        b_pc = (root + tones_q[min(int(inv), len(tones_q) - 1)]) % 12
        chord[u * unit:(u + 1) * unit] = code
        bass[u * unit:(u + 1) * unit] = 2 + (b_pc - tonic) % 12
    nxt = np.ones(n, dtype=np.int16)
    cur = 1
    for s in range(n - 1, -1, -1):
        nxt[s] = cur
        if s and chord[s] != chord[s - 1]:
            cur = chord[s]
    p["chord"], p["next_chord"], p["bass"] = chord, nxt, bass

    # ---- texture ---------------------------------------------------------- #
    active = np.full((n, nv), 2, dtype=np.int16)
    first_in = {e["voice"]: e["start"] for e in form["entries"][::-1] if e["section"] == "exposition"}
    for v, st in first_in.items():
        active[:st, v] = 1
    if form.get("areas") is not None:
        # the decision planner's exposition: a voice is silent until its entry
        # (closed loop: a voice whose entry is not planned yet is silent
        # throughout what is being composed now)
        silent = np.zeros((n, nv), dtype=bool)
        for v in range(nv):
            st = min((e["start"] for e in form["entries"] if e["voice"] == v), default=n)
            silent[:st, v] = True
            active[:st, v] = 1
        p["silent"] = silent
    for sec in form["sections"]:
        if sec["type"] == "episode" and sec.get("rest_voice") is not None:
            # the next entry's voice rests for the episode's last bar(s)
            a = max(sec["start"], sec["end"] - (2 * bar if sec.get("final") else bar))
            active[a:sec["end"], sec["rest_voice"]] = 1
    p["active"] = active

    # ---- cadences, pedals, sequences -------------------------------------- #
    to_cad = np.full(n, 16, dtype=np.int16)
    cad_key = np.zeros(n, dtype=np.int16)
    cs = sorted((c["step"], CAD_KEYS.index(cad_key_name(c["key"][0], c["key"][1])) + 1)
                for c in form["cadences"])
    ci = 0
    for k in range(n):
        while ci < len(cs) and cs[ci][0] < k:
            ci += 1
        if ci < len(cs):
            to_cad[k] = _bucket(cs[ci][0] - k)
            cad_key[k] = cs[ci][1]
    p["to_cad"], p["cad_key"] = to_cad, cad_key
    pedal = np.ones(n, dtype=np.int16)
    for q in form["pedals"]:
        pedal[q["start"]:q["end"]] = 2
    p["pedal"] = pedal
    # pedal tones are written into the bass like entries: one held note
    from .encode import MIDI_LO, NOTE0, STOI
    # the final chord: root-position tonic (Picardy third if planned). Not
    # written in: a fixed voicing ignored where the voices were and produced
    # octave leaps and parallels into it. The sampler keeps the last bar to
    # the chord's pitch classes, with the bass on the root, and voices it.
    third = 4 if (mode == "major" or form.get("picardy")) else 3
    p["final_chord"] = {"from": n - bar, "pcs": {tonic, (tonic + third) % 12, (tonic + 7) % 12},
                        "bass": {tonic}}
    for q in form["pedals"]:
        pc = (tonic + q["degree"]) % 12
        m = next(x for x in range(36, 48) if x % 12 == pc)
        v = nv - 1
        if (p["pnote"][q["start"]:q["end"], v] > 0).any():
            continue                                   # an entry is there: no pedal
        p["pnote"][q["start"], v] = 2 + m - MIDI_LO
        p["pnote"][q["start"] + 1:q["end"], v] = 1
        p["grid"][q["start"], v] = NOTE0 + m - MIDI_LO
        p["grid"][q["start"] + 1:q["end"], v] = STOI["HOLD"]
    if form.get("varied_motives"):
        from .motives import plan_varied_episode_motives
        plan_varied_episode_motives(
            p, form, subject, key_rel, centres,
            np.random.default_rng(1000033 * form["n_steps"] + 13 * tonic + nv),
        )
        ep_copies = []
    elif form.get("episode_motives"):
        # its own generator, so plans without motives stay identical
        ep_copies = episode_motives(p, form, subject, key_rel, seq_list,
                                    np.random.default_rng(1000003 * form["n_steps"] + 7 * tonic + nv))
    else:
        ep_copies = []
    seq = np.ones((n, nv), dtype=np.int16)
    for q in seq_list:
        beats = min(4, max(1, q["unit"] // beat))
        seq[q["start"]:q["start"] + q["unit"], q["voice"]] = 1 + beats
        seq[q["start"] + q["unit"]:q["start"] + q["statements"] * q["unit"], q["voice"]] = 5 + beats
    p["seq"] = seq
    p["sequences"] = seq_list
    # ---- countersubject: the line against the answer, restated ------------- #
    copies = []
    ents = form["entries"]
    if len(ents) >= 3 and form.get("countersubject"):
        a1 = ents[1]                                   # the exposition's answer
        src_voice = ents[0]["voice"]
        S = form["subject_steps"]
        side = 1
        for k in range(2, len(ents)):
            e = ents[k]
            if e["kind"] in ("stretto", "inverted") or (k + 1 < len(ents) and ents[k + 1]["kind"] == "stretto"):
                continue
            if e["section"] == "exposition":
                target = ents[k - 1]["voice"]           # the previous entry's voice goes on
            else:
                if rng.random() > 0.8:
                    continue
                cand = [v for v in range(nv) if v != e["voice"]
                        and (p["active"][e["start"]:e["start"] + S, v] == 2).all()
                        and not (p["pnote"][e["start"]:e["start"] + S, v] > 0).any()]
                if not cand:
                    continue
                side = -side                            # alternate above / below the subject
                pref = [v for v in cand if (v < e["voice"]) == (side > 0)] or cand
                target = min(pref, key=lambda v: abs(v - e["voice"]))
            if (p["pnote"][e["start"]:e["start"] + S, target] > 0).any():
                continue
            shift = voices_pitch_cache[k][-1] - voices_pitch_cache[1][-1]
            shift += 12 * round((centres[target] - (centres[src_voice] + shift)) / 12)
            copies.append({"voice": int(target), "start": int(e["start"]), "length": int(S),
                           "src_voice": int(src_voice), "src_start": int(a1["start"]), "shift": int(shift)})
    p["copies"] = copies + ep_copies
    # ---- climax: the soprano's register ceiling over the piece --------------- #
    # research §3 F23: highest soprano note at 0.80-0.92; before it the ceiling
    # rises gradually, after it the line relaxes.
    peak_at = int(n * float(rng.uniform(0.80, 0.90)))
    top_entries = [m for k, e in enumerate(form["entries"]) if e["voice"] == 0
                   for m in voices_pitch_cache[k]]
    base = max(top_entries) if top_entries else centres[0] + 5
    peak = min(79 if form.get("varied_motives") else 86, max(base + 1, centres[0] + 7))
    ceil = np.zeros(n, dtype=np.int16)
    for s_ in range(n):
        if s_ <= peak_at:
            ceil[s_] = int(round(base - 2 + (peak - base + 2) * (s_ / peak_at) ** 1.5))
        else:
            ceil[s_] = int(round(peak - 4 * (s_ - peak_at) / max(1, n - peak_at)))
    # In hierarchical GRPO mode (`varied_motives`), do NOT hard-pin an isolated climax note
    # into p["pnote"] (a hard pin at B5/D6 forces an artificial 18-semitone soprano vault!).
    placed = None
    if not form.get("varied_motives"):
        from .labels import QUALS
        from .encode import MIDI_LO as _LO, NOTE0 as _N0, STOI as _ST
        for off in sorted(range(-2 * bar, 2 * bar + 1, beat), key=abs):
            t = peak_at + off
            t -= t % beat
            if t < form["entries"][0]["start"] + form["subject_steps"] or t + beat > n - bar:
                continue
            if (p["pnote"][max(0, t - beat):t + 2 * beat, 0] > 0).any() or (p["active"][t:t + beat, 0] != 2).all():
                continue
            if any(q["voice"] == 0 and q["start"] <= t < q["start"] + q["length"] for q in copies):
                continue
            code = int(p["chord"][t])
            if code < 2:
                continue
            qi, r = divmod(code - 2, 12)
            pcs = {(tonic + r + x) % 12 for x in QUALS[QUAL_NAMES[qi]]}
            if form.get("paced"):
                if QUAL_NAMES[qi] in ("dim", "aug", "dim7", "hdim7"):
                    continue
                pcs = {(tonic + r + x) % 12 for x in QUALS[QUAL_NAMES[qi]][:3]}
                kd, kmin = key_rel[t]
                pcs &= {(tonic + kd + x) % 12 for x in (MINOR if kmin else MAJOR)}
            cands = [m for m in range(peak - 3, peak + 1) if m % 12 in pcs]
            if not cands:
                continue
            m = max(cands)
            p["pnote"][t, 0] = 2 + m - _LO
            p["pnote"][t + 1:t + beat, 0] = 1
            p["grid"][t, 0] = _N0 + m - _LO
            p["grid"][t + 1:t + beat, 0] = _ST["HOLD"]
            placed = (t, m)
            break
    p["climax"] = {"step": placed[0] if placed else peak_at, "peak": int(placed[1] if placed else peak),
                   "ceiling": ceil, "written": placed is not None}
    if form.get("paced"):
        _close_written_leaps(p, form, n, nv)
        p["texture"] = texture_plan(form, n, nv)
    p["plan_source"] = "planner"
    p["form"] = form
    p["prompt_steps"] = form["entries"][0]["start"] + form["subject_steps"]
    p["pedal_notes"] = [((tonic + q["degree"]) % 12, q["start"], q["end"]) for q in form["pedals"]]
    return p


def texture_plan(form, n, nv):
    """(n, nv): 2 = an active voice (moves freely), 1 = a sustaining voice
    (holds, moves mostly on beats), 0 = no plan. Bach keeps about two voices
    active at a time (BWV 543: 1-2 active voices on 63% of beats; our
    BWV 543 fugues ran 3+ voices on 66%): the voice with the subject and one
    partner (the voice that just had the previous entry, i.e. the
    countersubject), or the two voices carrying an episode's motive."""
    tex = np.zeros((n, nv), dtype=np.int8)
    if nv < 3:
        return tex
    S, bar = form["subject_steps"], form["bar"]
    ents = sorted(form["entries"], key=lambda e: e["start"])
    entered = set()
    prev_voice = None
    for k, e in enumerate(ents):
        a, b = e["start"], min(n, e["start"] + S)
        entered.add(e["voice"])
        act = {e["voice"]}
        if prev_voice is not None and prev_voice != e["voice"]:
            act.add(prev_voice)
        # a stretto partner or an overlapping entry is active too
        for f in ents:
            if f is not e and f["start"] < b and a < f["start"] + S:
                act.add(f["voice"])
        for v in range(nv):
            if v in entered or v in act:
                cur = tex[a:b, v]
                tex[a:b, v] = np.maximum(cur, 2 if v in act else 1)
        prev_voice = e["voice"]
    for sec in form["sections"]:
        if sec["type"] != "episode":
            continue
        a, b = sec["start"], min(n, sec["end"])
        act = set(sec.get("motive_voices") or [])
        if len(act) < 2:
            # no motive pair: the two voices that sound most in the last entry go on
            act |= {v for v in range(nv) if tex[max(0, a - 1), v] == 2}
        act = set(list(act)[:2])
        for v in range(nv):
            # only overwrite free time (entries keep their own plan)
            free = tex[a:b, v] == 0
            tex[a:b, v][free] = 2 if v in act else 1
    for c in form["cadences"]:
        t = int(c["step"])
        tex[max(0, t - bar):min(n, t + form["beat"]), :] = 0   # cadences: no plan
    tex[max(0, n - 2 * bar):] = 0
    return tex


def _close_written_leaps(p, form, n, nv):
    """Two written-in notes in a row in one voice (an entry, then a motive
    fragment, a false entry, the climax note or a pedal) more than an octave
    apart: move the later non-entry segment by octaves toward the earlier note
    (the leap_big breaks of v7x all landed on written-in notes)."""
    from .encode import MIDI_LO, NOTE0
    role = p.get("role")
    for v in range(nv):
        atts = [t for t in range(n) if p["pnote"][t, v] >= 2]
        k = 1
        while k < len(atts):
            t0, t1 = atts[k - 1], atts[k]
            # only notes that follow each other in the line (no free note between)
            if (p["pnote"][t0 + 1:t1, v] == 0).sum() > 4:
                k += 1
                continue
            m0 = MIDI_LO + int(p["pnote"][t0, v]) - 2
            m1 = MIDI_LO + int(p["pnote"][t1, v]) - 2
            if abs(m1 - m0) <= 12 or (role is not None and role[t1, v] in (2, 3)):
                k += 1
                continue
            # the segment starting at t1: consecutive written-in attacks
            seg = [t1]
            j = k + 1
            while j < len(atts) and (p["pnote"][seg[-1] + 1:atts[j], v] == 0).sum() == 0:
                seg.append(atts[j])
                j += 1
            sh = -12 if m1 > m0 else 12
            while abs(m1 + sh - m0) > 12:
                sh += -12 if m1 > m0 else 12
            ms = [MIDI_LO + int(p["pnote"][t, v]) - 2 + sh for t in seg]
            if min(ms) >= MIDI_LO and max(ms) < MIDI_LO + 88:
                for t, m in zip(seg, ms):
                    p["pnote"][t, v] = 2 + m - MIDI_LO
                    p["grid"][t, v] = NOTE0 + m - MIDI_LO
            k = j


def plan_piece(subject, meter, mode, tonic, nv, seed=0, piece_id="planned", groups=None,
               motives=False, paced=False, sevenths=False, smooth_harmony=False,
               varied_motives=False, harmony_model=None, harmony_richness=2,
               harmony_genre="any", free_episode_harmony=False):
    """groups: number of middle-section entry groups (default 2-4; 6-8 gives a
    fugue at the scale of BWV 543). motives: episodes worked from subject
    fragments (episode_motives). varied_motives: Stage 1 motivic variation,
    short sequences and development of earlier variations (motives.py)."""
    rng = np.random.default_rng(seed)
    form = plan_form(subject, meter, mode, tonic, nv, rng, groups, paced=paced,
                     varied_motives=varied_motives)
    form["episode_motives"] = motives
    form["varied_motives"] = varied_motives
    form["sevenths"] = sevenths
    if harmony_model:
        form["harmony_model"] = str(harmony_model)
        form["harmony_richness"] = int(harmony_richness)
        form["harmony_genre"] = str(harmony_genre)
        form["free_episode_harmony"] = bool(free_episode_harmony)
    if smooth_harmony:
        form["smooth_harmony"] = True
    if paced:
        form = vet_strettos(form, subject)
    if motives and not paced:
        r2 = np.random.default_rng(seed + 977)
        for sec in form["sections"]:
            if sec["type"] == "episode" and sec["end"] - sec["start"] >= 3 * form["bar"] and not sec.get("sequence"):
                sec["sequence"] = _choose(r2, [("fifths", 0.5), ("rising56", 0.25), ("falling63", 0.25)])
    return realise_plan(form, subject, rng, piece_id)


def describe(form) -> str:
    bar = form["bar"]
    roman = lambda k: cad_key_name(k[0], k[1])
    out = [f"{form['n_steps'] / bar:.0f} bars, {form['nv']} voices, {form['mode']}"]
    for sec in form["sections"]:
        line = f"  bars {sec['start'] / bar + 1:5.1f}-{sec['end'] / bar + 1:5.1f} {sec['type']:10s}"
        if sec["type"] == "entries":
            line += f" in {roman(sec['key'])}"
        if sec["type"] == "episode":
            line += f" -> {roman(sec['to_key'])}" + (f", sequence {sec['sequence']}" if sec.get("sequence") else "")
            if sec.get("codetta"):
                line += " (codetta)"
            if sec.get("statements"):
                d_str = f" {sec['seq_dir']}" if sec.get("seq_dir") else ""
                sv_str = f" in {sec['sequenced_voices']} voices" if sec.get("sequenced_voices") else ""
                line += f" x{sec['statements']}{d_str} of {sec['unit_beats']:g} beats{sv_str}"
            if sec.get("motive"):
                line += f", {sec['motive']} in v" + "/v".join(str(v + 1) for v in sec["motive_voices"])
            if sec.get("false_entry") is not None:
                line += f", false entry in v{sec['false_entry'] + 1}"
            if sec.get("rest_voice") is not None:
                line += f", voice {sec['rest_voice'] + 1} rests before its entry"
        ents = [e for e in form["entries"] if sec["start"] <= e["start"] < sec["end"]]
        if ents:
            line += "; entries: " + ", ".join(f"v{e['voice'] + 1} {e['kind']}"
                                             + (f" ({e['interval']:+d}, +{(e['start'] - ents[0]['start']) / form['beat']:.0f} beats)"
                                                if e["kind"] == "stretto" else "") for e in ents)
        out.append(line)
    for q in form["pedals"]:
        out.append(f"  pedal on {'tonic' if q['degree'] == 0 else 'dominant'} bars "
                   f"{q['start'] / bar + 1:.1f}-{q['end'] / bar + 1:.1f}")
    if form["mode"] == "minor":
        out.append(f"  Picardy third: {form['picardy']}; Neapolitan before the last V: {form.get('neapolitan')}")
    out.append(f"  countersubject restated against later entries: {form.get('countersubject')}")
    out.append(f"  diminished 7th into the final entry: {form.get('dim7_into_final')}; "
               f"deceptive cadence before the coda: {any(c['type'] == 'DC' for c in form['cadences'])}")
    return "\n".join(out)


def subject_from_piece(pid: str):
    """(subject, meter, mode, tonic, voices) of a corpus fugue."""
    from .encode import load_corpus
    from .entries import detect
    p = next(x for x in load_corpus(ROOT, baroque=True, detect_entries=False) if x["piece_id"] == pid)
    f = ROOT / "data" / "canonical" / f"{pid}.json"
    if not f.exists():
        f = ROOT / "data" / "canonical_baroque" / f"{pid}.json"
    score = json.loads(f.read_text())
    ap = ROOT / "data" / "annotations" / f"{pid}.json"
    ann = json.loads(ap.read_text())["annotations"] if ap.exists() else None
    det = detect(score, ann)
    subject = [(Fraction(o), Fraction(d), int(m)) for o, d, m, _ in det["subject"]]
    meter = (4, 4) if p["meter_tok"] == "METER_other" else tuple(int(x) for x in p["meter_tok"].split("_")[1:3])
    return subject, meter, p["mode"], p["tonic"], p["nv"]


def main(argv=None) -> int:
    from .compose import parse_subject
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject-from")
    ap.add_argument("--subject")
    ap.add_argument("--meter", default="4/4")
    ap.add_argument("--mode", default="minor")
    ap.add_argument("--tonic", type=int, default=0)
    ap.add_argument("--voices", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.subject_from:
        subject, meter, mode, tonic, nv = subject_from_piece(args.subject_from)
    else:
        subject = parse_subject(args.subject)
        meter = tuple(int(x) for x in args.meter.split("/"))
        mode, tonic, nv = args.mode, args.tonic, args.voices
    p = plan_piece(subject, meter, mode, tonic, nv, seed=args.seed)
    print(describe(p["form"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
