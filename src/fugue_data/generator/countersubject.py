"""Invertible exposition Countersubject (CS) design, transposition, and scoring.

In Baroque fugues, the free line accompanying Entry 2 (the answer) establishes a
recurring Countersubject that is:
  1. Invertible at the octave (prefers 3rds/6ths on beats, avoids exposed 5ths
     that invert to 4ths above the bass, stays within ~1 octave of the answer,
     and avoids crossings).
  2. Rhythmically complementary to the subject/answer (low onset-synchrony
     Jaccard, contrasting attack density so voices breathe independently rather
     than marching in lockstep or drowning in continuous scalar filler).
  3. Melodically distinctive (clean chordal skips + suspensions rather than
     featureless one-direction scale runs).

This module provides:
  - ``cs_source_span(p)``: locates the exposition CS source voice and step span.
  - ``cs_transpose_pitch(...)``: key-aware diatonic degree transposition of CS
    notes from Entry 2's local key into any returning entry's key.
  - ``cs_skeleton_invention_cost(...)``: Stage 2 phrase-selection score during
    Entry 2 to steer the beat skeleton toward invertible 3rds/6ths.
  - ``cs_invention_cost(...)``: Stage 3 bar-selection score during Entry 2.
  - ``cs_return_cost(...)``: Stage 3 bar-selection score during returning CS
    statements (rewarding faithful rhythm and diatonic contour).
"""

from __future__ import annotations

import numpy as np

from .encode import MIDI_HI, MIDI_LO, NOTE0, STOI
from .skeleton import N_NOTES

_MAJOR_SC = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SC = (0, 2, 3, 5, 7, 8, 10)  # natural minor degree lattice
_IMPERF_IC = {3, 4, 8, 9}


def _key_at_step(p: dict, s: int) -> tuple[int, bool]:
    tonic = int(p.get("tonic", 0))
    mode_minor = p.get("mode", "minor") == "minor"
    keys = p.get("key")
    if keys is not None and len(keys) > 0:
        kk = int(keys[min(max(0, s), len(keys) - 1)])
        if kk > 0:
            return (tonic + (kk - 1) // 2) % 12, bool((kk - 1) % 2)
    return tonic, mode_minor


def _nearest_degree(midi: int, kt: int, minor: bool) -> tuple[int, int, int]:
    """Map MIDI pitch to (octave_idx, degree 0..6, chromatic_offset) in (kt, minor)."""
    sc = _MINOR_SC if minor else _MAJOR_SC
    rel = midi - kt
    octv, pc = divmod(rel, 12)
    best_deg, best_off = 0, 99
    for d, sd in enumerate(sc):
        diff = pc - sd
        if diff > 6:
            diff -= 12
        elif diff < -6:
            diff += 12
        if abs(diff) < abs(best_off):
            best_off = diff
            best_deg = d
    # Handle wrap when pc==11 and sd==0 (diff == -1, belongs to octv + 1)
    if best_deg == 0 and pc >= 10:
        octv += 1
    elif best_deg == 6 and pc <= 1:
        octv -= 1
    return octv, best_deg, best_off


def cs_transpose_pitch(
    src_midi: int,
    p: dict,
    src_step: int,
    dst_step: int,
    approx_shift: int,
) -> int:
    """Diatonically transpose ``src_midi`` from Entry 2's key into the returning key.

    Preserves scale-degree function (including chromatic leading-tone / accidental
    offset) and picks the octave closest to ``src_midi + approx_shift`` so the
    returning countersubject sits cleanly in the target voice's register.
    """
    skt, smin = _key_at_step(p, src_step)
    dkt, dmin = _key_at_step(p, dst_step)
    dsc = _MINOR_SC if dmin else _MAJOR_SC
    _, deg, off = _nearest_degree(int(src_midi), skt, smin)
    # Keep raised leading tone (#7) in minor when source had raised #7
    if smin and dmin and deg == 6 and off == 1:
        tgt_pc = (dkt + 11) % 12
    else:
        tgt_pc = (dkt + dsc[deg] + off) % 12
    anchor = int(src_midi) + int(approx_shift)
    # Closest MIDI pitch with pitch class tgt_pc to anchor
    delta = (tgt_pc - (anchor % 12) + 6) % 12 - 6
    out = anchor + delta
    while out < 36:
        out += 12
    while out > 86:
        out -= 12
    return int(np.clip(out, MIDI_LO, MIDI_HI))


def _voice_range(v: int, nv: int) -> tuple[int, int]:
    """Natural Baroque keyboard tessitura (lo, hi) for canonical voice ``v`` of ``nv``."""
    if nv <= 2:
        return (58, 84) if v == 0 else (38, 66)
    if nv == 3:
        return ((58, 84), (52, 76), (36, 62))[min(v, 2)]
    if nv == 4:
        return ((60, 84), (54, 76), (48, 70), (36, 60))[min(v, 3)]
    lo = max(36, 60 - 6 * v)
    hi = min(84, 84 - 6 * v)
    return (lo, hi)


def cs_best_octave_shift(
    src_pitches: list[tuple[int, int, int]],
    p: dict,
    approx_shift: int,
    dst_voice: int,
    forced_at: dict[tuple[int, int], int] | None,
    nv: int,
) -> int:
    """Pick the octave-adjusted shift ``approx_shift + 12*k`` (``k in {-1, 0, +1}``)
    that avoids crossing forced entries and sits cleanly in ``dst_voice``'s range.

    ``src_pitches`` is a list of ``(src_step, dst_step, src_midi)`` pairs from Entry 2.
    ``forced_at`` optionally maps ``(dst_step, other_voice) -> forced_midi``.
    """
    if not src_pitches:
        return int(approx_shift)
    v_lo, v_hi = _voice_range(dst_voice, nv)
    v_mid = 0.5 * (v_lo + v_hi)
    best_sh = int(approx_shift)
    best_cost = float("inf")
    for k in (0, 1, -1):
        sh_cand = int(approx_shift) + 12 * k
        cost = 0.25 * abs(k)
        mapped = []
        for src_s, dst_s, m_src in src_pitches:
            m_exp = cs_transpose_pitch(m_src, p, src_s, dst_s, sh_cand)
            mapped.append(m_exp)
            if m_exp < v_lo:
                cost += 3.5 * (v_lo - m_exp) / 12.0 + 1.2
            elif m_exp > v_hi:
                cost += 3.5 * (m_exp - v_hi) / 12.0 + 1.2
            if forced_at:
                for w in range(nv):
                    if w == dst_voice:
                        continue
                    mw = forced_at.get((dst_s, w))
                    if mw is None:
                        continue
                    if (dst_voice < w and m_exp < mw) or (dst_voice > w and m_exp > mw):
                        cost += 8.0
                    elif m_exp == mw:
                        cost += 3.0
                    elif abs(dst_voice - w) == 1 and abs(m_exp - mw) > 19:
                        cost += 0.6
        if mapped:
            cost += 0.12 * abs(float(np.mean(mapped)) - v_mid)
        if cost < best_cost:
            best_cost = cost
            best_sh = sh_cand
    return best_sh


def cs_source_span(p: dict) -> tuple[int, int, int, int] | None:
    """Return ``(cs_voice, ans_voice, start_step, end_step)`` for the exposition CS.

    Uses ``p["form"]["entries"]`` when ``form.countersubject`` is true (or when
    ``p["copies"]`` references Entry 2). Returns ``None`` if unavailable.
    """
    form = p.get("form") or {}
    ents = form.get("entries") or []
    if len(ents) < 2:
        return None
    if not form.get("countersubject") and not p.get("copies"):
        return None
    s_len = int(form.get("subject_steps", 0))
    if s_len <= 0:
        return None
    e0, e1 = ents[0], ents[1]
    cs_v = int(e0["voice"])
    ans_v = int(e1["voice"])
    if cs_v == ans_v:
        return None
    start = int(e1["start"])
    end = min(int(p["n_steps"]), start + s_len)
    if end <= start:
        return None
    return cs_v, ans_v, start, end


def cs_skeleton_invention_cost(
    skel_tok: np.ndarray,
    starts_b: np.ndarray,
    b0: int,
    b1: int,
    cs_span: tuple[int, int, int, int] | None,
) -> float:
    """Stage 2 phrase-selection cost during Entry 2 to favor octave-invertible CS beats."""
    if cs_span is None:
        return 0.0
    cs_v, ans_v, s_a, s_b = cs_span
    cost = 0.0
    prev_cs = -1
    for bi in range(b0, b1):
        st = int(starts_b[bi])
        if not (s_a <= st < s_b):
            continue
        tc = int(skel_tok[bi, cs_v])
        ta = int(skel_tok[bi, ans_v])
        if not (NOTE0 <= tc < NOTE0 + N_NOTES):
            cost += 1.5  # CS shouldn't drop silent during Entry 2
            continue
        mc = MIDI_LO + tc - NOTE0
        if NOTE0 <= ta < NOTE0 + N_NOTES:
            ma = MIDI_LO + ta - NOTE0
            dist = abs(mc - ma)
            ic = dist % 12
            if ic in _IMPERF_IC:
                cost -= 0.75  # 3rds and 6ths invert cleanly at the octave!
            elif ic == 7:
                cost += 2.2   # 5th inverts to a 4th above bass -> avoid on beats!
            elif ic == 0:
                cost += 1.4   # unison/octave weak in 2-voice invertible CS
            if dist > 12:
                cost += 1.5   # > octave crosses voices upon octave inversion
            if (cs_v < ans_v and mc < ma) or (cs_v > ans_v and mc > ma):
                cost += 3.0   # crossing during CS invention
        if prev_cs >= 0 and mc == prev_cs:
            cost += 0.4       # mild nudge against static repeated beat note
        prev_cs = mc
    return cost


def cs_skeleton_return_cost(
    skel_tok: np.ndarray,
    b0: int,
    b1: int,
    p: dict,
    skel_copy_at: dict[tuple[int, int], tuple[int, int, int, int, int]],
    shift_override: dict[tuple[int, int], int] | None = None,
) -> float:
    """Stage 2 phrase-selection cost rewarding beat-skeleton alignment with returning CS."""
    if not skel_copy_at:
        return 0.0
    nv = skel_tok.shape[1]
    cost = 0.0
    for bi in range(b0, b1):
        for v in range(nv):
            sc = skel_copy_at.get((bi, v))
            if sc is None:
                continue
            src_b, src_v, sh, src_st, dst_st = sc
            if shift_override is not None and (bi, v) in shift_override:
                sh = shift_override[(bi, v)]
            st_src = int(skel_tok[src_b, src_v])
            st_cur = int(skel_tok[bi, v])
            if not (NOTE0 <= st_src < NOTE0 + N_NOTES):
                continue
            m_exp = cs_transpose_pitch(MIDI_LO + st_src - NOTE0, p, src_st, dst_st, sh)
            if NOTE0 <= st_cur < NOTE0 + N_NOTES:
                err = abs((MIDI_LO + st_cur - NOTE0) - m_exp)
                if err == 0:
                    cost -= 0.9
                elif err <= 2:
                    cost -= 0.2
                else:
                    cost += 0.8
            else:
                cost += 1.2
    return cost


def _sounding_window(grid: np.ndarray, a: int, b: int) -> np.ndarray:
    """Return (b - a, nv) MIDI sounding pitches (-1 for rest)."""
    rest, hold = STOI["REST"], STOI["HOLD"]
    nv = grid.shape[1]
    cur = np.full(nv, -1, dtype=np.int32)
    for t in range(a):
        for v in range(nv):
            tk = int(grid[t, v])
            if tk == rest:
                cur[v] = -1
            elif NOTE0 <= tk < NOTE0 + N_NOTES:
                cur[v] = MIDI_LO + tk - NOTE0
    out = np.full((b - a, nv), -1, dtype=np.int32)
    for idx, t in enumerate(range(a, b)):
        for v in range(nv):
            tk = int(grid[t, v])
            if tk == rest:
                cur[v] = -1
            elif NOTE0 <= tk < NOTE0 + N_NOTES:
                cur[v] = MIDI_LO + tk - NOTE0
        out[idx] = cur
    return out


def cs_invention_cost(
    grid: np.ndarray,
    a: int,
    b: int,
    beat_steps: int,
    cs_span: tuple[int, int, int, int] | None,
) -> float:
    """Stage 3 bar-selection cost while inventing the Countersubject against Entry 2.

    Rewards:
      - Octave-invertible imperfect consonances (3rds/6ths) on beat onsets,
      - Rhythmic complementarity (low onset-synchrony Jaccard vs. the answer),
      - Distinctive melodic contour (chordal skips, no 5+ note monotone scales).
    Penalizes:
      - Exposed beat 5ths (which invert to bare 4ths above the bass),
      - Wide span > 12 semitones or crossings against the answer,
      - Lockstep synchronous attacks or continuous scalar filler.
    """
    if cs_span is None:
        return 0.0
    cs_v, ans_v, s_a, s_b = cs_span
    lo, hi = max(a, s_a), min(b, s_b)
    if hi - lo < max(2, beat_steps):
        return 0.0

    snd = _sounding_window(grid, lo, hi)
    cost = 0.0

    # 1. Invertibility on beat onsets
    for t in range(lo, hi):
        if t % beat_steps != 0:
            continue
        mc = int(snd[t - lo, cs_v])
        ma = int(snd[t - lo, ans_v])
        if mc < 0 or ma < 0:
            continue
        dist = abs(mc - ma)
        ic = dist % 12
        if ic in _IMPERF_IC:
            cost -= 0.7
        elif ic == 7:
            # 5th on beat: penalize unless cs leaves immediately by step (passing/susp)
            nxt = -1
            for t2 in range(t + 1, min(len(grid), t + beat_steps + 1)):
                tk2 = int(grid[t2, cs_v])
                if NOTE0 <= tk2 < NOTE0 + N_NOTES:
                    nxt = MIDI_LO + tk2 - NOTE0
                    break
                if tk2 == STOI["REST"]:
                    break
            cost += 1.2 if (nxt >= 0 and 1 <= abs(nxt - mc) <= 2) else 2.8
        elif ic == 0:
            cost += 1.2
        if dist > 12:
            cost += 1.5
        if (cs_v < ans_v and mc < ma) or (cs_v > ans_v and mc > ma):
            cost += 3.0

    # 2. Rhythmic complementarity vs. the answer
    cs_atts = [
        (t, MIDI_LO + int(grid[t, cs_v]) - NOTE0)
        for t in range(lo, hi)
        if NOTE0 <= int(grid[t, cs_v]) < NOTE0 + N_NOTES
    ]
    ans_atts = {
        t for t in range(lo, hi)
        if NOTE0 <= int(grid[t, ans_v]) < NOTE0 + N_NOTES
    }
    cs_set = {t for t, _ in cs_atts}
    if not cs_set:
        return cost + 6.0
    union = cs_set | ans_atts
    if union and ans_atts:
        jacc = len(cs_set & ans_atts) / float(len(union))
        if jacc > 0.52:
            cost += 7.0 * (jacc - 0.52)
        elif 0.12 <= jacc <= 0.45:
            cost -= 0.8  # ideal Baroque rhythmic independence!
        # Attack-rate contrast: against a busy answer (>= 6 attacks/bar), avoid frantic 16ths
        bars_w = max(0.5, (hi - lo) / max(4.0, 4.0 * beat_steps))
        ans_rate = len(ans_atts) / bars_w
        cs_rate = len(cs_atts) / bars_w
        if ans_rate >= 6.0 and cs_rate > ans_rate + 2.0:
            cost += 0.45 * (cs_rate - ans_rate - 2.0)

    # 3. Melodic distinctiveness (discourage continuous monotone scalar runs; reward a crisp skip)
    if len(cs_atts) >= 4:
        ivs = [cs_atts[k + 1][1] - cs_atts[k][1] for k in range(len(cs_atts) - 1)]
        gaps = [cs_atts[k + 1][0] - cs_atts[k][0] for k in range(len(cs_atts) - 1)]
        run = 0
        prev_sgn = 0
        has_skip = False
        for iv, gp in zip(ivs, gaps):
            if 3 <= abs(iv) <= 7:
                has_skip = True
            if 1 <= abs(iv) <= 2 and gp <= 2:
                sgn = 1 if iv > 0 else -1
                if sgn == prev_sgn:
                    run += 1
                else:
                    run = 1
                    prev_sgn = sgn
                if run >= 4:
                    cost += 1.6  # long one-direction fast scale inside CS!
            else:
                run = 0
                prev_sgn = 0
        if has_skip:
            cost -= 0.6
        else:
            cost += 1.0

    return cost


def cs_return_cost(
    grid: np.ndarray,
    a: int,
    b: int,
    p: dict,
    dim_copy_at: dict[tuple[int, int], tuple[int, int, int, bool]],
    shift_override: dict[tuple[int, int], int] | None = None,
) -> float:
    """Stage 3 bar-selection cost rewarding faithful rhythm & diatonic contour on CS returns."""
    if not dim_copy_at:
        return 0.0
    rest, hold = STOI["REST"], STOI["HOLD"]
    nv = grid.shape[1]
    cost = 0.0
    for v in range(nv):
        for s in range(a, b):
            dc = dim_copy_at.get((s, v))
            if dc is None:
                continue
            src_s, src_v, sh, is_st = dc
            if shift_override is not None and (s, v) in shift_override:
                sh = shift_override[(s, v)]
            t_src = int(grid[src_s, src_v])
            t_cur = int(grid[s, v])
            if t_src == rest:
                cost += (-0.20 if t_cur == rest else 0.30)
            elif t_src == hold and not is_st:
                cost += (-0.12 if t_cur == hold else 0.20)
            elif NOTE0 <= t_src < NOTE0 + N_NOTES:
                m_src = MIDI_LO + t_src - NOTE0
                m_exp = cs_transpose_pitch(m_src, p, src_s, s, sh)
                if NOTE0 <= t_cur < NOTE0 + N_NOTES:
                    m_cur = MIDI_LO + t_cur - NOTE0
                    err = abs(m_cur - m_exp)
                    if err == 0:
                        cost -= 0.55   # exact diatonic CS restatement!
                    elif err <= 2:
                        cost -= 0.18   # clean harmonic adaptation
                    else:
                        cost += 0.40   # drifted away from CS pitch
                else:
                    cost += 0.50       # missed a CS attack completely
    return cost
