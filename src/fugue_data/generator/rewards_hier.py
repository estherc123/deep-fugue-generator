"""Modular verifiable & musical-flow reward suite for Stage 2 & Stage 3 GRPO.

Every scorer returns `(total_reward: float, components: dict[str, float])` so
individual reward terms (counterpoint rules, harmonic tension/tritones,
directional flow, rhythmic inertia, texture balance, skeleton fidelity) are
logged separately and future learned embeddings (`E_flow`) can be plugged in
cleanly without changing the GRPO trainers.
"""

from __future__ import annotations

import numpy as np

from .bach_rules import FORBIDDEN, check, sounding
from .beat_harmony import chord_pcs, resolves_down
from .encode import MIDI_LO, NOTE0, STOI
from .labels import QUAL_NAMES, QUALS
from .motif_history import MotifHistory
from .skeleton import N_NOTES

_NQ = len(QUAL_NAMES)
_CONS_IC = {0, 3, 4, 7, 8, 9}


def _chord_pcs_of(cid: int, tonic: int) -> tuple[set[int] | None, set[int] | None]:
    """Decode chord token ID into (full_pcs, triad_pcs) relative to absolute pitch classes."""
    if cid <= 1:
        return None, None
    idx = cid - 2
    r = (tonic + idx // _NQ) % 12
    q = QUAL_NAMES[idx % _NQ]
    iv = QUALS[q]
    full = {(r + t) % 12 for t in iv}
    triad = {(r + t) % 12 for t in iv[:3]}
    return full, triad


def _key_scale(kk: int, tonic: int, mode: str) -> tuple[int, bool, set[int]]:
    if kk > 0:
        kt = (tonic + (kk - 1) // 2) % 12
        minor = bool((kk - 1) % 2)
    else:
        kt = tonic
        minor = (mode == "minor")
    offs = (0, 2, 3, 5, 7, 8, 9, 10, 11) if minor else (0, 2, 4, 5, 7, 9, 11)
    return kt, minor, {(kt + x) % 12 for x in offs}


def _short_window_stagnation(pitches: list[int]) -> tuple[int, int, int]:
    """Detect degenerate zero-efficiency short-window patterns WITHOUT penalizing
    genuine melodic arches like A-B-C-B-A or A-B-C-D-E-F-A!

    Returns (aaa_cnt, abab_cnt, ababa_cnt):
      - aaa_cnt:   eff(t, t+1) == 0 for 2 consecutive steps (A-A-A stuck note)
      - abab_cnt:  eff(t, t+2) == 0 for 2 consecutive steps (A-B-A-B ping-pong)
      - ababa_cnt: eff(t, t+2) == 0 for 3 consecutive steps (A-B-A-B-A trill trap)
    """
    m = len(pitches)
    aaa = 0
    for i in range(m - 2):
        if pitches[i] == pitches[i + 1] == pitches[i + 2]:
            aaa += 1
    # eff_2[i] == 0 iff pitches[i] == pitches[i + 2] and pitches[i] != pitches[i + 1]
    z2 = [pitches[i] == pitches[i + 2] and pitches[i] != pitches[i + 1] for i in range(max(0, m - 2))]
    abab = sum(1 for i in range(len(z2) - 1) if z2[i] and z2[i + 1])
    ababa = sum(1 for i in range(len(z2) - 2) if z2[i] and z2[i + 1] and z2[i + 2])
    return aaa, abab, ababa


def _zero_shift_periodic_loops(pitches: list[int], max_lag: int = 12) -> float:
    """Detect zero-transposition periodic loops of lag k in 3..max_lag attacks
    (catches A-B-C|A-B-C, B-A-G-A|B-A-G-A, and a-b-c-d-e-d-c-b|a-b-c-d-e-d-c-b)
    while NEVER penalizing genuine transposed Baroque sequences (shift != 0)."""
    n = len(pitches)
    if n < 6:
        return 0.0
    pen = 0.0
    for t in range(6, n + 1):
        for k in range(3, min(max_lag, t // 2) + 1):
            a = pitches[t - 2 * k : t - k]
            b = pitches[t - k : t]
            if len(set(b)) < 2:
                continue
            eq = sum(1 for x, y in zip(a, b) if x == y)
            thr = k if k == 3 else int(np.ceil(0.80 * k))
            if eq >= thr:
                # Longer zero-shift loops (k>=4) are pure mechanical cycling; weight stronger
                pen += 0.35 if k == 3 else 0.70
                break
    return pen


# --------------------------------------------------------------------------- #
# Stage 2: Beat-Level Skeleton Reward                                         #
# --------------------------------------------------------------------------- #

DEFAULT_SKEL_WEIGHTS = {
    "rules": 1.6,
    "harmony": 1.2,
    "beat5": 0.7,
    "flow": 1.0,
    "activity": 0.6,
}


def score_skeleton_rollout(
    skel_tok: np.ndarray,
    skel_attr: np.ndarray,
    b0: int,
    b1: int,
    *,
    tonic: int,
    mode: str,
    key_b: np.ndarray,
    chord_b: np.ndarray | None,
    bass_b: np.ndarray | None,
    pedal_b: np.ndarray | None,
    forced_mask: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
    extra_fn=None,
) -> tuple[float, dict[str, float]]:
    """Score rolled-out beats [b0, b1) of a Stage 2 beat skeleton.

    `skel_tok` and `skel_attr` have shape (B_total, nv) in canonical voice
    order (0 = soprano .. nv-1 = bass), covering at least [max(0, b0-2), b1).
    """
    w = weights or DEFAULT_SKEL_WEIGHTS
    nv = skel_tok.shape[1]
    nb = max(1, b1 - b0)

    # Convert tokens to MIDI (-1 for REST/non-note)
    midi = np.where((skel_tok >= NOTE0) & (skel_tok < NOTE0 + N_NOTES),
                    MIDI_LO + skel_tok - NOTE0, -1)

    # --- 1. Counterpoint & voice-leading rules ---
    rule_pen = 0.0
    beat5_cnt = 0
    free_notes = 0
    chord_hits = 0
    tri_planned = 0
    tri_voiced = 0
    bass_planned = 0
    bass_hits = 0

    bass_moves = 0
    bass_45 = 0
    bass_step = 0
    outer_moves = 0
    outer_contrary = 0
    mel_iv = 0
    mel_step = 0
    leap_rec_tot = 0
    leap_rec_ok = 0
    susp_good = 0
    act_beats = 0
    good_act_beats = 0

    for b in range(b0, b1):
        ps = [int(midi[b, v]) for v in range(nv)]
        live = [(v, ps[v]) for v in range(nv) if ps[v] >= 0]
        is_ped = pedal_b is not None and int(pedal_b[b]) == 2
        kt, minor, sc = _key_scale(int(key_b[b]), tonic, mode)
        lt = (kt + 11) % 12

        # Anti-cheat: empty / solo beat when >=2 voices should sound
        if len(live) < min(2, nv):
            rule_pen += 0.9

        # Compass, crossings, doubled leading tone, harsh m2/M7
        lt_cnt = 0
        for v, m in live:
            is_free = (forced_mask is None) or (not bool(forced_mask[b, v]))
            if is_free:
                if m < 36 or m > 86:
                    rule_pen += 0.8
            if m % 12 == lt:
                lt_cnt += 1
        if lt_cnt >= 2:
            rule_pen += 0.5

        for i in range(len(live)):
            vi, mi = live[i]
            for j in range(i + 1, len(live)):
                vj, mj = live[j]
                # Voice crossing (especially bass crossing)
                if mi < mj:
                    rule_pen += 0.8 if vj == nv - 1 else 0.35
                # Upper-voice spacing > 1 octave (VL-8)
                if vj == vi + 1 and vj < nv - 1 and abs(mi - mj) > 12:
                    rule_pen += 0.35
                # Harsh semitone / M7 clash (ignore pinned pedal bass)
                if not (is_ped and vj == nv - 1):
                    if abs(mi - mj) % 12 in (1, 11):
                        rule_pen += 0.55

        # Beat-to-beat voice-leading checks against b - 1
        if b > 0:
            prev_ps = [int(midi[b - 1, v]) for v in range(nv)]
            prev2_ps = [int(midi[b - 2, v]) for v in range(nv)] if b >= 2 else [-1] * nv

            # Parallel 5ths/8ves, hidden 5ths, consecutive-beat 5ths
            for v1 in range(nv):
                m1, p1 = ps[v1], prev_ps[v1]
                if m1 < 0 or p1 < 0:
                    continue
                for v2 in range(v1 + 1, nv):
                    m2, p2 = ps[v2], prev_ps[v2]
                    if m2 < 0 or p2 < 0:
                        continue
                    ic_prev = abs(p1 - p2) % 12
                    ic_cur = abs(m1 - m2) % 12
                    d1, d2 = m1 - p1, m2 - p2
                    if d1 != 0 and d2 != 0:
                        if ic_prev in (0, 7) and ic_cur == ic_prev:
                            # Parallel 8ve/5th
                            rule_pen += 1.0
                        elif ic_cur == 7 and ic_prev != 7 and np.sign(d1) == np.sign(d2):
                            # Hidden 5th (heavier in outer voices with top leap)
                            if v1 == 0 and v2 == nv - 1 and abs(d1) > 2:
                                rule_pen += 0.9
                            else:
                                rule_pen += 0.35
                        elif ic_cur == 0 and ic_prev != 0 and v1 == 0 and v2 == nv - 1 and np.sign(d1) == np.sign(d2) and abs(d1) > 2:
                            rule_pen += 0.9
                    if ic_prev == 7 and ic_cur == 7 and (d1 != 0 or d2 != 0):
                        beat5_cnt += 1

            # Per-voice melodic rules & directional flow
            for v in range(nv):
                mv, pv = ps[v], prev_ps[v]
                if mv < 0 or pv < 0:
                    continue
                is_free = (forced_mask is None) or (not bool(forced_mask[b, v]))
                d = mv - pv
                da = abs(d)
                if is_free:
                    if da > 12 or da == 11:
                        rule_pen += 0.9
                    elif v < nv - 1:
                        # Upper-voice leap discipline: curb sudden 5th/6th/octave jumps!
                        if da >= 10:
                            rule_pen += 0.55
                        elif da >= 7:
                            rule_pen += 0.25
                    if minor and da == 3 and ((pv - kt) % 12, (mv - kt) % 12) in ((8, 11), (11, 8)):
                        rule_pen += 0.8
                    if prev2_ps[v] >= 0 and abs(pv - prev2_ps[v]) > 2 and da > 2:
                        d0 = pv - prev2_ps[v]
                        if np.sign(d) == np.sign(d0):
                            span = abs(d0 + d)
                            if span > 12 or (span % 12) in (1, 2, 6, 10, 11):
                                rule_pen += 0.45
                if d != 0:
                    mel_iv += 1
                    if da <= 2:
                        mel_step += 1
                    if prev2_ps[v] >= 0 and abs(pv - prev2_ps[v]) >= 5:
                        leap_rec_tot += 1
                        if da <= 2 and np.sign(d) == -np.sign(pv - prev2_ps[v]):
                            leap_rec_ok += 1

            # Bass motion smoothness
            if ps[nv - 1] >= 0 and prev_ps[nv - 1] >= 0 and not is_ped:
                db = (ps[nv - 1] - prev_ps[nv - 1]) % 12
                if db != 0:
                    bass_moves += 1
                    if db in (5, 7):
                        bass_45 += 1
                    elif db in (1, 2, 10, 11):
                        bass_step += 1

            # Outer-voice contrary / oblique motion
            if ps[0] >= 0 and prev_ps[0] >= 0 and ps[nv - 1] >= 0 and prev_ps[nv - 1] >= 0:
                ds, db_s = ps[0] - prev_ps[0], ps[nv - 1] - prev_ps[nv - 1]
                if ds != 0 or db_s != 0:
                    outer_moves += 1
                    if ds * db_s <= 0:  # contrary or oblique
                        outer_contrary += 1

            # Prepared suspension resolved down by step (attr==4 on b-1 -> step down on b)
            for v in range(nv - 1):
                if int(skel_attr[b - 1, v]) == 4 and prev_ps[v] >= 0 and ps[v] >= 0:
                    if 1 <= (prev_ps[v] - ps[v]) <= 2:
                        susp_good += 1

        # --- 2. Harmony, planned chord, & tritone realization ---
        ch_pcs, tr_pcs = _chord_pcs_of(int(chord_b[b]), tonic) if chord_b is not None else (None, None)
        if ch_pcs is not None:
            for v, m in live:
                if forced_mask is not None and bool(forced_mask[b, v]):
                    continue
                free_notes += 1
                in_ch = (m % 12) in ch_pcs
                # Also credit genuine prepared suspension resolving into triad
                is_susp = (int(skel_attr[b, v]) in (3, 4) and tr_pcs is not None
                           and (((m - 1) % 12) in tr_pcs or ((m - 2) % 12) in tr_pcs))
                if in_ch or is_susp:
                    chord_hits += 1
            if len(live) >= 3 and any((a - c) % 12 == 6 for a in ch_pcs for c in ch_pcs):
                tri_planned += 1
                pcs_now = {m % 12 for _, m in live}
                if any((a - c) % 12 == 6 for a in pcs_now for c in pcs_now):
                    tri_voiced += 1
        if bass_b is not None and int(bass_b[b]) >= 2 and not is_ped and live:
            bass_planned += 1
            low_m = min(m for _, m in live)
            if (low_m % 12) == (tonic + int(bass_b[b]) - 2) % 12:
                bass_hits += 1

        # --- 5. Beat-level activity balance (attr in {2,4,6} = active; {1,3,5} = sustain) ---
        if len(live) >= 3:
            act_beats += 1
            n_act = sum(1 for v, _ in live if int(skel_attr[b, v]) in (2, 4, 6))
            if 1 <= n_act <= 2:
                good_act_beats += 1

    # Normalize each component into roughly [-1.5, +1.0]
    r_rules = max(-2.5, 1.0 - (rule_pen / nb) * 1.4)
    ch_rate = chord_hits / max(1, free_notes)
    tri_rate = (tri_voiced / tri_planned) if tri_planned > 0 else 0.5
    bs_rate = (bass_hits / bass_planned) if bass_planned > 0 else 0.5
    r_harmony = (ch_rate - 0.7) * 2.0 + (tri_rate - 0.35) * 1.1 + (bs_rate - 0.5) * 0.5
    r_beat5 = max(-1.5, 0.4 - (beat5_cnt / nb) * 2.5)

    # Short-window stagnation, zero-shift periodic loops, 2-bar box trapping, & 1-beat rest-holes
    sk_stag_pen = 0.0
    sk_runs_sum = 0
    sk_runs_cnt = 0
    for v in range(nv):
        vp = [int(midi[b, v]) for b in range(max(0, b0 - 1), b1) if midi[b, v] >= 0]
        is_ped_v = (v == nv - 1) and (pedal_b is not None) and bool((pedal_b[b0:b1] == 2).any())
        if len(vp) >= 3:
            aaa, abab, ababa = _short_window_stagnation(vp)
            sk_stag_pen += 0.25 * aaa + 0.65 * abab + 0.90 * ababa
            if not is_ped_v:
                sk_stag_pen += 0.45 * _zero_shift_periodic_loops(vp, max_lag=8)
                # Penalize 2-bar beat-level pitch-box trapping (static range <= 3st or 0 center drift)
                if len(vp) >= 6:
                    mid = len(vp) // 2
                    rng_vp = max(vp) - min(vp)
                    drift_vp = abs(float(np.mean(vp[mid:])) - float(np.mean(vp[:mid])))
                    if rng_vp <= 3:
                        sk_stag_pen += 0.65
                    elif drift_vp < 0.8 and len(set(vp)) <= 3:
                        sk_stag_pen += 0.55
            v_ivs = [b_p - a_p for a_p, b_p in zip(vp, vp[1:]) if b_p != a_p]
            if v_ivs:
                run = 1
                for a_i, b_i in zip(v_ivs, v_ivs[1:]):
                    if np.sign(a_i) == np.sign(b_i):
                        run += 1
                    else:
                        sk_runs_sum += run
                        sk_runs_cnt += 1
                        run = 1
                sk_runs_sum += run
                sk_runs_cnt += 1
        # Penalize isolated 1-beat REST holes (NOTE -> REST -> NOTE) and A -> REST -> A!
        for b in range(max(2, b0), b1):
            if midi[b, v] >= 0 and midi[b - 1, v] < 0 and midi[b - 2, v] >= 0:
                sk_stag_pen += 0.55 if midi[b - 2, v] == midi[b, v] else 0.40
    sk_stag_pen = min(2.0, sk_stag_pen / nb * 2.0)

    # Directional flow: smooth bass (~23% 4th/5th), contrary outer, singing stepwise (~74%),
    # directional phrase runs (~1.95), leap recovery, minus stagnation/rest-hole penalty!
    step_r = mel_step / max(1, mel_iv)
    step_score = 1.0 - 3.0 * abs(step_r - 0.74)
    sk_mean_run = sk_runs_sum / max(1, sk_runs_cnt) if sk_runs_cnt > 0 else 1.5
    run_score = max(-1.0, 1.0 - 1.2 * abs(sk_mean_run - 1.95))
    contrary_r = outer_contrary / max(1, outer_moves)
    b45_r = bass_45 / max(1, bass_moves) if bass_moves > 0 else 0.23
    bstep_r = bass_step / max(1, bass_moves) if bass_moves > 0 else 0.55
    bass_flow = (0.5 - 2.0 * abs(b45_r - 0.23)) + 0.5 * bstep_r
    rec_r = (leap_rec_ok / leap_rec_tot) if leap_rec_tot > 0 else 0.7
    r_flow = (0.28 * step_score + 0.22 * run_score + 0.22 * (contrary_r - 0.5) * 2.0
              + 0.18 * bass_flow + 0.10 * (rec_r - 0.5) * 2.0 - sk_stag_pen)

    act_r = (good_act_beats / act_beats) if act_beats > 0 else 0.7
    r_activity = (act_r - 0.5) * 1.5 + min(0.4, 0.15 * susp_good)

    comps = {
        "rules": float(r_rules),
        "harmony": float(r_harmony),
        "beat5": float(r_beat5),
        "flow": float(r_flow),
        "activity": float(r_activity),
    }
    if extra_fn is not None:
        extra = extra_fn(skel_tok, skel_attr, b0, b1)
        comps.update(extra)

    total = sum(w.get(k, 1.0) * v for k, v in comps.items())
    return float(total), comps


# --------------------------------------------------------------------------- #
# Stage 3: 16th-Note Diminution Reward                                        #
# --------------------------------------------------------------------------- #

DEFAULT_DIM_WEIGHTS = {
    "rules": 2.0,
    "rhythm": 1.3,
    "motif_timing": 0.5,
    "texture": 0.9,
    "flow": 1.0,
    "skel": 1.0,
    "seventh_res": 0.6,
}


def _vertical_seventh_pcs(pcs: set[int]) -> tuple[set[int], bool]:
    """Return ``(seventh_pcs, is_dom7)`` from a 3- or 4-note pitch-class set."""
    out: set[int] = set()
    is_dom = False
    for r in pcs:
        for tones in ((0, 4, 7, 10), (0, 3, 6, 10), (0, 3, 7, 10), (0, 4, 7, 11)):
            if {(r + t) % 12 for t in tones} == pcs:
                out.add((r + tones[3]) % 12)
                if tones == (0, 4, 7, 10):
                    is_dom = True
    return out, is_dom


def classify_seventh_resolutions(
    grid: np.ndarray,
    snd: np.ndarray,
    a: int,
    b: int,
    starts_b: np.ndarray,
    beat_steps: int,
    tonic: int,
    *,
    chords_b: np.ndarray | None = None,
    plan_chord_s: list[set[int] | None] | None = None,
    plan_sev_s: list[set[int] | None] | None = None,
    plan_dom7_s: list[bool] | None = None,
    forced_mask: np.ndarray | None = None,
    pedals: np.ndarray | None = None,
) -> list[tuple[int, int, str, bool, int]]:
    """Classify every free chordal-7th sounding on a beat in ``[a, b)``.

    Recognizes all five authentic Baroque resolution modes before flagging a
    truly unresolved 7th:
      - ``"direct_down"``:     next note in same voice steps down -1/-2 st
      - ``"orn_or_arp_down"``: arpeggiated / ornamental motion within the chord
                               that still lands on m-1 or m-2 by chord change
      - ``"common_tone"``:     pitch m stays sounding as a consonant tone of the next chord
      - ``"passing_up"``:      approached from below by step and steps up +1/+2
      - ``"transferred"``:     another voice takes the resolution pitch class (m-1 or m-2)
      - ``"unresolved"``:      none of the above (true Baroque resolution failure)

    Returns ``(beat_step, voice, category, is_dom7, res_step)`` tuples.
    """
    T, nv = grid.shape
    rest = STOI["REST"]
    out: list[tuple[int, int, str, bool, int]] = []
    if len(starts_b) == 0:
        return out
    b_indices = np.flatnonzero((starts_b >= a) & (starts_b < b))
    if len(b_indices) == 0:
        return out

    def _chord_info_at(bi_idx: int, step_t: int):
        if plan_sev_s is not None and 0 <= step_t < len(plan_sev_s):
            sev = plan_sev_s[step_t]
            cp = plan_chord_s[step_t] if (plan_chord_s is not None and step_t < len(plan_chord_s)) else None
            is_d = bool(plan_dom7_s[step_t]) if (plan_dom7_s is not None and step_t < len(plan_dom7_s)) else False
            return cp, (set(sev) if sev else set()), is_d
        if chords_b is not None and 0 <= bi_idx < len(chords_b) and int(chords_b[bi_idx]) >= 2:
            cc = int(chords_b[bi_idx])
            qi, rr = (cc - 2) // 12, (cc - 2) % 12
            if qi < len(QUAL_NAMES):
                qn = QUAL_NAMES[qi]
                ivs = QUALS[qn]
                cp = {(tonic + rr + iv) % 12 for iv in ivs}
                tp = {(tonic + rr + iv) % 12 for iv in ivs[:3]}
                sev = (cp - tp) if (len(cp) >= 4 and len(tp) == 3) else set()
                return cp, sev, (qn == "dom7")
        return None, set(), False

    for bi in b_indices:
        sb = int(starts_b[bi])
        if sb >= T - 1:
            continue
        if pedals is not None and bi < len(pedals) and int(pedals[bi]) == 2:
            continue
        cp, sev, is_dom = _chord_info_at(int(bi), sb)
        if not sev:
            pcs_v = {int(snd[sb, v]) % 12 for v in range(nv) if snd[sb, v] >= 0}
            if len(pcs_v) >= 3:
                sev, is_dom = _vertical_seventh_pcs(pcs_v)
        if not sev:
            continue

        # Find resolution beat (next beat where planned chord changes, else next beat)
        bi_res = int(bi) + 1
        if chords_b is not None and bi < len(chords_b):
            c0 = int(chords_b[bi])
            while bi_res < len(starts_b) and bi_res < len(chords_b) and int(chords_b[bi_res]) == c0 and (bi_res - int(bi)) < 2:
                bi_res += 1
        elif plan_chord_s is not None and cp is not None:
            while bi_res < len(starts_b) and int(starts_b[bi_res]) < T and plan_chord_s[int(starts_b[bi_res])] == cp and (bi_res - int(bi)) < 2:
                bi_res += 1
        t_res = int(starts_b[bi_res]) if bi_res < len(starts_b) else min(T - 1, sb + beat_steps)
        if t_res >= T or t_res >= b:
            # Resolution lies beyond the evaluated window — don't falsely penalize!
            continue
        cp_next, _, _ = _chord_info_at(bi_res, t_res)

        for v in range(nv):
            m = int(snd[sb, v])
            if m < 0 or (m % 12) not in sev:
                continue
            if forced_mask is not None and bool(forced_mask[sb, v]):
                continue
            res_pcs = {(m - 1) % 12, (m - 2) % 12}

            # Collect subsequent attacks in voice v through t_res (+ half beat for delayed/ornamental)
            nxt_pitches: list[tuple[int, int]] = []
            for k in range(sb + 1, min(b, t_res + max(2, beat_steps // 2) + 1)):
                tk = int(grid[k, v])
                if tk == rest:
                    break
                if NOTE0 <= tk < NOTE0 + N_NOTES:
                    nxt_pitches.append((k, MIDI_LO + tk - NOTE0))
            snd_at_res = int(snd[t_res, v])

            # Check prior pitch for genuine ascending passing-up approach
            prev_m = -1
            for k in range(sb - 1, max(-1, sb - 2 * beat_steps), -1):
                tk = int(grid[k, v])
                if tk == rest:
                    break
                if NOTE0 <= tk < NOTE0 + N_NOTES:
                    pm_k = MIDI_LO + tk - NOTE0
                    if pm_k != m:
                        prev_m = pm_k
                        break

            # 1. Direct downward step (-1 or -2 st)
            if nxt_pitches and -2 <= (nxt_pitches[0][1] - m) <= -1:
                cat = "direct_down"
            # 2. Ornamental / arpeggiated downward resolution (lands on m-1 or m-2 by chord change)
            elif (-2 <= (snd_at_res - m) <= -1) or any(-2 <= (pm - m) <= -1 for _, pm in nxt_pitches):
                cat = "orn_or_arp_down"
            # 3. Common tone (stays on m as a consonant tone of the resolution chord)
            elif snd_at_res == m and (cp_next is None or (m % 12) in cp_next):
                cat = "common_tone"
            # 4. Passing upward (e.g. V4/3 -> I6: approached by step from below or smooth +1/+2 into chord)
            elif (
                (prev_m >= 0 and 1 <= (m - prev_m) <= 2)
                and ((nxt_pitches and 1 <= (nxt_pitches[0][1] - m) <= 2) or (1 <= (snd_at_res - m) <= 2))
                and (cp_next is None or (snd_at_res % 12) in cp_next)
            ):
                cat = "passing_up"
            # 5. Transferred resolution (another voice takes (m-1)%12 or (m-2)%12 at t_res)
            elif any(w != v and snd[t_res, w] >= 0 and (int(snd[t_res, w]) % 12) in res_pcs for w in range(nv)):
                cat = "transferred"
            else:
                cat = "unresolved"

            out.append((sb, v, cat, is_dom, t_res))
    return out


def discounted_failure_costs(events: np.ndarray, order: list[int], beat_steps: int) -> np.ndarray:
    """Return peak discounted future cost at each decision in emission order.

    events uses canonical voice columns. The half-life is one musical beat
    regardless of meter or voice count. Interleaved skeleton tokens take no time.
    """
    costs = events[:, order].flatten()
    discount = 0.5 ** (1 / (beat_steps * len(order)))
    for j in range(len(costs) - 2, -1, -1):
        costs[j] = max(costs[j], discount * costs[j + 1])
    return costs


def score_diminution_rollout(
    grid: np.ndarray,
    s0: int,
    s1: int,
    *,
    meter: tuple[int, int],
    tonic: int,
    mode: str,
    bar_steps: int,
    beat_steps: int,
    keys: list[tuple[int, bool]],
    skel_tok: np.ndarray,
    starts_b: np.ndarray,
    forced_mask: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
    extra_fn=None,
    chords=None,
    pedals=None,
    failure_events=None,
    last_voice=None,
    motif_prefix=None,
) -> tuple[float, dict[str, float]]:
    """Score rolled-out 16th-note window [s0, s1) stitched onto context [0, s0)."""
    w = weights or DEFAULT_DIM_WEIGHTS
    nv = grid.shape[1]
    n_bars = max(0.5, (s1 - s0) / max(1, bar_steps))
    seg = grid[:s1]
    keys_seg = keys[:s1]

    # --- 1. Exact bach_rules.check on the rolled-out region [s0, s1) ---
    hits = check(seg, meter=meter, tonic=tonic, mode=mode, keys=keys_seg,
                 start=s0, fixed=forced_mask)
    if failure_events is not None:
        # Vertical faults are observable once the row is voiced. Melodic faults
        # are observable as soon as that voice emits the offending attack.
        melodic = {"aug2", "range", "leap_big", "leap_maj7"}
        for rule, step, voice in hits:
            if rule not in FORBIDDEN:
                continue
            pinned = forced_mask is not None and forced_mask[step, voice]
            if rule in melodic:
                if pinned and rule == "range":
                    continue  # The plan specifies an out-of-range pitch.
                # For a forbidden leap into a pinned attack the legal action
                # set is empty. check(fixed=...) excludes fixed-to-fixed leaps.
                severity = 2.0 if pinned else 1.0
                slot = voice
            else:
                severity = 1.0
                slot = last_voice
            failure_events[step, slot] = max(failure_events[step, slot], severity)
    if forced_mask is not None:
        hits = [(r, s, v) for r, s, v in hits
                if not (0 <= v < nv and 0 <= s < len(forced_mask) and forced_mask[s, v])]

    forb_cnt = sum(1 for r, _, _ in hits if r in FORBIDDEN)
    sdiss_cnt = sum(1 for r, _, _ in hits if r == "strong_diss")
    xrel_cnt = sum(1 for r, _, _ in hits if r == "cross_rel")
    lsd_cnt = sum(1 for r, _, _ in hits if r == "leap_same_dir")
    space_cnt = sum(1 for r, _, _ in hits if r == "spacing")

    snd, att = sounding(seg)

    # Beat semitones, consecutive-beat 5ths, silent/solo beats, skeleton adherence, tritone survival
    beat_semi = 0
    beat5 = 0
    solo_beats = 0
    skel_tot = 0
    skel_hit = 0
    tri_skel = 0
    tri_gen = 0
    harmony_reward = 0.0
    chord_beats = 0
    tot_beats = 0
    ook_cnt = 0
    free_att = 0

    b_indices = np.flatnonzero((starts_b >= s0) & (starts_b < s1))
    prev_beat_ps = None
    if len(b_indices) > 0 and b_indices[0] > 0:
        ps_prev_s = int(starts_b[b_indices[0] - 1])
        prev_beat_ps = [int(snd[ps_prev_s, v]) for v in range(nv)]

    # Activity distribution (0/1/2/3+ active voices per beat, matching activity.py!)
    act_hist = [0, 0, 0, 0]
    act_3v_beats = 0

    for bi in b_indices:
        sb = int(starts_b[bi])
        se = min(s1, sb + beat_steps)
        tot_beats += 1
        ps = [int(snd[sb, v]) for v in range(nv)]
        pcs = chord_pcs(chords[bi], tonic) if chords is not None else None
        if failure_events is not None and pcs and ps[-1] >= 0 and ps[-1] % 12 not in pcs:
            if (pedals is None or pedals[bi] != 2) and not (forced_mask is not None and forced_mask[sb, -1]):
                # A new off-chord bass attack is immediately detectable. A tie
                # remains admissible until its first following attack/rest or beat end.
                if grid[sb, -1] != STOI["HOLD"]:
                    failure_events[sb, -1] = max(1.0, failure_events[sb, -1])
                elif not resolves_down(seg, snd, sb, se, nv - 1, pcs):
                    decision = next((t for t in range(sb + 1, se) if grid[t, -1] != STOI["HOLD"]), se - 1)
                    failure_events[decision, -1] = max(1.0, failure_events[decision, -1])
        if pcs and (pedals is None or pedals[bi] != 2):
            chord_beats += 1
            if ps[-1] >= 0:
                good_bass = ps[-1] % 12 in pcs or resolves_down(seg, snd, sb, se, nv - 1, pcs)
                harmony_reward += 1.0 if good_bass else -2.0
            harmony_reward += 0.5 * sum(
                resolves_down(seg, snd, sb, se, v, pcs) for v in range(nv - 1)
                if ps[v] >= 0 and ps[v] % 12 not in pcs
                and (forced_mask is None or not forced_mask[sb, v])
            )
        live = [x for x in ps if x >= 0]
        if len(live) < min(2, nv):
            solo_beats += 1
        if len(live) >= 2:
            if any(abs(live[i] - live[j]) % 12 in (1, 11)
                   for i in range(len(live)) for j in range(i + 1, len(live))):
                beat_semi += 1
        if prev_beat_ps is not None:
            for v1 in range(nv):
                if ps[v1] < 0 or prev_beat_ps[v1] < 0:
                    continue
                for v2 in range(v1 + 1, nv):
                    if ps[v2] < 0 or prev_beat_ps[v2] < 0:
                        continue
                    if (abs(prev_beat_ps[v1] - prev_beat_ps[v2]) % 12 == 7
                            and abs(ps[v1] - ps[v2]) % 12 == 7
                            and (ps[v1] != prev_beat_ps[v1] or ps[v2] != prev_beat_ps[v2])):
                        beat5 += 1
        prev_beat_ps = ps

        # Skeleton match + tritone preservation
        sk_row = skel_tok[bi]
        sk_ps = [MIDI_LO + int(t) - NOTE0 for t in sk_row if NOTE0 <= t < NOTE0 + N_NOTES]
        for v in range(nv):
            if forced_mask is not None and forced_mask[sb, v]:
                continue
            st = int(sk_row[v])
            if NOTE0 <= st < NOTE0 + N_NOTES:
                skel_tot += 1
                if ps[v] == MIDI_LO + st - NOTE0:
                    skel_hit += 1
        if len(sk_ps) >= 3:
            sk_pcs = {x % 12 for x in sk_ps}
            if any((a - c) % 12 == 6 for a in sk_pcs for c in sk_pcs):
                tri_skel += 1
                g_pcs = {x % 12 for x in live}
                if len(live) >= 3 and any((a - c) % 12 == 6 for a in g_pcs for c in g_pcs):
                    tri_gen += 1

        # Activity per beat (activity.py exact definition)
        live_b = (snd[sb:se] >= 0).any(0)
        if live_b.sum() >= 3:
            act_3v_beats += 1
            k_act = int(((att[sb:se].sum(0) >= 2) & live_b).sum())
            act_hist[min(k_act, 3)] += 1

    # Count sustained harsh m2/M7 clashes lasting >= 2 consecutive 16th steps (prevents quarter-note clashes!)
    held_harsh = 0
    h_run = 0
    for s in range(s0, s1):
        ps_s = [int(snd[s, v]) for v in range(nv) if snd[s, v] >= 0]
        is_h = len(ps_s) >= 2 and any(
            abs(ps_s[i] - ps_s[j]) % 12 in (1, 11)
            for i in range(len(ps_s)) for j in range(i + 1, len(ps_s))
        )
        if is_h:
            h_run += 1
            if h_run == 2:
                held_harsh += 1
            elif h_run == 4:
                held_harsh += 2  # extra penalty for full quarter-note semitone clash!
        else:
            h_run = 0

    # Free-voice melodic & rhythmic quality (exact lines.py metrics + short-window stagnation!)
    iv_tot = 0
    iv_step = 0
    runs_sum = 0
    runs_cnt = 0
    dur_tot = 0
    dur_chg = 0
    weird_dur = 0
    fig_tot = 0
    fig_rec = 0
    rep_same = 0.0
    exit_pen = 0.0
    leap_pen = 0.0
    stag_aaa = 0
    stag_abab = 0
    stag_ababa = 0
    loop_pen_tot = 0.0
    stasis_cnt = 0
    drift_good = 0
    drift_pairs = 0

    _WEIRD_DURS = {5, 7, 9, 10, 11, 13, 14, 15}
    for v in range(nv):
        is_upper = (v < nv - 1)
        ns = []
        for s in range(s0, s1):
            t = int(seg[s, v])
            if NOTE0 <= t < NOTE0 + N_NOTES:
                ns.append([s, 1, MIDI_LO + t - NOTE0])
                if forced_mask is None or not forced_mask[s, v]:
                    free_att += 1
                    kt, mn = keys_seg[s]
                    sc = {(kt + x) % 12 for x in ((0, 2, 3, 5, 7, 8, 9, 10, 11) if mn else (0, 2, 4, 5, 7, 9, 11))}
                    if ((MIDI_LO + t - NOTE0) % 12) not in sc:
                        ook_cnt += 1
            elif t == STOI["HOLD"] and ns and ns[-1][0] + ns[-1][1] == s:
                ns[-1][1] += 1
        if forced_mask is not None:
            ns = [x for x in ns if not forced_mask[x[0], v]]
        if len(ns) < 3:
            continue
        # Short-window stagnation + zero-shift periodic loops (k=3..12, catches abcdedcb|abcdedcb!)
        vp_free = [x[2] for x in ns]
        aaa_v, abab_v, ababa_v = _short_window_stagnation(vp_free)
        stag_aaa += aaa_v
        stag_abab += abab_v
        stag_ababa += ababa_v
        loop_pen_tot += _zero_shift_periodic_loops(vp_free, max_lag=12)
        # Bar-to-bar pitch-band & center-of-mass stasis (v18b was 2.4x higher than real Bach!)
        by_bar_v: dict[int, list[int]] = {}
        for x in ns:
            by_bar_v.setdefault((x[0] - s0) // max(1, bar_steps), []).append(x[2])
        b_idxs = sorted(by_bar_v)
        for bi_a, bi_b in zip(b_idxs, b_idxs[1:]):
            if bi_b != bi_a + 1:
                continue
            pa, pb = by_bar_v[bi_a], by_bar_v[bi_b]
            if len(pa) >= 2 and len(pb) >= 2:
                drift_pairs += 1
                d_mean = abs(float(np.mean(pb)) - float(np.mean(pa)))
                if d_mean < 1.2 and abs(min(pb) - min(pa)) <= 1 and abs(max(pb) - max(pa)) <= 1:
                    stasis_cnt += 1
                elif 1.5 <= d_mean <= 6.5:
                    drift_good += 1
        # Repeated pitches, abrupt voice disappearances/Swiss-cheese holes, & awkward leaps!
        for a, b_n in zip(ns, ns[1:]):
            gap = b_n[0] - (a[0] + a[1])
            if b_n[2] == a[2] and 0 <= gap < beat_steps:
                rep_same += 1.5 if gap > 0 else 1.0
            if gap == beat_steps:
                continue
            if gap > 0:
                exit_s = a[0] + a[1]
                if gap <= 3:
                    exit_pen += 0.90  # tiny 1-3 sixteenth Swiss-cheese hole!
                elif gap <= 7:
                    exit_pen += 0.40
                if exit_s % beat_steps != 0:
                    exit_pen += 0.45  # voice disappeared mid-beat!
                if a[1] == 1:
                    exit_pen += 0.65  # voice vanished right after a 16th note!
                if gap <= 8 and abs(b_n[2] - a[2]) >= 6:
                    exit_pen += 0.45  # sudden jump across a short rest!
            else:
                iv_ab = abs(b_n[2] - a[2])
                if is_upper:
                    if iv_ab >= 10:
                        leap_pen += 0.60
                    elif iv_ab >= 7:
                        leap_pen += 0.28
                    if (a[1] == 1 or b_n[1] == 1) and iv_ab >= 5:
                        leap_pen += 0.35  # jarring leap on a 16th note!
        ivs = [b_n[2] - a[2] for a, b_n in zip(ns, ns[1:]) if b_n[0] == a[0] + a[1] and b_n[2] != a[2]]
        if ivs:
            iv_tot += len(ivs)
            iv_step += sum(1 <= abs(x) <= 2 for x in ivs)
            run = 1
            for a_i, b_i in zip(ivs, ivs[1:]):
                if np.sign(a_i) == np.sign(b_i):
                    run += 1
                else:
                    runs_sum += run
                    runs_cnt += 1
                    run = 1
            runs_sum += run
            runs_cnt += 1
        durs = [x[1] for x in ns]
        weird_dur += sum(1 for d_x in durs if d_x in _WEIRD_DURS)
        if len(durs) >= 2:
            dur_tot += len(durs) - 1
            dur_chg += sum(a != b_d for a, b_d in zip(durs, durs[1:]))
        # One-beat figure recurrence (EXCLUDE 2-pitch oscillations so A-B-A-B cannot hack fig_rec!)
        by_b: dict[int, list] = {}
        for x in ns:
            by_b.setdefault(x[0] // beat_steps, []).append(x)
        fmap = {}
        for b_k, xs in by_b.items():
            if len(xs) >= 2 and xs[0][0] % beat_steps == 0:
                if len(xs) >= 3 and len({x[2] for x in xs}) <= 2:
                    continue  # do NOT reward 2-pitch wiggle figures!
                fmap[b_k] = tuple((x[0] - b_k * beat_steps, y[2] - x[2]) for x, y in zip(xs, xs[1:]))
        b_keys = sorted(fmap)
        for b_k in b_keys:
            fig_tot += 1
            if any(fmap.get(b2) == fmap[b_k] for b2 in b_keys if b2 != b_k):
                fig_rec += 1

    # --- Combine into clean, bounded modular components ---
    # 1. Rules (heavy penalty for forbidden, held harsh m2/M7, strong_diss, spacing, beat5)
    r_pen = (
        1.5 * forb_cnt
        + 0.8 * sdiss_cnt
        + 0.25 * xrel_cnt
        + 0.20 * lsd_cnt
        + 0.18 * space_cnt
        + 0.55 * beat_semi
        + 0.85 * held_harsh
        + 0.35 * beat5
        + 0.70 * solo_beats
        + 0.30 * rep_same
    ) / n_bars
    r_rules = max(-3.0, 1.0 - r_pen)

    # 2. Rhythm consistency: target Bach's 33% rhythm-change rate & clean Baroque durations (no 5/7/9/11 sixteenths!)
    if dur_tot >= 4:
        rchg = dur_chg / dur_tot
        weird_pen = min(1.0, (0.35 * weird_dur) / n_bars)
        r_rhythm = max(-1.5, 1.0 - 3.2 * abs(rchg - 0.33) - weird_pen)
    else:
        r_rhythm = -0.5

    # 3. Texture balance: match Bach's (0:19%, 1:23%, 2:39%, 3+:18%)
    if act_3v_beats >= 2:
        p0, p1, p2, p3 = (h / act_3v_beats for h in act_hist)
        l1_err = abs(p0 - 0.19) + abs(p1 - 0.23) + abs(p2 - 0.39) + abs(p3 - 0.18)
        r_texture = max(-1.2, 1.0 - 1.6 * l1_err)
    else:
        r_texture = 0.0

    # 4. Melodic flow: stepwise (~74%), singing directional run length (~1.98), genuine figure recurrence,
    #    MINUS short-window stagnation, abrupt voice exits/holes, & awkward upper-voice leaps!
    step_r = iv_step / max(1, iv_tot)
    mean_run = runs_sum / max(1, runs_cnt) if runs_cnt > 0 else 1.5
    fig_r = fig_rec / max(1, fig_tot) if fig_tot > 0 else 0.0
    stag_pen = min(
        2.5,
        (0.40 * stag_aaa + 0.65 * stag_abab + 1.0 * stag_ababa
         + 0.45 * loop_pen_tot + 0.70 * stasis_cnt
         + 0.55 * exit_pen + 0.55 * leap_pen) / n_bars,
    )
    drift_bonus = 0.18 * (drift_good / max(1, drift_pairs)) if drift_pairs > 0 else 0.0
    r_flow = (
        0.30 * (1.0 - 3.0 * abs(step_r - 0.74))
        + 0.40 * max(-1.0, 1.0 - 1.2 * abs(mean_run - 1.98))
        + 0.24 * min(1.0, fig_r / 0.27)
        + drift_bonus
        - stag_pen
    )

    # 5. Skeleton fidelity, tritone survival, & in-key accuracy
    sk_r = skel_hit / max(1, skel_tot) if skel_tot > 0 else 0.5
    tri_r = (tri_gen / tri_skel) if tri_skel > 0 else 0.5
    ook_r = ook_cnt / max(1, free_att)
    r_skel = (sk_r - 0.45) * 1.6 + (tri_r - 0.35) * 0.9 - ook_r * 3.0

    # 6. Chordal-7th Baroque resolution quality (recognizing all 5 valid modes:
    #    direct_down, orn_or_arp_down, common_tone, passing_up, transferred — only penalizing truly unresolved!)
    sev_events = classify_seventh_resolutions(
        seg, snd, s0, s1, starts_b, beat_steps, tonic,
        chords_b=chords, forced_mask=forced_mask, pedals=pedals,
    )
    if sev_events:
        sev_score_sum = 0.0
        for _, v_s, cat_s, is_dom_s, t_res_s in sev_events:
            if cat_s == "direct_down":
                sev_score_sum += 1.0
            elif cat_s == "orn_or_arp_down":
                sev_score_sum += 0.85
            elif cat_s == "transferred":
                sev_score_sum += 0.60
            elif cat_s == "common_tone":
                sev_score_sum += 0.55
            elif cat_s == "passing_up":
                sev_score_sum += (-0.15 if is_dom_s else 0.35)
            else:  # truly unresolved
                sev_score_sum -= 2.5
                if failure_events is not None and 0 <= t_res_s < len(failure_events):
                    failure_events[t_res_s, v_s] = max(1.0, failure_events[t_res_s, v_s])
        r_sev = float(np.clip(sev_score_sum / len(sev_events), -2.5, 1.0))
    else:
        r_sev = 0.0

    comps = {
        "rules": float(r_rules),
        "rhythm": float(r_rhythm),
        "texture": float(r_texture),
        "flow": float(r_flow),
        "skel": float(r_skel),
        "harmony": harmony_reward / max(1, chord_beats),
        "seventh_res": r_sev,
    }
    if motif_prefix is None:
        history = MotifHistory(nv, bar_steps)
        history.observe(grid[:s0])
    else:
        history = motif_prefix.fork()
    comps["motif_timing"] = history.score(grid[s0:s1],
                                          None if forced_mask is None else forced_mask[s0:s1])
    if extra_fn is not None:
        comps.update(extra_fn(grid, s0, s1))

    total = sum(w.get(k, 1.0) * v for k, v in comps.items())
    return float(total), comps
