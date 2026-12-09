"""Hierarchical inference for Stage 2 (Beat Skeleton) and Stage 3 (Diminution).

Stage 2 (`generate_skeleton`):
  - Autoregressive beat-level generation in Bass-first order (Bass, Soprano, Inner).
  - Full-piece context (up to ctx=2048 beats*voices ~ 128 bars in 4 voices).
  - Minimal beat-level contrapuntal safety masks (range, no crossing, no beat
    parallel/hidden 5ths, max octave leap, final chord voicing).
  - Phrase-level multi-candidate selection (every 2 bars) rewarding:
    * clean voice-leading (low rule breaks),
    * prepared suspensions (held_act dissonant against bass),
    * directional outer-voice lines (penalizing A-B-A zig-zags),
    * dominant/tritone pull before cadences,
    * natural log-probability.

Stage 3 (`generate_diminution`):
  - Anticipatory-interleaved 16th-note generation:
        [PREFIX + SUBJ] [SKEL bar 1] [SKEL bar 2] -> [MUSIC bar 1] [SKEL bar 3] -> [MUSIC bar 2] ...
  - Supports both Stage 2 skeletons and Bach oracle skeletons.
  - Keeps only the owner's hard contrapuntal safety masks (`ParallelMask` with
    hidden5, crossing, diss_rules, melodic_rules, final_chord) — retiring the
    old competing heuristic logit patches (`spin`, `vl12`, `sustain`, `complement`).
  - Bar-level K-candidate selection balancing rule safety + skeleton faithfulness.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
import torch

from .countersubject import (cs_best_octave_shift, cs_invention_cost,
                             cs_return_cost, cs_skeleton_invention_cost,
                             cs_skeleton_return_cost, cs_source_span,
                             cs_transpose_pitch)
from .encode import (MIDI_HI, MIDI_LO, NOTE0, SEG, STOI, VOCAB, prefix_tokens)
from .labels import QUAL_NAMES, QUALS
from .motif_history import MotifHistory
from .model_diminution import CUR_FEATURES, NEXT_FEATURES, SEG_SKEL
from .rhythm_roles import plan_complementary_rhythm_roles, rrole_adherence_cost
from .rewards_hier import _zero_shift_periodic_loops, classify_seventh_resolutions
from .rules_select import bar_harmony_cost, bar_score_v2, piece_meta_v2
from .sample import (ParallelMask, _diatonic, _in_scale, chord_bias_table, key_bias_table,
                     out_of_key_table, plan_tokens)
from .skeleton import (N_ATTRS, N_NOTES, SKEL_FEATURES, bass_first_order,
                       diminution_order, piece_beat_data)
from .train_diminution import _bar_music_chunk, _bar_skel_chunk
from .train_skeleton import _beat_arrays


def _chord_pcs_of(code: int, tonic: int) -> tuple[set[int] | None, set[int] | None]:
    """(full_chord_pcs, triad_pcs) for an encoded chord code, or (None, None)."""
    if code < 2:
        return None, None
    qi, r = divmod(int(code) - 2, 12)
    qs = QUALS[QUAL_NAMES[qi]]
    full = {(tonic + r + x) % 12 for x in qs}
    triad = {(tonic + r + x) % 12 for x in qs[:3]}
    return full, triad

# Precomputed bitmask tables for Baroque beat-level harmonic consonance
# (research/bach_fugue_rules.md §0, §3.0, §3.3, §VL-12)
_TRIAD_MASKS = tuple(
    sum(1 << ((r + x) % 12) for x in QUALS[q])
    for r in range(12) for q in ("maj", "min", "dim")
)
_SEVENTH_MASKS = tuple(
    sum(1 << ((r + x) % 12) for x in QUALS[q])
    for r in range(12) for q in ("dom7", "hdim7", "dim7", "min7")
)
_IS_TRIAD_SUBSET = np.array(
    [any((m & t) == m for t in _TRIAD_MASKS) for m in range(4096)], dtype=bool
)
_IS_SEVENTH_SUBSET = np.array(
    [any((m & s) == m for s in _SEVENTH_MASKS) for m in range(4096)], dtype=bool
)
# Pitch-class mask -> True if it contains a raw semitone (m2 / M7) clash
_HAS_SEMITONE = np.array(
    [any(((m >> p) & 1) and ((m >> ((p + 1) % 12)) & 1) for p in range(12)) for m in range(4096)],
    dtype=bool,
)


def _final_chord_third_pc(final_chord: dict | None) -> int | None:
    """Return the planned third pitch class of ``final_chord`` (major/Picardy or minor)."""
    if not final_chord:
        return None
    pcs = final_chord.get("pcs")
    bass = final_chord.get("bass")
    if not pcs or not bass:
        return None
    b_pc = next(iter(bass))
    for pc in pcs:
        if (int(pc) - int(b_pc)) % 12 in (3, 4):
            return int(pc) % 12
    return None


def _cadence_beat_maps(
    p: dict, starts: np.ndarray, tonic: int
) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[int, int, str]]]:
    """Map pre-cadence dominant beat -> ``(cad_lt, cad_kt)`` and cadence resolution beat -> ``(cad_kt, cad_lt, ctype)``."""
    dom_lt_b: dict[int, tuple[int, int]] = {}
    res_b: dict[int, tuple[int, int, str]] = {}
    form = p.get("form") or {}
    cads = form.get("cadences") or []
    fc = p.get("final_chord")
    fc_from = int(fc["from"]) if fc and "from" in fc else None
    B = len(starts)
    if B == 0:
        return dom_lt_b, res_b
    for cad in cads:
        ctype = str(cad.get("type", ""))
        if ctype not in ("PAC", "DC", "final"):
            continue
        key_info = cad.get("key")
        rel_t = int(key_info[0]) if key_info else 0
        cad_kt = (int(tonic) + rel_t) % 12
        cad_lt = (cad_kt + 11) % 12
        st = int(cad.get("step", 0))
        if ctype == "final" and fc_from is not None:
            st = min(st, fc_from)
        bi_res = int(np.searchsorted(starts, st, side="left"))
        if bi_res >= B:
            bi_res = B - 1
        res_b[bi_res] = (cad_kt, cad_lt, ctype)
        if bi_res - 1 >= 0:
            dom_lt_b[bi_res - 1] = (cad_lt, cad_kt)
    return dom_lt_b, res_b


def _cadence_and_resolution_bar_cost(
    grid: np.ndarray,
    a: int,
    b: int,
    starts: np.ndarray,
    beat_steps: int,
    tonic: int,
    cad_dom_lt_s: dict[int, tuple[int, int]],
    final_chord: dict | None,
    fc_third: int | None,
    plan_chord_s: list[set[int] | None],
    plan_sev_s: list[set[int] | None],
    plan_dom7_s: list[bool],
    forced: np.ndarray | None = None,
) -> float:
    """Bar-selection cost enforcing pre-cadence leading tone, Baroque 7th resolution
    (accepting direct_down, orn/arp down, common_tone, passing_up, and transferred,
    while heavily penalizing truly unresolved 7ths), and final-chord planned third."""
    T, nv = grid.shape
    rest = STOI["REST"]
    cost = 0.0

    # Sounding pitches over [0, b) so classify_seventh_resolutions has full context
    cur = np.full(nv, -1, dtype=np.int32)
    snd_full = np.full((b, nv), -1, dtype=np.int32)
    for t in range(b):
        for v in range(nv):
            tk = int(grid[t, v])
            if tk == rest:
                cur[v] = -1
            elif NOTE0 <= tk < NOTE0 + N_NOTES:
                cur[v] = MIDI_LO + tk - NOTE0
        snd_full[t] = cur

    # 1. Pre-cadence dominant beat must contain the cadence leading tone!
    for s_dom, (cad_lt, _) in cad_dom_lt_s.items():
        if a <= s_dom < b:
            row = snd_full[s_dom]
            has_lt = any(int(m) >= 0 and (int(m) % 12) == cad_lt for m in row)
            if not has_lt:
                cost += 12.0

    # 2. Final chord must contain the planned third (at onset and at piece end)!
    if final_chord is not None and fc_third is not None:
        fc_from = int(final_chord["from"])
        for check_s in (fc_from, T - 1):
            if a <= check_s < b:
                row = snd_full[check_s]
                has_3 = any(int(m) >= 0 and (int(m) % 12) == fc_third for m in row)
                if not has_3:
                    cost += 15.0

    # 3. Chordal 7th Baroque resolution quality across [max(0, a - beat_steps), b)
    #    (looking 1 beat back catches 7ths on the previous bar's final beat resolving into bar [a, b)!)
    eval_a = max(0, a - beat_steps)
    fixed_m = (forced[:b] >= 0) if forced is not None else None
    sev_events = classify_seventh_resolutions(
        grid[:b], snd_full, eval_a, b, starts, beat_steps, tonic,
        plan_chord_s=plan_chord_s, plan_sev_s=plan_sev_s, plan_dom7_s=plan_dom7_s,
        forced_mask=fixed_m,
    )
    for _, _, cat_s, is_dom_s, _ in sev_events:
        if cat_s == "direct_down":
            cost -= 0.50
        elif cat_s == "orn_or_arp_down":
            cost -= 0.30
        elif cat_s == "transferred":
            cost -= 0.10
        elif cat_s == "common_tone":
            pass
        elif cat_s == "passing_up":
            if is_dom_s:
                cost += 0.35
        else:  # truly unresolved!
            cost += 8.0
    return cost


def _recent_fast_steps(line, forced, s, max_gap):
    """Count up to four connected stepwise intervals leading into a free choice."""
    next_onset = s
    next_pitch = None
    count = 0
    for t in range(s - 1, max(-1, s - 5 * max_gap - 1), -1):
        token = int(line[t])
        if next_onset - t > max_gap or forced[t] >= 0 or token == STOI["REST"]:
            break
        if token == STOI["HOLD"]:
            continue
        if not NOTE0 <= token < NOTE0 + N_NOTES:
            break
        if next_pitch is not None:
            if not 1 <= abs(token - next_pitch) <= 2:
                break
            count += 1
            if count == 4:
                break
        next_pitch, next_onset = token, t
    return count


def _top_p_sample(logits: torch.Tensor, temperature: float, top_p: float,
                  gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample indices from (B, V) masked logits; returns (choice, log_prob_of_choice)."""
    raw_lp = torch.log_softmax(logits, dim=-1)
    scaled = logits / max(1e-4, temperature)
    probs = torch.softmax(scaled, dim=-1)
    sp, si = probs.sort(dim=-1, descending=True)
    keep = (sp.cumsum(dim=-1) - sp) < top_p
    keep[:, 0] = True
    sp = sp * keep
    sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    idx = torch.multinomial(sp, 1, generator=gen)
    ch = si.gather(-1, idx)[:, 0]
    lp = raw_lp.gather(-1, ch.unsqueeze(-1))[:, 0]
    return ch, lp


def _phrase_skeleton_score(skel_tok: np.ndarray, skel_attr: np.ndarray,
                           b0: int, b1: int, tonic: int, key_b: np.ndarray,
                           final_bar_b0: int | None = None,
                           to_cad_b: np.ndarray | None = None,
                           chord_b: np.ndarray | None = None,
                           bass_b: np.ndarray | None = None,
                           pedal_b: np.ndarray | None = None) -> float:
    """Positive + safety score (lower is better) for a 2-bar skeleton phrase [b0, b1)."""
    nv = skel_tok.shape[1]
    cost = 0.0
    # Convert to MIDI (-1 for REST)
    w0 = max(0, b0 - 2)
    m = np.full((b1 - w0, nv), -1, dtype=np.int32)
    for bi in range(w0, b1):
        for v in range(nv):
            t = int(skel_tok[bi, v])
            if NOTE0 <= t < NOTE0 + N_NOTES:
                m[bi - w0, v] = MIDI_LO + t - NOTE0

    off = b0 - w0
    # 1. Beat-to-beat voice-leading safety + suspensions + harsh clash control + tritone pull
    for bi in range(off, len(m)):
        live = [v for v in range(nv) if m[bi, v] >= 0]
        if len(live) >= 2:
            # Check crossing, unisons, beat octaves, parallels, harsh clashes
            for idx_a in range(len(live)):
                va = live[idx_a]
                pa = m[bi, va]
                aa = int(skel_attr[w0 + bi, va])
                for idx_b in range(idx_a + 1, len(live)):
                    vb = live[idx_b]
                    pb = m[bi, vb]
                    ab = int(skel_attr[w0 + bi, vb])
                    if pa < pb:
                        cost += 20.0  # crossing
                    ic = (pa - pb) % 12
                    if pa == pb:
                        cost += 4.0   # unison on beat
                    elif ic == 0 and len(live) == 2:
                        cost += 1.5   # bare octave in 2 voices
                    # Penalize raw harsh semitone / major-7th clashes unless a prepared suspension
                    if ic in (1, 11):
                        is_susp = (aa in (3, 4)) or (ab in (3, 4))
                        cost += 0.8 if is_susp else 3.5
                    # Penalize exposed 2-voice beat dissonances unless a prepared suspension
                    if len(live) == 2 and ic in (1, 2, 5, 6, 10, 11):
                        is_susp = (aa in (3, 4)) or (ab in (3, 4))
                        if not is_susp:
                            cost += 2.0
                    # Beat-to-beat parallel 5ths/8ves or hidden 5ths
                    if bi > 0 and m[bi - 1, va] >= 0 and m[bi - 1, vb] >= 0:
                        p0a, p0b = m[bi - 1, va], m[bi - 1, vb]
                        da, db = pa - p0a, pb - p0b
                        ic0 = (p0a - p0b) % 12
                        if da != 0 and db != 0:
                            if ic in (0, 7) and ic0 == ic and (da > 0) == (db > 0):
                                cost += 15.0
                            elif ic == 7 and ic0 != 7 and (da > 0) == (db > 0):
                                cost += 3.0
            # Vertical harmonic consonance (bach_fugue_rules.md §3.0): penalize non-chord clusters
            pc_mask = 0
            for v in live:
                pc_mask |= 1 << (m[bi, v] % 12)
            has_valid_susp = False
            bass_v = live[-1]
            bass_p = m[bi, bass_v]
            for v in live[:-1]:
                a = int(skel_attr[w0 + bi, v])
                ic_b = (m[bi, v] - bass_p) % 12
                if a in (3, 4) and ic_b in (2, 5, 10):
                    if bi > 0 and m[bi - 1, v] == m[bi, v] and bi + 1 < len(m) and m[bi + 1, v] >= 0 and 1 <= m[bi, v] - m[bi + 1, v] <= 2:
                        has_valid_susp = True
            if not _IS_TRIAD_SUBSET[pc_mask]:
                if _IS_SEVENTH_SUBSET[pc_mask] and not _HAS_SEMITONE[pc_mask] and len(live) >= 3:
                    cost += 0.3  # clean functional 7th chord (V7 / vii°7 / ii7)
                elif has_valid_susp:
                    cost += 0.2  # justified by prepared & resolved suspension
                else:
                    cost += 5.5  # unclassifiable beat cluster!
            # VL-8 Spacing: keep adjacent upper voices within an octave on the beat
            for idx_a in range(len(live) - 1):
                va, vb = live[idx_a], live[idx_a + 1]
                if vb < nv - 1 and (m[bi, va] - m[bi, vb]) > 12:
                    cost += 1.0
            # Reward TRUE prepared suspensions: held across beat (attr 3/4),
            # prepared from exact same pitch on prev beat, dissonant vs bass,
            # and resolving DOWN by step (1-2 semitones) on next beat!
            for v in live[:-1]:
                a = int(skel_attr[w0 + bi, v])
                ic_b = (m[bi, v] - bass_p) % 12
                if a in (3, 4):
                    if bi > 0 and m[bi - 1, v] >= 0 and abs(m[bi, v] - m[bi - 1, v]) > 2:
                        cost += 2.5
                    elif ic_b in (2, 5, 10):  # classic mild suspensions (9-8, 4-3, 7-6)
                        if bi > 0 and m[bi - 1, v] == m[bi, v] and bi + 1 < len(m) and m[bi + 1, v] >= 0 and 1 <= m[bi, v] - m[bi + 1, v] <= 2:
                            cost -= 1.8
                        elif a == 4:
                            cost -= 0.3
                    elif ic_b in (1, 11):
                        cost += 1.5  # avoid harsh semitone suspensions on skeleton beats
            # Complementary texture & anti-homorhythm (reward staggered sustains, penalize all-attack beats)
            is_cad_b = (final_bar_b0 is not None and (w0 + bi) >= final_bar_b0) or (
                to_cad_b is not None and (w0 + bi) < len(to_cad_b) and int(to_cad_b[w0 + bi]) <= 2
            )
            n_act = sum(1 for v in live if int(skel_attr[w0 + bi, v]) in (2, 4, 6))
            n_onbeat = sum(1 for v in live if int(skel_attr[w0 + bi, v]) in (1, 2))
            n_held = sum(1 for v in live if int(skel_attr[w0 + bi, v]) in (3, 4))
            n_sust = sum(1 for v in live if int(skel_attr[w0 + bi, v]) in (1, 3))
            if n_act >= 3:
                cost += 1.4 * (n_act - 2)
            if not is_cad_b and len(live) >= 3:
                if n_onbeat >= 3:
                    cost += 2.2 * (n_onbeat - 2)
                if n_onbeat == len(live):
                    cost += 1.5
                if n_held >= 1 and 1 <= n_act <= 2:
                    cost -= 1.2
                elif n_sust >= 2 and n_act == 1:
                    cost -= 0.8
                # VL-11: avoid synchronous on-beat attacks into perfect consonances (P1/P8/P5)
                for idx_a in range(len(live)):
                    va = live[idx_a]
                    if int(skel_attr[w0 + bi, va]) not in (1, 2):
                        continue
                    for idx_b in range(idx_a + 1, len(live)):
                        vb = live[idx_b]
                        if int(skel_attr[w0 + bi, vb]) in (1, 2) and (m[bi, va] - m[bi, vb]) % 12 in (0, 7):
                            cost += 0.4
            # Stage 1.5 chord adherence: reward/require planned chord tones (except prepared suspensions)
            is_ped_bi = pedal_b is not None and (w0 + bi) < len(pedal_b) and int(pedal_b[w0 + bi]) == 2
            if chord_b is not None and not is_ped_bi and (w0 + bi) < len(chord_b):
                full_pcs, triad_pcs = _chord_pcs_of(int(chord_b[w0 + bi]), tonic)
                if full_pcs is not None:
                    for v in live:
                        pc_v = m[bi, v] % 12
                        if pc_v not in full_pcs:
                            # Allow only if it is a prepared suspension resolving down into the triad!
                            is_res_susp = (
                                int(skel_attr[w0 + bi, v]) in (3, 4)
                                and bi > 0 and m[bi - 1, v] == m[bi, v]
                                and (((m[bi, v] - 1) % 12 in triad_pcs) or ((m[bi, v] - 2) % 12 in triad_pcs))
                            )
                            if not is_res_susp:
                                cost += 4.0
                if bass_b is not None and (w0 + bi) < len(bass_b) and int(bass_b[w0 + bi]) >= 2:
                    b_want = (tonic + int(bass_b[w0 + bi]) - 2) % 12
                    if m[bi, bass_v] % 12 == b_want:
                        cost -= 0.6
            # Penalize raw out-of-key pitches
            kk = int(key_b[w0 + bi]) if (w0 + bi) < len(key_b) else 0
            if kk > 0:
                kt = (tonic + (kk - 1) // 2) % 12
                minor = bool((kk - 1) % 2)
                in_sc = {(kt + x) % 12 for x in ((0, 2, 3, 5, 7, 8, 9, 10, 11) if minor else (0, 2, 4, 5, 7, 9, 11))}
                for v in live:
                    if m[bi, v] % 12 not in in_sc:
                        cost += 2.5
            # Penalize unplanned stuck sustain (>=3 consecutive identical beats when not a pedal)
            for v in live:
                if bi >= 2 and m[bi - 1, v] == m[bi, v] and m[bi - 2, v] == m[bi, v]:
                    cost += 2.0
                if bi >= 3 and all(m[bi - k, v] == m[bi, v] for k in range(1, 4)):
                    cost += 3.5
                # Penalize same-pitch ON_BEAT re-attack (if pitch didn't move, must tie or move!)
                if bi >= 1 and m[bi - 1, v] == m[bi, v] and int(skel_attr[w0 + bi, v]) in (1, 2):
                    cost += 3.0
            # Reward dominant/tritone harmonic tension (especially approaching a cadence!)
            pcs = {m[bi, v] % 12 for v in live}
            if any((p + 6) % 12 in pcs for p in pcs):
                near_cad = to_cad_b is not None and (w0 + bi) < len(to_cad_b) and int(to_cad_b[w0 + bi]) <= 6
                cost -= 1.2 if near_cad else 0.6
        # Penalize empty texture (0 voices) or solo gaps (1 voice) after the initial exposition entry!
        if len(live) == 0:
            cost += 15.0
        elif nv >= 2 and len(live) == 1:
            cost += 7.0

    # 2. Melodic directionality, stepwise smoothness, Bach ML-1/ML-2/ML-3, & no choppy 1-2 beat rests
    for v in range(nv):
        # Penalize choppy 1-2 beat rest gaps sandwiched between sounding notes
        rest_run = 0
        had_sound = any(m[bi, v] >= 0 for bi in range(0, off))
        for bi in range(off, len(m)):
            if m[bi, v] < 0:
                rest_run += 1
            else:
                if had_sound and 1 <= rest_run <= 2:
                    cost += 2.5
                rest_run = 0
                had_sound = True
        pitches = [m[bi, v] for bi in range(len(m)) if m[bi, v] >= 0]
        is_ped_v_ph = (v == nv - 1) and (pedal_b is not None) and bool((pedal_b[w0:b1] == 2).any())
        if len(pitches) >= 3:
            if v in ({0, nv - 1} if nv >= 2 else {0}):
                # Penalize A-B-A zig-zag oscillation in outer voices
                for j in range(len(pitches) - 2):
                    if pitches[j] == pitches[j + 2] and pitches[j] != pitches[j + 1]:
                        cost += 1.2
                # Reward smooth unidirectional motion (2+ steps same direction)
                for j in range(len(pitches) - 2):
                    d1 = pitches[j + 1] - pitches[j]
                    d2 = pitches[j + 2] - pitches[j + 1]
                    if d1 != 0 and d2 != 0 and (d1 > 0) == (d2 > 0) and abs(d1) <= 4 and abs(d2) <= 4:
                        cost -= 0.5
            # Penalize A-B-A-B beat-level ping-pong & 2-bar pitch-box trapping in ALL non-pedal voices!
            if not is_ped_v_ph:
                for j in range(len(pitches) - 3):
                    if pitches[j] == pitches[j + 2] and pitches[j + 1] == pitches[j + 3] and pitches[j] != pitches[j + 1]:
                        cost += 3.2
                cost += 1.8 * _zero_shift_periodic_loops(pitches, max_lag=6)
                if len(pitches) >= 4 and (max(pitches) - min(pitches)) <= 3:
                    cost += 2.2
        # Stepwise smoothness + Bach ML-1/ML-2/ML-3 across beat transitions
        is_bass_v = (v == nv - 1 and nv >= 2)
        for bi in range(max(1, off), len(m)):
            if m[bi, v] >= 0 and m[bi - 1, v] >= 0:
                d = int(m[bi, v] - m[bi - 1, v])
                gap = abs(d)
                if 1 <= gap <= 2:
                    cost -= 0.35
                elif gap > 12:
                    cost += 12.0
                elif gap in (6, 10, 11):
                    cost += 3.0
                elif gap in (8, 9, 12):
                    cost += 1.0 if is_bass_v else 1.5
                # Bach ML-2 (step back after leap >= 5) & ML-3 (two leaps same direction)
                if bi >= 2 and m[bi - 2, v] >= 0:
                    d0 = int(m[bi - 1, v] - m[bi - 2, v])
                    if abs(d0) >= 5:
                        if not (1 <= gap <= 2 and (d > 0) != (d0 > 0)):
                            cost += 1.5
                    if abs(d0) > 2 and gap > 2 and (d > 0) == (d0 > 0):
                        cost += 2.5

    return cost


@torch.no_grad()
def generate_skeleton(
    model,
    p: dict,
    prompt_beats: int,
    n_samples: int = 1,
    dev: str = "cuda",
    temperature: float = 0.85,
    top_p: float = 0.92,
    guidance: float = 1.25,
    key_bias: float = 0.5,
    phrase_select: int = 8,
    select_lambda: float = 0.15,
    seed: int = 0,
    bd: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate beat-level skeleton (skel_tok, skel_attr) of shape (n_samples, n_beats, nv).

    `prompt_beats`: beats copied from `p["grid"]` (the opening subject entry).
    """
    bd = bd or piece_beat_data(p)
    B, nv = bd["n_beats"], int(p["nv"])
    order = bass_first_order(nv)
    inv_order = [order.index(v) for v in range(nv)]
    K = max(1, int(phrase_select))
    n_out = n_samples
    n_tot = n_out * K
    rest = STOI["REST"]

    # Build prefix + beat feature arrays (conditional and unconditional for CFG)
    tonic = int(p["tonic"])
    use_plan = bool(p.get("has_plan"))
    pre = prefix_tokens(p, tonic, use_plan)
    pre_seg = [SEG["prefix"]] * len(pre)
    if use_plan and bd["subject_b"] is not None:
        subj = [int(t) for t in bd["subject_b"]]
        pre += [STOI["SUBJ"]] + subj + [STOI["/SUBJ"]]
        pre_seg += [SEG["subject"]] * (len(subj) + 2)
    pre += [STOI["<SEP>"]]
    pre_seg += [SEG["prefix"]]
    pre_len = len(pre)

    gt_tok, gt_attr, f_cond = _beat_arrays(p, bd, plan=True, local_key=True)
    use_cfg = guidance > 1.0 + 1e-6
    if use_cfg:
        pre_u = prefix_tokens(p, tonic, False) + [STOI["<SEP>"]]
        pre_u_len = len(pre_u)
        _, _, f_unc = _beat_arrays(p, bd, plan=False, local_key=False)
        feats_u_full = {}
        for k in SKEL_FEATURES:
            pf = np.zeros(pre_u_len, dtype=np.int64)
            if k == "seg":
                pf[:] = SEG["prefix"]
            feats_u_full[k] = torch.tensor(np.concatenate([pf, f_unc[k]]), device=dev)

    feats_full = {}
    for k in SKEL_FEATURES:
        pf = np.zeros(pre_len, dtype=np.int64)
        if k == "seg":
            pf[:] = pre_seg
        feats_full[k] = torch.tensor(np.concatenate([pf, f_cond[k]]), device=dev)

    # Pinned tokens at beat resolution: entries, pedals, and silent pre-entry voices
    forced_tok = np.full((B, nv), -1, dtype=np.int64)
    forced_attr = np.full((B, nv), -1, dtype=np.int64)
    for b in range(B):
        for v in range(nv):
            if bd["pnote_b"][b, v] >= 2:
                forced_tok[b, v] = NOTE0 + int(bd["pnote_b"][b, v]) - 2
                forced_attr[b, v] = int(bd["pattr_b"][b, v])
    # Exposition silence before a voice's first entry
    first_in: dict[int, int] = {}
    first_in_end: dict[int, int] = {}
    if p.get("form") and p["form"].get("entries"):
        S_exp = int(p["form"].get("subject_steps", 0))
        for e in p["form"]["entries"]:
            v = int(e["voice"])
            st_e = int(e["start"])
            if v not in first_in or st_e < first_in[v]:
                first_in[v] = st_e
                first_in_end[v] = st_e + S_exp
        for v, s_in in first_in.items():
            for b in range(B):
                if int(bd["ends"][b]) <= s_in and forced_tok[b, v] < 0:
                    forced_tok[b, v] = rest
                    forced_attr[b, v] = 0
    if p.get("active") is not None:
        # Respect explicit planned rest bars (e.g. rest_voice before an entry)
        for b in range(B):
            for v in range(nv):
                if bd["active_b"][b, v] == 1 and forced_tok[b, v] < 0:
                    forced_tok[b, v] = rest
                    forced_attr[b, v] = 0

    # Key bias & strict out-of-key penalty per beat + Stage 1.5 planned chord/bass tables
    kb_beat = None
    scale_pcs_b = [None] * B
    if "key" in bd["feats_b"]:
        kb_beat = np.zeros((B, N_NOTES), dtype=np.float32)
        cands_pc = (MIDI_LO + np.arange(N_NOTES)) % 12
        for b in range(B):
            kk = int(bd["feats_b"]["key"][b])
            if kk > 0:
                kt = (tonic + (kk - 1) // 2) % 12
                minor = bool((kk - 1) % 2)
                sc = {(kt + x) % 12 for x in ((0, 2, 3, 5, 7, 8, 9, 10, 11) if minor else (0, 2, 4, 5, 7, 9, 11))}
                scale_pcs_b[b] = sc
                in_sc_arr = np.isin(cands_pc, list(sc))
                kb_beat[b] = np.where(in_sc_arr, key_bias, -3.0)
        kb_beat = torch.tensor(kb_beat, device=dev)

    plan_chord_b = [None] * B
    plan_triad_b = [None] * B
    plan_sev_b = [None] * B
    plan_bass_b = [None] * B
    if "chord" in bd["feats_b"]:
        for b in range(B):
            fp, tp = _chord_pcs_of(int(bd["feats_b"]["chord"][b]), tonic)
            plan_chord_b[b] = fp
            plan_triad_b[b] = tp
            if fp is not None and tp is not None and len(fp) >= 4 and len(tp) == 3:
                plan_sev_b[b] = fp - tp
            bc = int(bd["feats_b"]["bass"][b]) if "bass" in bd["feats_b"] else 0
            if bc >= 2:
                plan_bass_b[b] = (tonic + bc - 2) % 12

    final_chord = p.get("final_chord")
    fc_third_s2 = _final_chord_third_pc(final_chord)
    cad_dom_lt_b, cad_res_b = _cadence_beat_maps(p, bd["starts"], tonic)
    final_bar_b0 = None
    if final_chord is not None:
        fc_from = int(final_chord["from"])
        hits = np.flatnonzero(bd["starts"] >= fc_from)
        if len(hits):
            final_bar_b0 = int(hits[0])

    # Token & attr buffers in Bass-first order
    toks = np.full((n_tot, pre_len + B * nv), STOI["<PAD>"], dtype=np.int64)
    attrs = np.zeros((n_tot, pre_len + B * nv), dtype=np.int64)
    toks[:, :pre_len] = pre
    toks[:, pre_len:pre_len + prompt_beats * nv] = gt_tok[:prompt_beats * nv]
    attrs[:, pre_len:pre_len + prompt_beats * nv] = gt_attr[:prompt_beats * nv]

    if use_cfg:
        toks_u = np.full((n_tot, pre_u_len + B * nv), STOI["<PAD>"], dtype=np.int64)
        attrs_u = np.zeros((n_tot, pre_u_len + B * nv), dtype=np.int64)
        toks_u[:, :pre_u_len] = pre_u

    ctx = model.ctx
    room_beats = (ctx - pre_len) // nv
    mem = getattr(model, "mem", 0.0)
    mem_beats = int(mem * room_beats) if mem else 0

    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    lp_phrase = np.zeros(n_tot, dtype=np.float64)
    cands_midi = MIDI_LO + np.arange(N_NOTES)

    # Bar boundaries for 2-bar phrase selection
    bar_ends = {b1 - 1 for _, b1 in bd["bar_beats"]}
    bar_start_of = {}
    for bi_idx, (b0_, b1_) in enumerate(bd["bar_beats"]):
        for bb in range(b0_, b1_):
            bar_start_of[bb] = (bi_idx, b0_)
    last_sel_b = prompt_beats
    # Suspension / 7th downward-step resolution obligation per (sample, voice)
    susp_oblig = np.zeros((n_tot, nv), dtype=np.int8)

    # Optional soft motivic variation hints mapped onto beat onsets (b, v) -> (midi, weight)
    beat_hints: dict[tuple[int, int], tuple[int, float]] = {}
    if p.get("motif_hints"):
        starts_b = bd["starts"]
        s2b = {int(starts_b[bi]): bi for bi in range(B)}
        for h in p["motif_hints"]:
            bi_h = s2b.get(int(h["step"]))
            if bi_h is not None and 0 <= int(h["voice"]) < nv:
                beat_hints[(bi_h, int(h["voice"]))] = (int(h["midi"]), float(h.get("weight", 2.5)))

    # Optional polyphonic sequence map for Stage 2: (b, v) -> (src_b, deg_shift)
    # When Stage 1.5 generates free episode harmony, only run polyphonic sequence copying
    # inside `locked_sequence` episodes (whose chords & voices transpose together in lockstep!).
    locked_seq_ranges = [
        (int(sec["start"]), int(sec["end"]))
        for sec in (p.get("form", {}).get("sections") or [])
        if sec.get("locked_sequence")
    ]
    free_ep_harm = bool(p.get("form", {}).get("free_episode_harmony"))
    skel_seq_at: dict[tuple[int, int], tuple[int, int]] = {}
    desc_seq_stmt0_b: set[int] = set()
    if p.get("poly_sequences"):
        starts_b = bd["starts"]
        for seq in p["poly_sequences"]:
            a_s = int(seq["start"])
            if free_ep_harm and not any(lo <= a_s < hi for lo, hi in locked_seq_ranges):
                continue
            U_s = int(seq["unit"])
            k_s = int(seq["statements"])
            d_s = int(seq["deg_step"])
            vs_s = [int(vv) for vv in seq["voices"]]
            if d_s < 0:
                b0_st0 = int(np.searchsorted(starts_b, a_s, side="left"))
                b1_st0 = int(np.searchsorted(starts_b, min(int(p["n_steps"]), a_s + U_s), side="left"))
                for bq0 in range(b0_st0, min(B, b1_st0)):
                    desc_seq_stmt0_b.add(bq0)
            liq = bool(seq.get("liquidate_last"))
            for j in range(1, k_s):
                seg_a = a_s + j * U_s
                seg_b = a_s + (j + 1) * U_s
                if liq and j == k_s - 1:
                    seg_b = seg_a + max(1, U_s // 2)
                b0_j = int(np.searchsorted(starts_b, seg_a, side="left"))
                b1_j = int(np.searchsorted(starts_b, seg_b, side="left"))
                for bj in range(b0_j, min(B, b1_j)):
                    src_step = int(starts_b[bj]) - j * U_s
                    src_b = int(np.searchsorted(starts_b, src_step, side="left"))
                    if 0 <= src_b < bj:
                        for vv in vs_s:
                            if 0 <= vv < nv and forced_tok[bj, vv] < 0:
                                skel_seq_at[(bj, vv)] = (src_b, j * d_s)

    # Countersubject restatement map for Stage 2: (b, target_v) -> (src_b, src_v, sh, src_step, dst_step)
    cs_span_s2 = cs_source_span(p)
    skel_copy_at: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}
    skel_copy_seg: dict[tuple[int, int], int] = {}
    skel_copy_meta: list[dict] = []
    if p.get("copies"):
        starts_b = bd["starts"]
        for ci_q, q in enumerate(p["copies"]):
            tv_q = int(q["voice"])
            sv_q = int(q["src_voice"])
            s0_q = int(q["start"])
            src0_q = int(q["src_start"])
            L_q = int(q["length"])
            sh_q = int(q["shift"])
            b0_q = int(np.searchsorted(starts_b, s0_q, side="left"))
            b1_q = int(np.searchsorted(starts_b, min(int(p["n_steps"]), s0_q + L_q), side="left"))
            beats_q = []
            for bq in range(b0_q, min(B, b1_q)):
                rel_st = int(starts_b[bq]) - s0_q
                src_st = src0_q + rel_st
                src_b = int(np.searchsorted(starts_b, src_st, side="left"))
                if 0 <= src_b < bq and 0 <= tv_q < nv and 0 <= sv_q < nv and forced_tok[bq, tv_q] < 0:
                    skel_copy_at[(bq, tv_q)] = (src_b, sv_q, sh_q, src_st, int(starts_b[bq]))
                    skel_copy_seg[(bq, tv_q)] = ci_q
                    beats_q.append((bq, src_b, src_st, int(starts_b[bq])))
            skel_copy_meta.append({"voice": tv_q, "src_voice": sv_q, "shift": sh_q, "beats": beats_q})
    skel_forced_at: dict[tuple[int, int], int] = {}
    if skel_copy_meta:
        starts_b = bd["starts"]
        for bi_f in range(B):
            st_f = int(starts_b[bi_f])
            for wf in range(nv):
                tf = int(forced_tok[bi_f, wf])
                if NOTE0 <= tf < NOTE0 + N_NOTES:
                    skel_forced_at[(st_f, wf)] = MIDI_LO + tf - NOTE0
    skel_copy_shifts: list[dict[int, int]] = [{} for _ in range(n_tot)]

    def _skel_resolve_shift(i_cand: int, b_cur: int, v_cur: int) -> int:
        ci_q = skel_copy_seg[(b_cur, v_cur)]
        cached = skel_copy_shifts[i_cand].get(ci_q)
        if cached is not None:
            return cached
        mq = skel_copy_meta[ci_q]
        src_oi_q = order.index(mq["src_voice"])
        src_p = []
        for _, src_b, src_st, dst_st in mq["beats"]:
            st_q = int(toks[i_cand, pre_len + src_b * nv + src_oi_q])
            if NOTE0 <= st_q < NOTE0 + N_NOTES:
                src_p.append((src_st, dst_st, MIDI_LO + st_q - NOTE0))
        sh_opt = cs_best_octave_shift(src_p, p, mq["shift"], mq["voice"], skel_forced_at, nv)
        skel_copy_shifts[i_cand][ci_q] = sh_opt
        return sh_opt

    stats = {"beats": B, "forced_beats": 0, "suspensions_gen": 0, "seq_beats": 0, "backtracks": 0}
    in_entry_step_s2 = np.zeros(int(p["n_steps"]), dtype=bool)
    if p.get("form") and p["form"].get("entries"):
        S_e2 = int(p["form"].get("subject_steps", 0))
        for e2 in p["form"]["entries"]:
            e_a2 = max(0, int(e2["start"]))
            e_b2 = min(int(p["n_steps"]), e_a2 + S_e2)
            in_entry_step_s2[e_a2:e_b2] = True
    in_entry_beat = np.array([bool(in_entry_step_s2[int(bd["starts"][bi])]) for bi in range(B)], dtype=bool)
    expo_end_step_s2 = max(
        (int(sec["end"]) for sec in (p.get("form", {}).get("sections") or []) if sec.get("type") == "exposition"),
        default=int(bd["starts"][min(B - 1, prompt_beats)]) if B > 0 else 0,
    )
    expo_end_beat = int(np.searchsorted(bd["starts"], expo_end_step_s2, side="left"))
    phrase_dead_ends = np.zeros(n_tot, dtype=np.int32)
    phrase_snaps: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}
    phrase_bt_cnt: dict[int, int] = {}
    phrase_idx = 0
    b = prompt_beats
    if K > 1:
        phrase_snaps[0] = (b, toks.copy(), attrs.copy(), susp_oblig.copy())

    while b < B:
        start_b = max(0, b - room_beats + 1)
        for oi, v in enumerate(order):
            pos = pre_len + b * nv + oi
            ft = int(forced_tok[b, v])
            fa = int(forced_attr[b, v])
            if ft >= 0:
                toks[:, pos] = ft
                attrs[:, pos] = max(0, fa)
                stats["forced_beats"] += 1
                continue
            # True polyphonic sequence copy in Stage 2 (per-candidate so 1 clash never aborts all K!)
            skel_seq_ok = None
            skel_seq_t = None
            skel_seq_a = None
            if (b, v) in skel_seq_at:
                src_b, d_shift = skel_seq_at[(b, v)]
                src_pos = pre_len + src_b * nv + oi
                step_b = int(bd["starts"][b])
                cp_sb = plan_chord_b[b]
                skel_seq_ok = np.zeros(n_tot, dtype=bool)
                skel_seq_t = np.empty(n_tot, dtype=np.int64)
                skel_seq_a = np.empty(n_tot, dtype=np.int64)
                for i in range(n_tot):
                    st0 = int(toks[i, src_pos])
                    sa0 = int(attrs[i, src_pos])
                    if NOTE0 <= st0 < NOTE0 + N_NOTES:
                        m0 = MIDI_LO + st0 - NOTE0
                        m_new = _diatonic(m0, d_shift, p, step_b)
                        if cp_sb is not None and (m_new % 12) not in cp_sb:
                            for dm_s in (-1, 1):
                                if 36 <= m_new + dm_s <= 86 and ((m_new + dm_s) % 12) in cp_sb:
                                    m_new = m_new + dm_s
                                    break
                        if 36 <= m_new <= 86:
                            skel_seq_t[i] = NOTE0 + m_new - MIDI_LO
                            skel_seq_a[i] = sa0 if sa0 > 0 else 1
                            skel_seq_ok[i] = True
                    else:
                        skel_seq_t[i] = st0
                        skel_seq_a[i] = sa0
                        skel_seq_ok[i] = True
                if skel_seq_ok.all():
                    toks[:, pos] = skel_seq_t
                    attrs[:, pos] = skel_seq_a
                    stats["seq_beats"] += 1
                    continue

            # Build window indices
            if mem_beats and start_b > mem_beats:
                a = pre_len + max(mem_beats, b - (room_beats - mem_beats) + 1) * nv
                idx = np.concatenate([np.arange(pre_len), np.arange(pre_len, pre_len + mem_beats * nv),
                                      np.arange(a, pos)])
                fidx = torch.tensor(np.append(idx[1:], pos), device=dev)
            else:
                a = pre_len + start_b * nv
                idx = np.concatenate([np.arange(pre_len), np.arange(a, pos)])
                fidx = torch.tensor(idx + 1, device=dev)

            x = torch.tensor(toks[:, idx], device=dev)
            xa = torch.tensor(attrs[:, idx], device=dev)
            fx = {k: t[fidx].unsqueeze(0).expand(n_tot, -1) for k, t in feats_full.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                plog, h_all = model(x, xa, fx, target_pitch=None)
            logits = plog[:, -1].float()
            h_last = h_all[:, -1].float()

            if use_cfg:
                pos_u = pre_u_len + b * nv + oi
                toks_u[:, pre_u_len:pos_u] = toks[:, pre_len:pos]
                attrs_u[:, pre_u_len:pos_u] = attrs[:, pre_len:pos]
                au = pre_u_len + start_b * nv
                idx_u = np.concatenate([np.arange(pre_u_len), np.arange(au, pos_u)])
                fidx_u = torch.tensor(idx_u + 1, device=dev)
                xu = torch.tensor(toks_u[:, idx_u], device=dev)
                xau = torch.tensor(attrs_u[:, idx_u], device=dev)
                fxu = {k: t[fidx_u].unsqueeze(0).expand(n_tot, -1) for k, t in feats_u_full.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    plog_u, _ = model(xu, xau, fxu, target_pitch=None)
                lc = logits.log_softmax(-1)
                lu = plog_u[:, -1].float().log_softmax(-1)
                logits = lu + guidance * (lc - lu)

            # Grammar mask: REST or MIDI notes in keyboard compass [36, 86]
            mask = torch.full_like(logits, float("-inf"))
            mask[:, rest] = 0.0
            valid_notes = (cands_midi >= 36) & (cands_midi <= 86)
            mask[:, NOTE0:NOTE0 + N_NOTES][:, torch.tensor(valid_notes, device=dev)] = 0.0

            if kb_beat is not None:
                logits[:, NOTE0:NOTE0 + N_NOTES] += kb_beat[b]
            bh = beat_hints.get((b, v))
            if bh is not None:
                hm, hw = bh
                if MIDI_LO <= hm <= MIDI_HI:
                    logits[:, NOTE0 + hm - MIDI_LO] += 0.85 * hw
            # Soft pull toward returning countersubject (p["copies"]) on Stage 2 beats!
            sc_q = skel_copy_at.get((b, v))
            if sc_q is not None:
                src_bq, src_vq, sh_q, src_stq, dst_stq = sc_q
                src_oi = order.index(src_vq)
                src_pos_q = pre_len + src_bq * nv + src_oi
                for i in range(n_tot):
                    st_q = int(toks[i, src_pos_q])
                    if NOTE0 <= st_q < NOTE0 + N_NOTES:
                        sh_eff = _skel_resolve_shift(i, b, v)
                        m_q = cs_transpose_pitch(MIDI_LO + st_q - NOTE0, p, src_stq, dst_stq, sh_eff)
                        if 36 <= m_q <= 86:
                            logits[i, NOTE0 + m_q - MIDI_LO] += 8.5

            # Per-sample lightweight contrapuntal masks (crossing + beat parallels + octave leap)
            for i in range(n_tot):
                # Current beat already-decided pitches by canonical voice
                cur_m = {}
                for oj in range(oi):
                    tv = int(toks[i, pre_len + b * nv + oj])
                    if NOTE0 <= tv < NOTE0 + N_NOTES:
                        cur_m[order[oj]] = MIDI_LO + tv - NOTE0
                # Previous beat pitches by canonical voice
                prev_m = {}
                if b > 0:
                    for oj in range(nv):
                        tv = int(toks[i, pre_len + (b - 1) * nv + oj])
                        if NOTE0 <= tv < NOTE0 + N_NOTES:
                            prev_m[order[oj]] = MIDI_LO + tv - NOTE0

                ban = ~valid_notes.copy()
                # No voice crossing against voices already decided on this beat
                hi = min([pm_ for w, pm_ in cur_m.items() if w < v], default=None)
                lo = max([pm_ for w, pm_ in cur_m.items() if w > v], default=None)
                if hi is not None:
                    ban |= cands_midi > hi
                if lo is not None:
                    ban |= cands_midi < lo
                # Also avoid crossing pinned upcoming notes in neighbouring voices on this beat
                for w in range(nv):
                    if w != v and forced_tok[b, w] >= NOTE0:
                        fm = MIDI_LO + int(forced_tok[b, w]) - NOTE0
                        if w < v:
                            ban |= cands_midi > fm
                        elif w > v:
                            ban |= cands_midi < fm
                # Max octave leap from previous beat + Bach ML-1/ML-2/ML-3 stepwise encouragement
                pv = prev_m.get(v)
                pv2 = None
                if b >= 2:
                    tv2 = int(toks[i, pre_len + (b - 2) * nv + oi])
                    if NOTE0 <= tv2 < NOTE0 + N_NOTES:
                        pv2 = MIDI_LO + tv2 - NOTE0
                last_m_v = pv
                if last_m_v is None and b >= 2:
                    for kb_back in range(2, min(b + 1, 5)):
                        tv_b = int(toks[i, pre_len + (b - kb_back) * nv + oi])
                        if NOTE0 <= tv_b < NOTE0 + N_NOTES:
                            last_m_v = MIDI_LO + tv_b - NOTE0
                            break
                known_m = dict(cur_m)
                for w in range(nv):
                    if w != v and w not in known_m and forced_tok[b, w] >= NOTE0:
                        known_m[w] = MIDI_LO + int(forced_tok[b, w]) - NOTE0
                # Anti-sparse-gap: never drop to 0-1 sounding voices when in 2-voice texture,
                # and discourage choppy REST dropouts when macro plan marks this voice active!
                act_plan_v = int(bd["feats_b"]["active"][b, v]) if "active" in bd["feats_b"] else 0
                if len(known_m) <= 1 and (not ban.all()):
                    mask[i, rest] = float("-inf")
                elif act_plan_v == 2:
                    logits[i, rest] -= 3.5

                if pv is not None:
                    d_v = cands_midi - pv
                    da = np.abs(d_v)
                    ban |= (da > 12) | (da == 11)
                    # Bach ML-3: ban two consecutive leaps in same direction forming dissonant span
                    if pv2 is not None and abs(pv - pv2) > 2:
                        d0_v = pv - pv2
                        span_v = np.abs(d0_v + d_v)
                        ml3_bad = (np.sign(d_v) == np.sign(d0_v)) & (da > 2) & (
                            (span_v > 12) | np.isin(span_v % 12, (1, 2, 6, 10, 11))
                        )
                        if (~(ban | ml3_bad)).any():
                            ban |= ml3_bad
                    # Stepwise motion encouragement & Bach leap discipline (gentler for bass 4th/5th)
                    is_bass_slot = (v == nv - 1 and nv >= 2)
                    mel_bias = np.zeros(N_NOTES, dtype=np.float32)
                    mel_bias += np.where((da >= 1) & (da <= 2), 0.55 if is_bass_slot else 1.05, 0.0)
                    if not is_bass_slot:
                        mel_bias -= np.where((da == 5) | (da == 7), 0.65, 0.0)
                    mel_bias -= np.where(da == 6, 2.5, 0.0)
                    mel_bias -= np.where((da == 8) | (da == 9), 1.0 if is_bass_slot else 1.4, 0.0)
                    mel_bias -= np.where(da == 10, 3.0, 0.0)
                    mel_bias -= np.where(da == 12, 1.2 if is_bass_slot else 1.8, 0.0)
                    # Bach ML-2: after a leap >= 5 semitones, step back in opposite direction!
                    if pv2 is not None and abs(pv - pv2) >= 5:
                        d0_v = pv - pv2
                        step_back = (da >= 1) & (da <= 2) & (np.sign(d_v) == -np.sign(d0_v))
                        mel_bias += np.where(step_back, 1.6, 0.0)
                        mel_bias -= np.where((da > 2) | (np.sign(d_v) == np.sign(d0_v)), 1.8, 0.0)
                    elif pv2 is not None and abs(pv - pv2) > 2:
                        d0_v = pv - pv2
                        mel_bias -= np.where((da > 2) & (np.sign(d_v) == np.sign(d0_v)), 2.5, 0.0)
                    logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(mel_bias, device=dev)
                    # Beat-to-beat parallel 5ths/8ves & hidden 5ths against ALL known voices on this beat
                    for w, nw in known_m.items():
                        pw = prev_m.get(w)
                        if pw is None or nw == pw:
                            continue
                        ic0 = abs(pv - pw) % 12
                        if ic0 in (0, 7):
                            same_dir = np.sign(cands_midi - pv) == np.sign(nw - pw)
                            ban |= (np.abs(cands_midi - nw) % 12 == ic0) & (cands_midi != pv) & same_dir
                        if ic0 not in (0, 7):
                            same_dir = np.sign(cands_midi - pv) == np.sign(nw - pw)
                            ban |= (np.abs(cands_midi - nw) % 12 == 7) & (cands_midi != pv) & same_dir
                    # No doubled leading tone on beat
                    kk_b = int(bd["feats_b"]["key"][b])
                    if kk_b > 0:
                        kt_b = (tonic + (kk_b - 1) // 2) % 12
                        lt_b = (kt_b + 11) % 12
                        if any(nw % 12 == lt_b for nw in known_m.values()):
                            ban |= (cands_midi % 12 == lt_b)
                elif last_m_v is not None:
                    # Cross-rest continuity: pick up smoothly near last pitch before the rest!
                    da_r = np.abs(cands_midi - last_m_v)
                    r_pen = np.where(da_r >= 6, 1.6, 0.0).astype(np.float32)
                    logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(r_pen, device=dev)

                # Suspension / chordal-7th resolution obligation (§3.3, §VL-b): resolve down by step!
                if susp_oblig[i, v] and pv is not None:
                    res_ok = ((pv - cands_midi) >= 1) & ((pv - cands_midi) <= 2)
                    if (res_ok & ~ban).any():
                        ban |= ~res_ok
                        mask[i, rest] = float("-inf")

                # Harmonic consonance, Stage 1.5 strict chord adherence & VL-12 on beat onsets
                is_pedal = int(bd["feats_b"]["pedal"][b]) == 2
                near_cad = int(bd["feats_b"]["to_cad"][b]) <= 4
                ch_pcs_b = plan_chord_b[b]
                tr_pcs_b = plan_triad_b[b]
                bs_pc_b = plan_bass_b[b]
                sc_b = scale_pcs_b[b]

                # Strict Stage 1.5 chord constraint: every free beat note belongs to planned chord
                # (or is a prepared mild suspension resolving down by step INTO the planned triad!)
                # Active during pedals too so upper voices over a tonic/dominant pedal still form clean chords!
                if ch_pcs_b is not None:
                    c_is_bass_slot = (not is_pedal) and ((v == nv - 1) or (known_m and v > max(known_m.keys())))
                    pv_prep_ok_ch = False
                    if pv is not None and len(prev_m) >= 2:
                        p_bass = min(prev_m.values())
                        pv_prep_ok_ch = ((pv - p_bass) % 12) in (0, 3, 4, 7, 8, 9)
                    ch_ok = np.isin(cands_midi % 12, list(ch_pcs_b))
                    if (not c_is_bass_slot) and pv is not None and pv_prep_ok_ch and tr_pcs_b is not None:
                        if (sc_b is None or (pv % 12) in sc_b) and (((pv - 1) % 12 in tr_pcs_b) or ((pv - 2) % 12 in tr_pcs_b)):
                            ch_ok[pv - MIDI_LO] = True
                    if (ch_ok & ~ban).any():
                        ban |= ~ch_ok
                    # Anchor bass to Stage 1.5's planned bass pitch class (distance-weighted to nearest octave!)
                    if v == nv - 1 and not is_pedal and bs_pc_b is not None:
                        is_bs = (cands_midi % 12) == bs_pc_b
                        if pv is not None:
                            near_bs = is_bs & (np.abs(cands_midi - pv) <= 7)
                            b_bonus = np.where(near_bs, 2.4, np.where(is_bs, 0.6, 0.0)).astype(np.float32)
                        else:
                            b_bonus = np.where(is_bs, 2.0, 0.0).astype(np.float32)
                        if b in desc_seq_stmt0_b:
                            # Give descending sequences floor headroom (MIDI >= 44) so bass descends smoothly!
                            b_bonus += np.where(cands_midi >= 44, 1.8, -1.2).astype(np.float32)
                        logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(b_bonus, device=dev)
                    # Bring out harmonic tension on planned 7th/diminished chords (V7 / iiø7 / vii°7):
                    # encourage voices (including 3-voice upper+bass voicings) to sound the 7th & tritone!
                    step_b_tr = int(bd["starts"][b])
                    n_total_b = sum(
                        1 for w in range(nv) if not (is_pedal and w == nv - 1) and (
                            w in known_m or w == v or forced_tok[b, w] >= NOTE0
                            or ("active" in p and int(p["active"][step_b_tr, w]) == 2)
                        )
                    )
                    ch_has_tri = any((a - c_pc) % 12 == 6 for a in ch_pcs_b for c_pc in ch_pcs_b)
                    if n_total_b >= 3 and ch_has_tri:
                        known_pcs_b = {nw % 12 for nw in known_m.values()}
                        has_tri_now = any((a - c_pc) % 12 == 6 for a in known_pcs_b for c_pc in known_pcs_b)
                        if not has_tri_now:
                            if tr_pcs_b is not None and len(ch_pcs_b) >= 4:
                                sev_pcs = ch_pcs_b - tr_pcs_b
                                if sev_pcs and not (known_pcs_b & sev_pcs):
                                    s7_bonus = np.where(np.isin(cands_midi % 12, list(sev_pcs)), 3.0, 0.0).astype(np.float32)
                                    logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(s7_bonus, device=dev)
                            tt_need = {(pc_k + 6) % 12 for pc_k in known_pcs_b if ((pc_k + 6) % 12) in ch_pcs_b}
                            if tt_need and not (known_pcs_b & tt_need):
                                tt_bonus = np.where(np.isin(cands_midi % 12, list(tt_need)), 3.6, 0.0).astype(np.float32)
                                logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(tt_bonus, device=dev)
                            elif not known_pcs_b:
                                # First voice on a tritone chord: gently favor either member of the chord's tritone
                                tt_pair = {a for a in ch_pcs_b if ((a + 6) % 12) in ch_pcs_b}
                                if tt_pair:
                                    tt0_bonus = np.where(np.isin(cands_midi % 12, list(tt_pair)), 1.8, 0.0).astype(np.float32)
                                    logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(tt0_bonus, device=dev)

                # Cross-relation guard (VL-9): ban chromatic natural-vs-altered clash against other voices
                if sc_b is not None:
                    kk_b_xr = int(bd["feats_b"]["key"][b])
                    kt_xr = (tonic + (kk_b_xr - 1) // 2) % 12 if kk_b_xr > 0 else tonic
                    min_xr = bool((kk_b_xr - 1) % 2) if kk_b_xr > 0 else (p["mode"] == "minor")
                    oth_pcs_xr = {nw % 12 for w, nw in known_m.items()} | {pw % 12 for w, pw in prev_m.items() if w != v}
                    xr_ban = np.zeros(N_NOTES, dtype=bool)
                    for ci, cm in enumerate(cands_midi):
                        pc_c = int(cm) % 12
                        if min_xr and (pc_c - kt_xr) % 12 in (8, 9, 10, 11):
                            continue  # melodic minor 6/7 alternation is idiomatic
                        if pc_c not in sc_b and (((pc_c + 1) % 12) in oth_pcs_xr or ((pc_c - 1) % 12) in oth_pcs_xr):
                            xr_ban[ci] = True
                    if (~(ban | xr_ban)).any():
                        ban |= xr_ban

                # During a pedal, exclude the pinned bass pedal voice from bass-consonance checks,
                # but STILL enforce consonance, triad harmony, and unison avoidance among upper voices!
                harm_known = {w: nw for w, nw in known_m.items() if not (is_pedal and w == nv - 1)}
                if harm_known:
                    known_mask = 0
                    for nw in harm_known.values():
                        known_mask |= 1 << (nw % 12)
                    # Determine lowest sounding non-pedal voice pitch for bass-consonance checks
                    bass_known_v = max(harm_known.keys())
                    bass_known_p = harm_known[bass_known_v]
                    c_is_bass = (not is_pedal) and (v > bass_known_v)
                    n_voices_now = len(harm_known) + 1

                    # Check whether pv was consonant on previous beat (valid suspension preparation)
                    pv_prep_ok = False
                    if pv is not None and len(prev_m) >= 2:
                        p_bass = min(prev_m.values())
                        pv_prep_ok = ((pv - p_bass) % 12) in (0, 3, 4, 7, 8, 9)

                    harm_ok = np.zeros(N_NOTES, dtype=bool)
                    for ci, cm in enumerate(cands_midi):
                        if ban[ci]:
                            continue
                        cmask = known_mask | (1 << (cm % 12))
                        # Check interval against lowest sounding non-pedal voice
                        if c_is_bass:
                            all_cons_bass = all(((nw - cm) % 12) in (0, 3, 4, 7, 8, 9) for nw in harm_known.values())
                            ic_vs_bass = 0
                        else:
                            ic_vs_bass = (cm - bass_known_p) % 12
                            all_cons_bass = ic_vs_bass in (0, 3, 4, 7, 8, 9)

                        # 1. Pure consonant triad sonority (no 4th against bass, no semitone clash)
                        if _IS_TRIAD_SUBSET[cmask] and all_cons_bass and not _HAS_SEMITONE[cmask]:
                            harm_ok[ci] = True
                            continue
                        # 2. Clean functional 7th/diminished chord (V7, vii°7, ii7, iiø7) in 3+ voices
                        #    Allow the 2nd upper voice to form the chord's tritone/7th when a 3rd voice
                        #    is scheduled on this beat to complete the sonority!
                        allow_7th_now = (
                            n_voices_now >= 3
                            or (
                                ch_pcs_b is not None and len(ch_pcs_b) >= 4
                                and any((a - c_pc) % 12 == 6 for a in ch_pcs_b for c_pc in ch_pcs_b)
                                and sum(
                                    1 for w in range(nv) if not (is_pedal and w == nv - 1) and (
                                        w in harm_known or w == v or forced_tok[b, w] >= NOTE0
                                        or ("active" in p and int(p["active"][int(bd["starts"][b]), w]) == 2)
                                    )
                                ) >= 3
                            )
                        )
                        if allow_7th_now and _IS_SEVENTH_SUBSET[cmask] and not _HAS_SEMITONE[cmask]:
                            # Avoid dissonant 4th directly above bass unless bass is 7th/3rd of clean V4/2
                            if c_is_bass or ic_vs_bass not in (1, 11):
                                harm_ok[ci] = True
                                continue
                        # 3. Genuine prepared mild suspension (4-3, 7-6, 9-8) held from prev beat!
                        if (not c_is_bass) and pv is not None and cm == pv and pv_prep_ok and ic_vs_bass in (2, 5, 10):
                            # Rule §3.3: resolution pitch (cm-1 or cm-2) must not clash simultaneously in upper voice
                            res_clash = any((w != bass_known_v) and ((cm - nw) % 12 in (1, 2, 11)) for w, nw in harm_known.items())
                            if not res_clash:
                                harm_ok[ci] = True
                                continue
                    if harm_ok.any():
                        ban |= ~harm_ok

                    # VL-12 soft logit shaping (bach_fugue_rules.md §VL-12)
                    vl_pen = np.zeros(N_NOTES, dtype=np.float32)
                    if not near_cad:
                        # Outer-voice interval shaping
                        other_outer = None
                        if v == 0 and (nv - 1) in harm_known:
                            other_outer = harm_known[nv - 1]
                        elif v == nv - 1 and 0 in harm_known:
                            other_outer = harm_known[0]
                        elif n_voices_now == 2:
                            other_outer = next(iter(harm_known.values()))
                        if other_outer is not None:
                            dd = np.abs(cands_midi - other_outer)
                            vl_pen += np.where(dd == 0, 1e4, 0.0)  # ban outer unison
                            vl_pen += np.where(dd == 12, 1.6 if n_voices_now == 2 else 1.1, 0.0)
                            if n_voices_now == 2:
                                vl_pen -= np.where(np.isin(dd % 12, (3, 4, 8, 9)), 0.5, 0.0)
                    elif is_pedal:
                        # Even in a cadential pedal coda, avoid collapsing upper voices into a bare unison!
                        for nw in harm_known.values():
                            vl_pen += np.where(cands_midi == nw, 4.0, 0.0)
                    # VL-8 spacing: keep adjacent upper voices within an octave
                    if v < nv - 1:
                        for adj in (v - 1, v + 1):
                            if adj in harm_known and adj < nv - 1:
                                vl_pen += np.where(np.abs(cands_midi - harm_known[adj]) > 12, 1.5, 0.0)
                        if pv is not None:
                            da_sk = np.abs(cands_midi - pv)
                            vl_pen += np.where((da_sk >= 7) & (da_sk <= 9), 1.4, 0.0)
                            vl_pen += np.where(da_sk >= 10, 2.6, 0.0)
                    # Anti-homorhythm sustain nudge: once 2+ voices on this beat already
                    # have fresh ON_BEAT attacks, nudge remaining voices to sustain pv ONLY if
                    # it hasn't already been sustained >= 2 consecutive beats!
                    if not near_cad and pv is not None:
                        held_run = 0
                        for k_back in range(1, min(b + 1, 5)):
                            if int(toks[i, pre_len + (b - k_back) * nv + oi]) == NOTE0 + pv - MIDI_LO:
                                held_run += 1
                            else:
                                break
                        n_on_so_far = sum(
                            1 for oj in range(oi)
                            if int(attrs[i, pre_len + b * nv + oj]) in (1, 2)
                        )
                        if held_run >= 2:
                            # Already sustained >= 2 beats: strongly encourage moving to a NEW pitch!
                            vl_pen[pv - MIDI_LO] += 2.5 * (held_run - 1)
                        elif n_on_so_far >= 2 and not ban[pv - MIDI_LO]:
                            vl_pen[pv - MIDI_LO] -= 1.4
                    logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(vl_pen, device=dev)

                # Entry starts in consonance: when another voice starts a pinned entry on this beat,
                # free voices must be consonant with it (no 2nd/7th/tritone, and no bass 4th)
                for w in range(nv):
                    if w != v and forced_tok[b, w] >= NOTE0 and bd["role_b"][b, w] in (2, 3):
                        is_onset = (b == 0) or (bd["role_b"][b - 1, w] != bd["role_b"][b, w])
                        if is_onset:
                            em = MIDI_LO + int(forced_tok[b, w]) - NOTE0
                            ic_e = np.abs(cands_midi - em) % 12
                            ban |= np.isin(ic_e, (1, 2, 6, 10, 11))
                            if v == nv - 1:
                                ban |= (ic_e == 5)
                # Avoid unplanned stuck sustain (>2 identical beats -> must move to a new pitch!)
                if b >= 3 and not is_pedal and pv is not None:
                    prev_same = all(
                        int(toks[i, pre_len + (b - k) * nv + oi]) == NOTE0 + pv - MIDI_LO
                        for k in range(1, 4)
                    )
                    if prev_same:
                        ban |= (cands_midi == pv)
                # Ban A -> short REST (1 beat) -> A (0 path efficiency across a short space)
                if b >= 2 and not is_pedal and pv is None:
                    t_prev2 = int(toks[i, pre_len + (b - 2) * nv + oi])
                    if NOTE0 <= t_prev2 < NOTE0 + N_NOTES:
                        m_p2 = MIDI_LO + t_prev2 - NOTE0
                        ban_sp = (cands_midi == m_p2)
                        if not (ban | ban_sp).all():
                            ban |= ban_sp

                # Pre-cadence dominant beat: ensure the cadence leading tone is sounded!
                if b in cad_dom_lt_b and v < nv - 1:
                    cad_lt_b, _ = cad_dom_lt_b[b]
                    has_lt_now = any((xm % 12) == cad_lt_b for xm in cur_m.values()) or any(
                        w_f != v and forced_tok[b, w_f] >= NOTE0
                        and ((MIDI_LO + int(forced_tok[b, w_f]) - NOTE0) % 12) == cad_lt_b
                        for w_f in range(nv)
                    )
                    if not has_lt_now:
                        is_last_free_upper = not any(
                            order[oj2] < nv - 1 and forced_tok[b, order[oj2]] < 0
                            for oj2 in range(oi + 1, nv)
                        )
                        is_lt_c = (cands_midi % 12) == cad_lt_b
                        if is_last_free_upper:
                            lt_ok = is_lt_c & ~ban
                            if lt_ok.any():
                                ban = ~lt_ok
                            else:
                                lt_soft = is_lt_c & (cands_midi >= 40) & (cands_midi <= 84)
                                if lt_soft.any():
                                    ban = ~lt_soft
                            mask[i, rest] = float("-inf")
                        else:
                            logits[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(is_lt_c, device=dev)] += 4.5

                # Cadence resolution beat (PAC/final bass tonic; LT -> tonic resolution)
                if b in cad_res_b:
                    cad_kt_r, cad_lt_r, ctype_r = cad_res_b[b]
                    if v == nv - 1 and ctype_r in ("PAC", "final"):
                        is_kt_c = (cands_midi % 12) == cad_kt_r
                        if (is_kt_c & ~ban).any():
                            ban = ban | ~is_kt_c
                        mask[i, rest] = float("-inf")
                    elif pv is not None and (pv % 12) == cad_lt_r and v < nv - 1:
                        res_up = (cands_midi == pv + 1)
                        if (res_up & ~ban).any():
                            ban = ban | ~res_up

                # Final chord constraint (must keep the planned third!)
                if final_bar_b0 is not None and b >= final_bar_b0:
                    ok_pc = final_chord["bass"] if v == nv - 1 else final_chord["pcs"]
                    in_fc = np.isin(cands_midi % 12, list(ok_pc))
                    ban = ~in_fc if (ban | ~in_fc).all() else (ban | ~in_fc)
                    if v < nv - 1 and fc_third_s2 is not None:
                        has_3_now = any((xm % 12) == fc_third_s2 for xm in cur_m.values()) or any(
                            w_f != v and forced_tok[b, w_f] >= NOTE0
                            and ((MIDI_LO + int(forced_tok[b, w_f]) - NOTE0) % 12) == fc_third_s2
                            for w_f in range(nv)
                        )
                        if not has_3_now:
                            is_3_c = (cands_midi % 12) == fc_third_s2
                            is_last_free_upper = not any(
                                order[oj2] < nv - 1 and forced_tok[b, order[oj2]] < 0
                                for oj2 in range(oi + 1, nv)
                            )
                            if is_last_free_upper:
                                ok3 = is_3_c & ~ban
                                if ok3.any():
                                    ban = ~ok3
                                elif (is_3_c & (cands_midi >= 40) & (cands_midi <= 84)).any():
                                    ban = ~(is_3_c & (cands_midi >= 40) & (cands_midi <= 84))
                            else:
                                logits[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(is_3_c, device=dev)] += 3.5
                    mask[i, rest] = float("-inf")
                # Exposition continuity: once a voice has finished its initial entry,
                # it stays continuously active (no gaps) through the end of the exposition!
                elif b < expo_end_beat and int(bd["starts"][b]) >= first_in_end.get(v, p["n_steps"]):
                    mask[i, rest] = float("-inf")

                if not ban.all():
                    mask[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(ban, device=dev)] = float("-inf")
                else:
                    phrase_dead_ends[i] += 1

            ch, lp_p = _top_p_sample(logits + mask, temperature, top_p, g)

            # Sample conditioned attribute P(attr | h, pitch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                a_logits = model.attr_logits(h_last, ch).float()
            a_mask = torch.full_like(a_logits, float("-inf"))
            a_mask[:, 1:N_ATTRS] = 0.0
            ch_cpu = ch.cpu().numpy()
            for i in range(n_tot):
                tv_now = int(ch_cpu[i])
                if not (NOTE0 <= tv_now < NOTE0 + N_NOTES):
                    susp_oblig[i, v] = 0
                    continue
                cm_now = MIDI_LO + tv_now - NOTE0
                # Check if this pitch is a beat dissonance against bass (suspension / 7th)
                bass_tok = int(toks[i, pre_len + b * nv + 0]) if oi > 0 else tv_now
                bass_m_now = MIDI_LO + bass_tok - NOTE0 if NOTE0 <= bass_tok < NOTE0 + N_NOTES else cm_now
                ic_b_now = (cm_now - bass_m_now) % 12
                tv_prev = int(toks[i, pre_len + (b - 1) * nv + oi]) if b > 0 else rest
                is_same_as_prev = (tv_prev == tv_now)
                if oi > 0 and ic_b_now in (2, 5, 10) and is_same_as_prev:
                    # Prepared suspension! Force HELD attribute (3 or 4) and require downward resolution next beat
                    a_mask[i, 1] = float("-inf")
                    a_mask[i, 2] = float("-inf")
                    a_mask[i, 5] = float("-inf")
                    a_mask[i, 6] = float("-inf")
                    susp_oblig[i, v] = 1
                else:
                    is_plan_sev = (plan_sev_b[b] is not None and (cm_now % 12) in plan_sev_b[b])
                    susp_oblig[i, v] = 1 if (is_plan_sev or (oi > 0 and ic_b_now in (10, 11))) else 0
                    if b == 0 or not (NOTE0 <= tv_prev < NOTE0 + N_NOTES) or abs(tv_now - tv_prev) > 2:
                        a_mask[i, 3] = float("-inf")
                        a_mask[i, 4] = float("-inf")
                    elif is_same_as_prev and not is_pedal and not near_cad:
                        # If a free voice stays on the same pitch across the beat, it MUST tie (HELD),
                        # never re-attack the exact same pitch on the beat!
                        a_mask[i, 1] = float("-inf")
                        a_mask[i, 2] = float("-inf")
                        a_mask[i, 5] = float("-inf")
                        a_mask[i, 6] = float("-inf")
                    # Anti-choppy-gap: do not insert OFF_BEAT (rest-on-beat) holes into a running voice
                    # or during sparse 2-voice texture!
                    n_snd_now = sum(1 for oj2 in range(oi) if NOTE0 <= int(toks[i, pre_len + b * nv + oj2]) < NOTE0 + N_NOTES)
                    n_snd_now += sum(1 for w2 in range(nv) if w2 != v and forced_tok[b, w2] >= NOTE0)
                    if (NOTE0 <= tv_prev < NOTE0 + N_NOTES) or n_snd_now <= 1:
                        if a_mask[i, 1:5].max() > -1e8:
                            a_mask[i, 5] = float("-inf")
                            a_mask[i, 6] = float("-inf")
                # Subject-independent Baroque motor-rhythm after the exposition (entry-aware!):
                # In episodes, push 1-2 voices active; during subject entries, only push active
                # if no voice (including the subject!) is moving yet, keeping entries uncluttered!
                if b >= expo_end_beat and not is_pedal and not near_cad:
                    n_act_so_far = sum(
                        1 for oj2 in range(oi)
                        if int(attrs[i, pre_len + b * nv + oj2]) in (2, 4, 6)
                    )
                    n_act_forced = sum(
                        1 for w2 in range(nv) if w2 != v and int(forced_attr[b, w2]) in (2, 4, 6)
                    )
                    n_act_eff = max(n_act_so_far, n_act_so_far + (1 if (in_entry_beat[b] and n_act_forced > 0 and n_act_so_far == 0) else 0))
                    rem_voices = nv - 1 - oi
                    if n_act_eff == 0 and rem_voices <= 1:
                        a_logits[i, 2] += 2.4
                        a_logits[i, 4] += 2.0
                        a_logits[i, 1] -= 1.8
                        a_logits[i, 3] -= 1.6
                    elif (not in_entry_beat[b]) and n_act_eff <= 1 and v < nv - 1:
                        a_logits[i, 2] += 1.2
                        a_logits[i, 4] += 1.0
                        a_logits[i, 1] -= 0.9
            a_ch, lp_a = _top_p_sample(a_logits + a_mask, temperature, top_p, g)

            ch_np = ch.cpu().numpy()
            a_np = np.where((ch_np >= NOTE0) & (ch_np < NOTE0 + N_NOTES), a_ch.cpu().numpy(), 0)
            if skel_seq_ok is not None and skel_seq_ok.any():
                for i in range(n_tot):
                    if skel_seq_ok[i]:
                        ch_np[i] = skel_seq_t[i]
                        a_np[i] = skel_seq_a[i]
                stats["seq_beats"] += 1
            toks[:, pos] = ch_np
            attrs[:, pos] = a_np
            lp_phrase += lp_p.cpu().numpy() + np.where(a_np > 0, lp_a.cpu().numpy(), 0.0)
            stats["suspensions_gen"] += int((a_np == 4).sum())

        # Phrase-level selection every 2 bars (or at piece end) + dead-end backtracking!
        bi_idx, _ = bar_start_of[b]
        if K > 1 and ((b in bar_ends and (bi_idx % 2 == 1)) or b == B - 1):
            # Reorder to canonical voice layout for scoring
            raw_t = toks[:, pre_len:pre_len + (b + 1) * nv].reshape(n_tot, b + 1, nv)[:, :, inv_order]
            raw_a = attrs[:, pre_len:pre_len + (b + 1) * nv].reshape(n_tot, b + 1, nv)[:, :, inv_order]
            all_dead = True
            for gi in range(n_out):
                cands = np.arange(gi * K, (gi + 1) * K)
                if int(phrase_dead_ends[cands].min()) == 0:
                    all_dead = False
            if all_dead and phrase_idx > 0 and phrase_bt_cnt.get(phrase_idx, 0) < 2 and (phrase_idx - 1) in phrase_snaps:
                # Every candidate hit a dead-end -> backtrack 1 phrase (2 bars) and re-roll!
                phrase_bt_cnt[phrase_idx] = phrase_bt_cnt.get(phrase_idx, 0) + 1
                stats["backtracks"] += 1
                b_prev, t_s, a_s, so_s = phrase_snaps[phrase_idx - 1]
                toks[:] = t_s
                attrs[:] = a_s
                susp_oblig[:] = so_s
                lp_phrase[:] = 0.0
                phrase_dead_ends[:] = 0
                phrase_idx -= 1
                last_sel_b = b_prev
                b = b_prev
                continue

            for gi in range(n_out):
                cands = np.arange(gi * K, (gi + 1) * K)
                scores = [
                    _phrase_skeleton_score(raw_t[i], raw_a[i], last_sel_b, b + 1, tonic,
                                           bd["feats_b"]["key"], final_bar_b0,
                                           to_cad_b=bd["feats_b"]["to_cad"],
                                           chord_b=bd["feats_b"].get("chord"),
                                           bass_b=bd["feats_b"].get("bass"),
                                           pedal_b=bd["feats_b"].get("pedal"))
                    + cs_skeleton_invention_cost(raw_t[i], bd["starts"], last_sel_b, b + 1, cs_span_s2)
                    + cs_skeleton_return_cost(
                        raw_t[i], last_sel_b, b + 1, p, skel_copy_at,
                        shift_override={
                            k_ov: skel_copy_shifts[i][ci_ov]
                            for k_ov, ci_ov in skel_copy_seg.items()
                            if last_sel_b <= k_ov[0] < b + 1 and ci_ov in skel_copy_shifts[i]
                        },
                    )
                    + sum(
                        8.0 for b_d, (lt_d, _) in cad_dom_lt_b.items()
                        if last_sel_b <= b_d < b + 1
                        and not any(
                            NOTE0 <= int(raw_t[i, b_d, w_d]) < NOTE0 + N_NOTES
                            and ((MIDI_LO + int(raw_t[i, b_d, w_d]) - NOTE0) % 12) == lt_d
                            for w_d in range(nv)
                        )
                    )
                    + (
                        12.0 if (
                            final_bar_b0 is not None and fc_third_s2 is not None
                            and last_sel_b <= final_bar_b0 < b + 1
                            and not any(
                                NOTE0 <= int(raw_t[i, final_bar_b0, w_d]) < NOTE0 + N_NOTES
                                and ((MIDI_LO + int(raw_t[i, final_bar_b0, w_d]) - NOTE0) % 12) == fc_third_s2
                                for w_d in range(nv)
                            )
                        ) else 0.0
                    )
                    + 8.0 * float(phrase_dead_ends[i])
                    - select_lambda * lp_phrase[i]
                    for i in cands
                ]
                best = cands[int(np.argmin(scores))]
                others = cands[cands != best]
                toks[others, pre_len:pre_len + (b + 1) * nv] = toks[best, pre_len:pre_len + (b + 1) * nv]
                attrs[others, pre_len:pre_len + (b + 1) * nv] = attrs[best, pre_len:pre_len + (b + 1) * nv]
                susp_oblig[others] = susp_oblig[best]
                for oi_c in others:
                    skel_copy_shifts[int(oi_c)] = dict(skel_copy_shifts[int(best)])
            lp_phrase[:] = 0.0
            phrase_dead_ends[:] = 0
            last_sel_b = b + 1
            phrase_idx += 1
            if b + 1 < B:
                phrase_snaps[phrase_idx] = (b + 1, toks.copy(), attrs.copy(), susp_oblig.copy())
        b += 1

    # Un-permute back to canonical voice order 0..nv-1
    out_tok = toks[::K, pre_len:pre_len + B * nv].reshape(n_out, B, nv)[:, :, inv_order]
    out_attr = attrs[::K, pre_len:pre_len + B * nv].reshape(n_out, B, nv)[:, :, inv_order]
    return out_tok, out_attr, stats


def _dim_seq_respects_obligation(
    oblig: int,
    oblig_hard: bool,
    sev_target: int,
    prev_pitch: int,
    cand_pitch: int,
    is_hold: bool = False,
    on_beat: bool = False,
    triad_pcs: set[int] | None = None,
) -> bool:
    """Never let sequence hard-copy bypass an active dissonance or chordal-7th obligation."""
    if not oblig_hard and oblig <= 0 and sev_target < 0:
        return True
    if prev_pitch < 0:
        return True
    if is_hold:
        if oblig_hard:
            return False
        if sev_target >= 0 and on_beat:
            return triad_pcs is not None and (sev_target % 12) in triad_pcs
        if oblig > 0 and on_beat:
            return False
        return True
    if sev_target >= 0:
        return (sev_target - 2) <= cand_pitch <= (sev_target - 1)
    d = cand_pitch - prev_pitch
    if oblig_hard or oblig == 2:
        return -2 <= d <= -1
    return 1 <= abs(d) <= 2


def _offbeat_ook_ban(
    cands: np.ndarray,
    key_pcs: set[int] | None,
    chord_pcs: set[int] | None,
    next_beat_chord_pcs: set[int] | None,
) -> np.ndarray:
    """Ban unplanned out-of-key pitches on off-beats while allowing planned/approaching chord tones."""
    if key_pcs is None:
        return np.zeros(len(cands), dtype=bool)
    ok = set(key_pcs)
    if chord_pcs is not None:
        ok |= chord_pcs
    if next_beat_chord_pcs is not None:
        ok |= next_beat_chord_pcs
    return ~np.isin(cands % 12, list(ok))


def _chromatic_crawl_ban(
    cands: np.ndarray,
    prev_pitch: int,
    prev2_pitch: int,
    chord_pcs: set[int] | None,
) -> np.ndarray:
    """Ban a 2nd consecutive same-direction semitone (e.g. G->G#->A or B->Bb->A)
    unless the target pitch is a planned chord tone (preserving genuine Bach chromaticism)."""
    ban = np.zeros(len(cands), dtype=bool)
    if prev_pitch < 0 or prev2_pitch < 0:
        return ban
    d1 = prev_pitch - prev2_pitch
    if abs(d1) != 1:
        return ban
    nxt = prev_pitch + d1
    if chord_pcs is not None and (nxt % 12) in chord_pcs:
        return ban
    ban |= (cands == nxt)
    return ban


def _prebeat_trapped_diss_ban(
    cands: np.ndarray,
    diss_any: np.ndarray,
    chord_pcs_now: set[int] | None,
    chord_pcs_next: set[int] | None,
    voice: int,
    forced_next_pitches: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """On the subdivision right before a beat onset, ban attacking a dissonant/off-chord
    pitch whose stepwise resolutions (+/-1 or +/-2) into the next beat's chord are all blocked
    by compass, crossing, or m2/M7 clash with a forced voice on the next beat."""
    if chord_pcs_next is None:
        return np.zeros(len(cands), dtype=bool)
    needs_res = diss_any.copy()
    if chord_pcs_now is not None:
        needs_res |= ~np.isin(cands % 12, list(chord_pcs_now))
    if not needs_res.any():
        return np.zeros(len(cands), dtype=bool)
    nxt_list = list(chord_pcs_next)
    forced_nxt = forced_next_pitches or []
    has_step_res = np.zeros(len(cands), dtype=bool)
    for delta in (-2, -1, 1, 2):
        r = cands + delta
        ok_r = (r >= 36) & (r <= 86) & np.isin(r % 12, nxt_list)
        for wf, mf in forced_nxt:
            if wf < voice:
                ok_r &= (r <= mf)
            elif wf > voice:
                ok_r &= (r >= mf)
            ok_r &= ~np.isin(np.abs(r - mf) % 12, (1, 11))
        has_step_res |= ok_r
    return needs_res & (~has_step_res)


def _oblig_non_seventh_ban(
    cands: np.ndarray,
    prev_pitch: int,
    oblig: int,
    base_ban: np.ndarray,
    on_beat: bool,
    chord_pcs: set[int] | None,
) -> np.ndarray | None:
    """Return a non-7th stepwise-resolution mask that never overrides beat-onset chord adherence.

    Returns None when enforcing stepwise resolution would wipe out all planned chord tones on a beat onset.
    """
    d_ob = cands - prev_pitch
    down = ~((d_ob >= -2) & (d_ob <= -1))
    step = ~((np.abs(d_ob) >= 1) & (np.abs(d_ob) <= 2))
    chord_ban = (~np.isin(cands % 12, list(chord_pcs))) if (on_beat and chord_pcs is not None) else None
    if oblig == 2:
        if chord_ban is not None:
            if not (base_ban | down | chord_ban).all():
                return down
            if not (base_ban | step | chord_ban).all():
                return step
            return None
        if not (base_ban | down).all():
            return down
        return step if not (base_ban | step).all() else None
    if chord_ban is not None:
        return step if not (base_ban | step | chord_ban).all() else None
    return step if not (base_ban | step).all() else None


def forced_tokens_for_piece(p: dict) -> np.ndarray:
    """(n_steps, nv) forced 16th-note tokens: pinned entries/pedals plus pre-entry silence.

    Shared between Stage 3 decoding, post-hoc repair, auditing, and the saved
    ``forced.npy`` so protected cells (including silence before each voice's
    first exposition entry) stay identical everywhere.
    """
    n, nv = int(p["n_steps"]), int(p["nv"])
    rest = STOI["REST"]
    forced = plan_tokens(p) if p.get("has_plan") else np.full((n, nv), -1, dtype=np.int64)
    if p.get("form") and p["form"].get("entries"):
        first_in: dict[int, int] = {}
        for e in p["form"]["entries"]:
            v = int(e["voice"])
            if 0 <= v < nv:
                first_in[v] = min(first_in.get(v, n), int(e["start"]))
        for v, s_in in first_in.items():
            sil = (np.arange(n) < s_in) & (forced[:, v] < 0)
            forced[sil, v] = rest
    return forced


@torch.no_grad()
def generate_diminution(
    model,
    p: dict,
    skel_tok: np.ndarray,
    skel_attr: np.ndarray,
    prompt_steps: int,
    n_samples: int = 1,
    dev: str = "cuda",
    temperature: float = 0.85,
    top_p: float = 0.95,
    skel_guidance: float = 1.0,
    bar_select: int = 8,
    select_lambda: float = 0.1,
    skel_adherence_w: float = 1.5,
    seed: int = 0,
    bd: dict | None = None,
    motif_timing_weight: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Elaborate beat skeleton (B, nv) into full 16th-note grid (n_samples, n_steps, nv).

    Uses anticipatory interleaving: [SKEL bar k] [SKEL bar k+1] before [MUSIC bar k].
    """
    bd_base = bd or piece_beat_data(p)
    # Build a working beat-data dict with the supplied skeleton
    bd_use = {**bd_base, "skel_tok": skel_tok.astype(np.int64), "skel_attr": skel_attr.astype(np.int64)}
    n, nv = int(p["n_steps"]), int(p["nv"])
    order = diminution_order(nv, model.voice_order)
    bass_first = model.voice_order == "bass_first"
    inv_order = np.argsort(order)
    bar_beats = bd_use["bar_beats"]
    starts, ends = bd_use["starts"], bd_use["ends"]
    n_bars = len(bar_beats)
    K = max(1, int(bar_select))
    n_out = n_samples
    n_tot = n_out * K
    rest, hold = STOI["REST"], STOI["HOLD"]
    tonic = int(p["tonic"])
    use_plan = bool(p.get("has_plan"))

    # Forced 16th tokens (subject entries, pedals, exposition pre-entry silence)
    forced = forced_tokens_for_piece(p)

    # Path 1: Per-bar per-voice complementary rhythmic roles when supported by model
    nf_spec = {k: emb.num_embeddings for k, emb in model.next_feat.items()}
    has_rrole = "rhythm_role" in nf_spec
    if has_rrole:
        rrole_s = p["rhythm_role"] if "rhythm_role" in p else plan_complementary_rhythm_roles(p, bd_use, forced)
        p_chunk = {**p, "rhythm_role": rrole_s}
    else:
        rrole_s = None
        p_chunk = p

    # Prefix
    pre = prefix_tokens(p, tonic, use_plan)
    pre_seg = [SEG["prefix"]] * len(pre)
    if use_plan and p.get("subject") is not None:
        subj = [int(t) for t in p["subject"]]
        pre += [STOI["SUBJ"]] + subj + [STOI["/SUBJ"]]
        pre_seg += [SEG["subject"]] * (len(subj) + 2)
    pre += [STOI["<SEP>"]]
    pre_seg += [SEG["prefix"]]
    Lp = len(pre)
    pre_tok = np.array(pre, dtype=np.int64)
    pre_attr = np.zeros(Lp, dtype=np.int64)
    pre_cf = {k: np.zeros(Lp, dtype=np.int64) for k in CUR_FEATURES}
    pre_cf["seg"][:] = pre_seg
    pre_nf = {k: np.zeros(Lp, dtype=np.int64) for k in nf_spec}

    # Precompute all bar [SKEL] chunks and [MUSIC] feature templates
    skel_chunks = [_bar_skel_chunk(p_chunk, bd_use, k, plan=True, voice_order=model.voice_order,
                                   next_features=nf_spec, use_rrole=has_rrole) for k in range(n_bars)]
    music_chunks = [_bar_music_chunk(p_chunk, bd_use, k, plan=True, voice_order=model.voice_order,
                                     next_features=nf_spec, use_rrole=has_rrole) for k in range(n_bars)]

    # Rule checker & ParallelMask setup (owner's standing hard safety rules only!)
    beat_steps = int(bd_use["beat_steps"])
    pm = ParallelMask(n_tot, nv, beat_steps)
    pm.strict = True
    pm.hidden5 = True
    pm.diss_rules = True
    pm.harsh = True
    pm.pedal = p["pedal"] if "pedal" in p else None
    key_abs = None
    if "key" in p:
        key_abs = [((tonic + (int(kk) - 1) // 2) % 12, bool((int(kk) - 1) % 2)) if kk > 0
                   else (tonic, p["mode"] == "minor") for kk in p["key"]]
        pm.key_at = key_abs
    # Stage 1.5 chord discipline in Stage 3: triad_at (every leap lands on planned triad tone!),
    # key_bias + scale_penalty + chord_bias + beat_chord_bias, and fixed_res!
    has_chords = "chord" in p and bool((p["chord"] >= 2).any())
    plan_chord_s = [None] * n
    plan_triad_s = [None] * n
    plan_sev_s = [None] * n
    plan_dom7_s = [False] * n
    plan_bass_s = [None] * n
    if has_chords:
        for ss in range(n):
            cc = int(p["chord"][ss])
            if cc >= 2:
                qi = (cc - 2) // 12
                rr = (cc - 2) % 12
                if qi < len(QUAL_NAMES):
                    qn_ss = QUAL_NAMES[qi]
                    ivs = QUALS[qn_ss]
                    cp_ss = {(tonic + rr + t) % 12 for t in ivs}
                    tp_ss = {(tonic + rr + t) % 12 for t in ivs[:3]}
                    plan_chord_s[ss] = cp_ss
                    plan_triad_s[ss] = tp_ss
                    if len(cp_ss) >= 4 and len(tp_ss) == 3:
                        plan_sev_s[ss] = cp_ss - tp_ss
                        plan_dom7_s[ss] = (qn_ss == "dom7")
        pm.triad_at = plan_triad_s
        pm.chord_pcs_at = plan_chord_s
        pm.chord_seventh_at = plan_sev_s
    if "bass" in p and bool((p["bass"] >= 2).any()):
        for ss in range(n):
            bc_s = int(p["bass"][ss])
            if bc_s >= 2:
                plan_bass_s[ss] = (tonic + bc_s - 2) % 12
    plan_key_s = [None] * n
    if key_abs is not None:
        for ss in range(n):
            kt_s, kmin_s = key_abs[ss]
            sc_ivs = (0, 2, 3, 5, 7, 8, 9, 10, 11) if kmin_s else (0, 2, 4, 5, 7, 9, 11)
            plan_key_s[ss] = {(kt_s + x) % 12 for x in sc_ivs}
    next_beat_chord_s = [None] * n
    starts_list = [int(x) for x in starts]
    if has_chords and starts_list:
        for ss in range(n):
            nb_i = bisect_right(starts_list, ss)
            if nb_i < len(starts_list):
                next_beat_chord_s[ss] = plan_chord_s[starts_list[nb_i]]
    kb_dim = None
    cb_dim = None
    if "key" in p and bool((p["key"] > 0).any()):
        kb_arr = key_bias_table(p) * 1.5 - 3.0 * out_of_key_table(p)
        if has_chords:
            on_beat_mask = np.zeros(n, dtype=np.float32)
            on_beat_mask[starts] = 1.0
            kb_arr = kb_arr + 0.75 * on_beat_mask[:, None] * chord_bias_table(p)
        kb_dim = torch.tensor(kb_arr, device=dev, dtype=torch.float32)
    if has_chords:
        cb_dim = torch.tensor(chord_bias_table(p) * 0.75, device=dev, dtype=torch.float32)

    fixed_res = np.zeros((n, nv), dtype=bool)
    for v in range(nv):
        atts = [(t, MIDI_LO + int(forced[t, v]) - NOTE0) for t in range(n)
                if NOTE0 <= int(forced[t, v]) < NOTE0 + N_NOTES]
        for idx_a, (t_a, m_a) in enumerate(atts):
            end_a = atts[idx_a + 1][0] if idx_a + 1 < len(atts) else n
            nxt_a = atts[idx_a + 1][1] if idx_a + 1 < len(atts) else None
            if nxt_a is None or abs(nxt_a - m_a) > 2 or nxt_a == m_a:
                fixed_res[t_a:end_a, v] = forced[t_a:end_a, v] >= 0

    # Next forced pitch lookahead (avoid >octave jump into written-in notes)
    next_forced = np.full((n, nv), -1, dtype=np.int16)
    for v in range(nv):
        for s in range(n):
            if forced[s, v] >= NOTE0:
                m_f = MIDI_LO + int(forced[s, v]) - NOTE0
                a0 = max(0, s - beat_steps)
                for ss in range(a0, s):
                    if forced[ss, v] < 0 and next_forced[ss, v] < 0:
                        next_forced[ss, v] = m_f

    final_chord = p.get("final_chord")
    fc_third_s3 = _final_chord_third_pc(final_chord)
    cad_dom_lt_b3, cad_res_b3 = _cadence_beat_maps(p, starts, tonic)
    cad_dom_lt_s = {int(starts[bi_d]): val for bi_d, val in cad_dom_lt_b3.items() if bi_d < len(starts)}
    cad_res_s = {int(starts[bi_r]): val for bi_r, val in cad_res_b3.items() if bi_r < len(starts)}
    meta = piece_meta_v2(p)
    grid = np.full((n_tot, n, nv), rest, dtype=np.int64)
    grid[:, :prompt_steps] = p["grid"][:prompt_steps]

    # Warm up ParallelMask on prompt
    for s in range(prompt_steps):
        if s > 0:
            pm.start_step(grid[:, s - 1], s)
        for v in range(nv):
            for i in range(n_tot):
                pm.decide(i, v, int(grid[i, s, v]))

    # Step -> beat index map for skeleton adherence & sustain coordination
    step_to_beat = {}
    beat_of_step = np.zeros(n, dtype=np.int64)
    for bi in range(len(starts)):
        step_to_beat[int(starts[bi])] = bi
        beat_of_step[int(starts[bi]):int(ends[bi])] = bi

    # Optional soft motivic variation hints: (step, voice) -> ("note", midi, w) or ("hold", w)
    step_hints: dict[tuple[int, int], tuple] = {}
    for h in p.get("motif_hints") or []:
        s0_h, dur_h, v_h, m_h = int(h["step"]), int(h["dur"]), int(h["voice"]), int(h["midi"])
        w_h = float(h.get("weight", 2.6))
        if 0 <= s0_h < n and 0 <= v_h < nv and MIDI_LO <= m_h <= MIDI_HI:
            step_hints[(s0_h, v_h)] = ("note", m_h, w_h)
            for ss_h in range(s0_h + 1, min(n, s0_h + dur_h)):
                if (ss_h, v_h) not in step_hints:
                    step_hints[(ss_h, v_h)] = ("hold", m_h, 0.65 * w_h)

    # Optional polyphonic sequence map for Stage 3: (s, v) -> (src_s, deg_shift, is_stm_start)
    # When Stage 1.5 generates free episode harmony, only run polyphonic sequence copying
    # inside `locked_sequence` episodes (whose chords & voices transpose together in lockstep!).
    locked_seq_ranges_3 = [
        (int(sec["start"]), int(sec["end"]))
        for sec in (p.get("form", {}).get("sections") or [])
        if sec.get("locked_sequence")
    ]
    free_ep_harm_3 = bool(p.get("form", {}).get("free_episode_harmony"))
    expo_end_step_s3 = max(
        (int(sec["end"]) for sec in (p.get("form", {}).get("sections") or []) if sec.get("type") == "exposition"),
        default=prompt_steps,
    )
    in_entry_step_s3 = np.zeros(n, dtype=bool)
    first_in_end_s3: dict[int, int] = {}
    if p.get("form") and p["form"].get("entries"):
        S_exp3 = int(p["form"].get("subject_steps", 0))
        first_in_s3: dict[int, int] = {}
        for e_f3 in p["form"]["entries"]:
            vv_f3 = int(e_f3["voice"])
            st_f3 = int(e_f3["start"])
            in_entry_step_s3[max(0, st_f3):min(n, st_f3 + S_exp3)] = True
            if vv_f3 not in first_in_s3 or st_f3 < first_in_s3[vv_f3]:
                first_in_s3[vv_f3] = st_f3
                first_in_end_s3[vv_f3] = st_f3 + S_exp3
    dim_seq_at: dict[tuple[int, int], tuple[int, int, bool]] = {}
    for seq in p.get("poly_sequences") or []:
        a_s = int(seq["start"])
        if free_ep_harm_3 and not any(lo <= a_s < hi for lo, hi in locked_seq_ranges_3):
            continue
        U_s = int(seq["unit"])
        k_s = int(seq["statements"])
        d_s = int(seq["deg_step"])
        vs_s = [int(vv) for vv in seq["voices"]]
        liq = bool(seq.get("liquidate_last"))
        for j in range(1, k_s):
            seg_a = a_s + j * U_s
            seg_b = min(n, a_s + (j + 1) * U_s)
            if liq and j == k_s - 1:
                seg_b = min(n, seg_a + max(beat_steps, U_s // 2))
            for ss_q in range(seg_a, seg_b):
                src_s = ss_q - j * U_s
                if src_s < 0:
                    continue
                for vv in vs_s:
                    if 0 <= vv < nv and forced[ss_q, vv] < 0:
                        dim_seq_at[(ss_q, vv)] = (src_s, j * d_s, ss_q == seg_a)

    # Countersubject source span (Entry 2) and restatement map for Stage 3
    cs_span_s3 = cs_source_span(p)
    dim_copy_at: dict[tuple[int, int], tuple[int, int, int, bool]] = {}
    dim_copy_seg: dict[tuple[int, int], int] = {}
    dim_copy_meta: list[dict] = []
    for ci_q, q in enumerate(p.get("copies") or []):
        tv_q = int(q["voice"])
        sv_q = int(q["src_voice"])
        s0_q = int(q["start"])
        src0_q = int(q["src_start"])
        L_q = int(q["length"])
        sh_q = int(q["shift"])
        steps_q = []
        for off_q in range(L_q):
            sq = s0_q + off_q
            src_sq = src0_q + off_q
            if 0 <= src_sq < sq < n and 0 <= tv_q < nv and 0 <= sv_q < nv and forced[sq, tv_q] < 0:
                dim_copy_at[(sq, tv_q)] = (src_sq, sv_q, sh_q, off_q == 0)
                dim_copy_seg[(sq, tv_q)] = ci_q
                steps_q.append((src_sq, sq))
        dim_copy_meta.append({"voice": tv_q, "src_voice": sv_q, "shift": sh_q, "steps": steps_q})
    dim_forced_at: dict[tuple[int, int], int] = {}
    if dim_copy_meta:
        # Sounding forced pitch at every step for crossing-free CS octave selection
        cur_f = [-1] * nv
        for sf_i in range(n):
            for wf in range(nv):
                tf = int(forced[sf_i, wf])
                if tf < 0 or tf == rest:
                    cur_f[wf] = -1
                elif NOTE0 <= tf < NOTE0 + N_NOTES:
                    cur_f[wf] = MIDI_LO + tf - NOTE0
                if cur_f[wf] >= 0:
                    dim_forced_at[(sf_i, wf)] = cur_f[wf]
    dim_copy_shifts: list[dict[int, int]] = [{} for _ in range(n_tot)]

    def _dim_resolve_shift(i_cand: int, s_cur: int, v_cur: int) -> int:
        ci_q = dim_copy_seg[(s_cur, v_cur)]
        cached = dim_copy_shifts[i_cand].get(ci_q)
        if cached is not None:
            return cached
        mq = dim_copy_meta[ci_q]
        sv_q = mq["src_voice"]
        src_p = []
        for src_sq, dst_sq in mq["steps"]:
            tk_q = int(grid[i_cand, src_sq, sv_q])
            if NOTE0 <= tk_q < NOTE0 + N_NOTES:
                src_p.append((src_sq, dst_sq, MIDI_LO + tk_q - NOTE0))
        sh_opt = cs_best_octave_shift(src_p, p, mq["shift"], mq["voice"], dim_forced_at, nv)
        dim_copy_shifts[i_cand][ci_q] = sh_opt
        return sh_opt

    # Baroque Fortspinnung (self-motivic 1-beat figure memory per candidate & voice)
    # Each voice remembers its own clean free 1-beat figures from the last 4 bars
    # and organically reuses them on subsequent free beats (strictly inside hard masks!).
    voice_figs: list[list[list[tuple[int, list[tuple[int, int]]]]]] = [
        [[] for _ in range(nv)] for _ in range(n_tot)
    ]
    active_fig: list[list[tuple[int, dict[int, int]] | None]] = [
        [None for _ in range(nv)] for _ in range(n_tot)
    ]
    bar_beats_cnt = max(1, int(bar_beats[0][1] - bar_beats[0][0])) if bar_beats else 2

    ctx = model.ctx
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    stats = {"decisions": 0, "forced": 0, "seq_copied": 0, "beat_skel_match": 0, "beat_skel_total": 0,
             "melodic_relaxed": 0, "bar_select": K, "backtracks": 0}

    use_cfg = skel_guidance > 1.0 + 1e-6

    def build_window(bar_k: int, cur_s: int, cur_v: int, include_skel: bool):
        """Assemble causal input window up to (cur_s, cur_v) inside bar_k, fitting <= ctx."""
        b0_k, b1_k = bar_beats[bar_k]
        s0_k = int(starts[b0_k])
        # Partial music of bar_k already decided: steps [s0_k .. cur_s] up to cur_v
        rel_len = (cur_s - s0_k) * nv + inv_order[cur_v]  # tokens already decided in bar_k

        # Work backwards from bar_k adding complete prior bars until we fill ctx
        # Always include: prefix + [SKEL bar_k] + [SKEL bar_k+1] + partial [MUSIC bar_k]
        tail_chunks = []  # in reverse chronological order

        # Current bar partial music + target next_feat for (cur_s, cur_v)
        mc_k = music_chunks[bar_k]
        tail_chunks.append(("music", bar_k, rel_len))
        used = Lp + rel_len

        if include_skel:
            if bar_k + 1 < n_bars:
                used += len(skel_chunks[bar_k + 1][0])
            used += len(skel_chunks[bar_k][0])

        # Include as many previous bars (music, plus recent skel) as fit in ctx
        prev_bars = []
        for kb in range(bar_k - 1, -1, -1):
            m_len = len(music_chunks[kb][0])
            s_len = len(skel_chunks[kb][0]) if (include_skel and kb >= bar_k - 4) else 0
            if used + m_len + s_len > ctx:
                break
            prev_bars.append((kb, s_len > 0))
            used += m_len + s_len
        prev_bars.reverse()

        # Assemble chronologically:
        #   prefix -> (for each prev bar: [SKEL if included] + [MUSIC]) ->
        #   [SKEL bar_k if not already emitted] -> [SKEL bar_k+1] -> [MUSIC bar_k : rel_len]
        tok_list = [np.broadcast_to(pre_tok, (n_tot, Lp))]
        attr_list = [np.broadcast_to(pre_attr, (n_tot, Lp))]
        cf_list = [pre_cf]
        nf_list = [pre_nf]

        emitted_skel = set()
        for kb, want_sk in prev_bars:
            if want_sk and kb not in emitted_skel:
                sc = skel_chunks[kb]
                tok_list.append(np.broadcast_to(sc[0], (n_tot, len(sc[0]))))
                attr_list.append(np.broadcast_to(sc[1], (n_tot, len(sc[1]))))
                cf_list.append(sc[2])
                nf_list.append(sc[3])
                emitted_skel.add(kb)
            if want_sk and kb + 1 <= bar_k and (kb + 1) not in emitted_skel:
                sc1 = skel_chunks[kb + 1]
                tok_list.append(np.broadcast_to(sc1[0], (n_tot, len(sc1[0]))))
                attr_list.append(np.broadcast_to(sc1[1], (n_tot, len(sc1[1]))))
                cf_list.append(sc1[2])
                nf_list.append(sc1[3])
                emitted_skel.add(kb + 1)
            mc = music_chunks[kb]
            sb0, sb1 = bar_beats[kb]
            ms0, ms1 = int(starts[sb0]), int(ends[sb1 - 1])
            mtok = grid[:, ms0:ms1, :][:, :, order].reshape(n_tot, -1)
            tok_list.append(mtok)
            attr_list.append(np.zeros_like(mtok))
            cf_list.append(mc[2])
            nf_list.append(mc[3])

        if include_skel and bar_k not in emitted_skel:
            sc = skel_chunks[bar_k]
            tok_list.append(np.broadcast_to(sc[0], (n_tot, len(sc[0]))))
            attr_list.append(np.broadcast_to(sc[1], (n_tot, len(sc[1]))))
            cf_list.append(sc[2])
            nf_list.append(sc[3])
            emitted_skel.add(bar_k)
        if include_skel and bar_k + 1 < n_bars and (bar_k + 1) not in emitted_skel:
            sc1 = skel_chunks[bar_k + 1]
            tok_list.append(np.broadcast_to(sc1[0], (n_tot, len(sc1[0]))))
            attr_list.append(np.broadcast_to(sc1[1], (n_tot, len(sc1[1]))))
            cf_list.append(sc1[2])
            nf_list.append(sc1[3])

        if rel_len > 0:
            sb0, sb1 = bar_beats[bar_k]
            ms0 = int(starts[sb0])
            mtok = grid[:, ms0:cur_s + 1, :][:, :, order].reshape(n_tot, -1)[:, :rel_len]
            tok_list.append(mtok)
            attr_list.append(np.zeros_like(mtok))
            cf_list.append({fk: fv[:rel_len] for fk, fv in mc_k[2].items()})
            nf_list.append({fk: fv[:rel_len] for fk, fv in mc_k[3].items()})

        x_np = np.concatenate(tok_list, axis=1)
        xa_np = np.concatenate(attr_list, axis=1)
        cf_all = {fk: np.concatenate([c[fk] for c in cf_list]) for fk in CUR_FEATURES}
        # For next_fx: position i gets nf[i+1], and the final position gets target (cur_s, cur_v)!
        nf_cat = {fk: np.concatenate([c[fk] for c in nf_list]) for fk in nf_spec}
        nf_shifted = {}
        for fk in nf_spec:
            tgt_val = np.array([mc_k[3][fk][rel_len]], dtype=np.int64)
            nf_shifted[fk] = np.concatenate([nf_cat[fk][1:], tgt_val])

        T = x_np.shape[1]
        if T > ctx:
            x_np = x_np[:, -ctx:]
            xa_np = xa_np[:, -ctx:]
            cf_all = {fk: fv[-ctx:] for fk, fv in cf_all.items()}
            nf_shifted = {fk: fv[-ctx:] for fk, fv in nf_shifted.items()}

        x_t = torch.tensor(x_np, device=dev)
        xa_t = torch.tensor(xa_np, device=dev)
        cfx_t = {fk: torch.tensor(fv, device=dev).unsqueeze(0).expand(n_tot, -1) for fk, fv in cf_all.items()}
        nfx_t = {fk: torch.tensor(fv, device=dev).unsqueeze(0).expand(n_tot, -1) for fk, fv in nf_shifted.items()}
        return x_t, xa_t, cfx_t, nfx_t

    def skel_adherence_cost(g_one: np.ndarray, b0_k: int, b1_k: int) -> float:
        """Penalty if generated bar drifts from the planned beat skeleton on beat onsets."""
        cost = 0.0
        for bi in range(b0_k, b1_k):
            s0 = int(starts[bi])
            if s0 < prompt_steps:
                continue
            for v in range(nv):
                if (s0, v) in dim_copy_at:
                    continue
                target_t = int(skel_tok[bi, v])
                target_a = int(skel_attr[bi, v])
                # Find sounding pitch at s0
                cur_t = int(g_one[s0, v])
                if cur_t == hold:
                    prev = g_one[:s0, v]
                    hits = np.flatnonzero((prev >= NOTE0) & (prev < NOTE0 + N_NOTES))
                    snd_t = int(prev[hits[-1]]) if len(hits) else rest
                    is_held = True
                else:
                    snd_t = cur_t
                    is_held = False
                if target_t == rest:
                    if snd_t != rest:
                        cost += 0.5
                else:
                    mode = (target_a - 1) // 2 if target_a >= 1 else 0
                    if mode == 2:
                        # OFF_BEAT entry: expect target pitch somewhere in [s0+1, ends[bi])
                        seg = g_one[s0:int(ends[bi]), v]
                        if target_t not in seg:
                            cost += 1.0
                    else:
                        if snd_t != target_t:
                            cost += 1.0
                        if mode == 1 and not is_held:
                            cost += 1.5  # missed prepared suspension/tie
            # Anti-homorhythm bar score: penalize 3+ simultaneous fresh attacks on non-cadential beats,
            # reward beats where >=1 voice sustains across the beat while another moves
            is_cad_b = (final_chord is not None and s0 >= final_chord["from"]) or (
                "to_cad" in p and int(p["to_cad"][s0]) <= 2
            )
            if not is_cad_b:
                n_att_b = sum(1 for v in range(nv) if NOTE0 <= int(g_one[s0, v]) < NOTE0 + N_NOTES)
                n_hld_b = sum(1 for v in range(nv) if int(g_one[s0, v]) == hold)
                if n_att_b >= 3:
                    cost += 1.2 * (n_att_b - 2)
                if n_hld_b >= 1 and 1 <= n_att_b <= 2:
                    cost -= 0.6
        # Penalize free-voice same-pitch re-attacks (both short and after sustain!)
        s0_bar = int(starts[b0_k])
        s1_bar = int(ends[b1_k - 1])
        for v in range(nv):
            # Track pitch sounding just before bar start
            cur_p, cur_dur = -1, 0
            if s0_bar > 0:
                prev_col = g_one[:s0_bar, v]
                for ss in range(s0_bar - 1, -1, -1):
                    tt = int(prev_col[ss])
                    if tt == hold:
                        cur_dur += 1
                    elif NOTE0 <= tt < NOTE0 + N_NOTES:
                        cur_p = tt
                        cur_dur += 1
                        break
                    else:
                        break
            prev_p2 = -1
            for ss in range(max(s0_bar, prompt_steps), s1_bar):
                tt = int(g_one[ss, v])
                if NOTE0 <= tt < NOTE0 + N_NOTES:
                    if forced[ss, v] < 0 and tt == cur_p:
                        cost += 3.5 if cur_dur >= beat_steps else 2.2
                    # Out-of-key free attack not in planned chord
                    if forced[ss, v] < 0 and plan_key_s[ss] is not None:
                        pc_t = (MIDI_LO + tt - NOTE0) % 12
                        cp_s = plan_chord_s[ss]
                        if pc_t not in plan_key_s[ss] and (cp_s is None or pc_t not in cp_s):
                            cost += 4.5
                    # Stepwise flow & Bach leap discipline in bar selection
                    if forced[ss, v] < 0 and cur_p >= NOTE0 and tt != cur_p:
                        d_s = tt - cur_p
                        gap_s = abs(d_s)
                        if 1 <= gap_s <= 2:
                            cost -= 0.15
                        elif gap_s == 10 or gap_s == 6:
                            cost += 2.5
                        elif gap_s >= 7 and v < nv - 1:
                            cost += 1.0
                        if prev_p2 >= NOTE0:
                            d0_s = cur_p - prev_p2
                            if abs(d0_s) > 2 and gap_s > 2 and (d_s > 0) == (d0_s > 0):
                                cost += 2.5
                            elif abs(d0_s) >= 5 and not (1 <= gap_s <= 2 and (d_s > 0) != (d0_s > 0)):
                                cost += 1.0
                    if tt != cur_p and cur_p >= NOTE0:
                        prev_p2 = cur_p
                    cur_p, cur_dur = tt, 1
                elif tt == hold:
                    cur_dur += 1
                else:
                    # Unplanned REST inside a planned sounding beat (or any gap in an entered exposition voice!)
                    bi_r = int(beat_of_step[ss])
                    if forced[ss, v] < 0 and ss < expo_end_step_s3 and ss >= first_in_end_s3.get(v, n):
                        cost += 8.0
                    elif forced[ss, v] < 0 and int(skel_tok[bi_r, v]) >= NOTE0 and int(skel_attr[bi_r, v]) in (1, 2, 3, 4):
                        cost += 2.8
                    cur_p, cur_dur = -1, 0
        # Harmonic cleanliness cost across the bar: penalize harsh m2/M7 clashes & non-chord beat attacks
        snd_bar = np.full((s1_bar - s0_bar, nv), -1, dtype=np.int16)
        for v in range(nv):
            cp = -1
            for ss in range(s0_bar):
                tt = int(g_one[ss, v])
                if tt == rest:
                    cp = -1
                elif NOTE0 <= tt < NOTE0 + N_NOTES:
                    cp = MIDI_LO + tt - NOTE0
            for ss in range(s0_bar, s1_bar):
                tt = int(g_one[ss, v])
                if tt == rest:
                    cp = -1
                elif NOTE0 <= tt < NOTE0 + N_NOTES:
                    cp = MIDI_LO + tt - NOTE0
                snd_bar[ss - s0_bar, v] = cp
        for ss in range(max(s0_bar, prompt_steps), s1_bar):
            idx_s = ss - s0_bar
            on_b = ss in step_to_beat
            live_s = [int(snd_bar[idx_s, v]) for v in range(nv) if snd_bar[idx_s, v] >= 0]
            if nv >= 2 and len(live_s) <= 1:
                cost += 5.0 if on_b else 2.0
            for a_i in range(len(live_s)):
                for b_i in range(a_i + 1, len(live_s)):
                    if not on_b and abs(live_s[a_i] - live_s[b_i]) % 12 in (1, 11):
                        cost += 1.2
            if on_b and plan_chord_s[ss] is not None:
                if plan_bass_s[ss] is not None and live_s:
                    low_m_s = min(live_s)
                    if (low_m_s % 12) != plan_bass_s[ss]:
                        cost += 2.5
        # Post-exposition Baroque motor-rhythm (entry-aware!) & sequence-fidelity bar score
        if s0_bar >= expo_end_step_s3 and (final_chord is None or s0_bar < final_chord["from"]):
            for bi_m in range(b0_k, b1_k):
                bs_m, be_m = int(starts[bi_m]), int(ends[bi_m])
                if be_m <= prompt_steps:
                    continue
                is_ped_m = ("pedal" in p and int(p["pedal"][bs_m]) == 2)
                in_ent_m = bool(in_entry_step_s3[bs_m])
                n_act_m = sum(
                    1 for v in range(nv)
                    if int(((g_one[bs_m:be_m, v] >= NOTE0) & (g_one[bs_m:be_m, v] < NOTE0 + N_NOTES)).sum()) >= 2
                )
                if n_act_m == 0:
                    cost += 3.5  # frozen beat (Bach has 0-3% frozen beats!)
                elif (not in_ent_m) and n_act_m >= 2:
                    cost -= 0.8  # lively polyphonic counterpoint in episodes!
                elif in_ent_m and n_act_m >= 3:
                    cost += 1.2  # keep subject entries uncluttered (don't run 3+ voices simultaneously!)
                # Penalize long sustained non-pedal holds >= 6 sixteenths (in episodes)
                if not in_ent_m:
                    for v in range(nv):
                        if is_ped_m and v == nv - 1:
                            continue
                        if (g_one[bs_m:be_m, v] == hold).all() and bs_m >= 2 and int(g_one[bs_m - 1, v]) == hold:
                            cost += 1.4
        # Reward crisp polyphonic sequence fidelity inside locked_sequence bars!
        for ss_q in range(max(s0_bar, prompt_steps), s1_bar):
            for v in range(nv):
                if (ss_q, v) in dim_seq_at:
                    src_q, d_q, _ = dim_seq_at[(ss_q, v)]
                    t_src = int(g_one[src_q, v])
                    t_cur = int(g_one[ss_q, v])
                    if t_src == hold and t_cur == hold:
                        cost -= 0.25
                    elif NOTE0 <= t_src < NOTE0 + N_NOTES and NOTE0 <= t_cur < NOTE0 + N_NOTES:
                        m_exp_b = _diatonic(MIDI_LO + t_src - NOTE0, d_q, p, ss_q)
                        m_cur_b = MIDI_LO + t_cur - NOTE0
                        if abs(m_cur_b - m_exp_b) <= 1:
                            cost -= 0.6
                        else:
                            cost += 1.0
                    elif (t_src >= NOTE0) != (t_cur >= NOTE0):
                        cost += 0.9
        # Anti-loop (zero-shift lag k=3..12) & bar-to-bar pitch-band stasis score!
        # Catches B-A-G-A|B-A-G-A AND abcdedcb|abcdedcb while sparing transposed sequences!
        bar_len_s3 = max(1, s1_bar - s0_bar)
        prev_bar_s0 = max(prompt_steps, s0_bar - bar_len_s3)
        is_ped_bar = ("pedal" in p and bool((p["pedal"][s0_bar:s1_bar] == 2).any()))
        in_seq_bar = any((ss_chk, vv_chk) in dim_seq_at for ss_chk in range(s0_bar, s1_bar) for vv_chk in range(nv))
        if not in_seq_bar and (final_chord is None or s0_bar < final_chord["from"]):
            for v in range(nv):
                if is_ped_bar and v == nv - 1:
                    continue
                cur_atts = [
                    MIDI_LO + int(g_one[ss_l, v]) - NOTE0
                    for ss_l in range(max(s0_bar, prompt_steps), s1_bar)
                    if forced[ss_l, v] < 0 and NOTE0 <= int(g_one[ss_l, v]) < NOTE0 + N_NOTES
                ]
                prev_atts = [
                    MIDI_LO + int(g_one[ss_l, v]) - NOTE0
                    for ss_l in range(prev_bar_s0, s0_bar)
                    if forced[ss_l, v] < 0 and NOTE0 <= int(g_one[ss_l, v]) < NOTE0 + N_NOTES
                ]
                comb_atts = prev_atts + cur_atts
                if len(comb_atts) >= 6:
                    cost += 2.2 * _zero_shift_periodic_loops(comb_atts, max_lag=12)
                # Sliding narrow-cage detector: catches aperiodic oscillation like
                # E4-F#4-E4-D#4-E4-F#4-D#4-E4-F#4-E4-D#4-E4 while sparing 4-6 note trills!
                if len(comb_atts) >= 8:
                    cage_hits = 0
                    for wi in range(len(comb_atts) - 7):
                        w8 = comb_atts[wi : wi + 8]
                        if (max(w8) - min(w8)) <= 3:
                            cage_hits += 1
                    if cage_hits > 0:
                        cost += min(9.0, 2.5 * cage_hits)
                if len(comb_atts) >= 10:
                    cage10 = 0
                    for wi in range(len(comb_atts) - 9):
                        w10 = comb_atts[wi : wi + 10]
                        if (max(w10) - min(w10)) <= 4:
                            cage10 += 1
                    if cage10 > 0:
                        cost += min(8.0, 2.2 * cage10)
                if len(prev_atts) >= 2 and len(cur_atts) >= 2:
                    d_mn = abs(float(np.mean(cur_atts)) - float(np.mean(prev_atts)))
                    if d_mn < 1.2 and abs(min(cur_atts) - min(prev_atts)) <= 1 and abs(max(cur_atts) - max(prev_atts)) <= 1:
                        cost += 2.6
                    elif 1.5 <= d_mn <= 6.5:
                        cost -= 0.5
        return cost

    fixed = forced >= 0

    def _snap_pm():
        return (
            pm.pitch.copy(), pm.onset.copy(), pm.new.copy(), pm.prev2.copy(),
            pm.oblig.copy(), pm.oblig_hard.copy(), pm.sev_target.copy(),
            pm.lastp.copy(), pm.rest_from.copy(), pm.s,
        )

    def _restore_pm(sn):
        (pm.pitch[:], pm.onset[:], pm.new[:], pm.prev2[:],
         pm.oblig[:], pm.oblig_hard[:], pm.sev_target[:],
         pm.lastp[:], pm.rest_from[:], pm.s) = (
            sn[0].copy(), sn[1].copy(), sn[2].copy(), sn[3].copy(),
            sn[4].copy(), sn[5].copy(), sn[6].copy(),
            sn[7].copy(), sn[8].copy(), sn[9],
        )

    # Generate bar by bar with 1-bar dead-end backtracking!
    # Histories at committed bar boundaries. Retrying a bar starts from
    # the same prefix, independent of any candidate rejected on the first pass.
    motif_starts = {}
    if K > 1 and motif_timing_weight:
        num, den = meta["meter"]
        prefix = MotifHistory(nv, 16 * num // den)
        prefix.observe(p["grid"][:prompt_steps])
        motif_starts[prompt_steps] = [prefix] * n_out
    stats["motif_selection_changes"] = 0
    bar_snaps: dict[int, tuple] = {}
    bar_bt_cnt: dict[int, int] = {}
    first_gen_bar = None
    bar_k = 0
    while bar_k < n_bars:
        b0_k, b1_k = bar_beats[bar_k]
        s0_k, s1_k = int(starts[b0_k]), int(ends[b1_k - 1])
        if s1_k <= prompt_steps:
            bar_k += 1
            continue
        if first_gen_bar is None:
            first_gen_bar = bar_k
        if K > 1:
            bar_snaps[bar_k] = (
                grid[:, :max(s0_k, prompt_steps)].copy(),
                _snap_pm(),
                [[list(vf_v) for vf_v in vf_i] for vf_i in voice_figs],
                [[af_v for af_v in af_i] for af_i in active_fig],
            )
        lp_bar = np.zeros(n_tot, dtype=np.float64)
        bar_dead_ends = np.zeros(n_tot, dtype=np.int32)

        for s in range(max(s0_k, prompt_steps), s1_k):
            if s > 0:
                pm.start_step(grid[:, s - 1], s)
            pm.forced_row = forced[s]
            # CRITICAL: Pre-populate pm.new for ALL forced voices (including lower voices w > v!)
            # BEFORE generating any free voice at step s, so ParallelMask (parallels, hidden 5ths,
            # crossing, harsh clashes, doubled LT, cross-relations, forced leaps) sees them all!
            for w_f in range(nv):
                ft_w = int(forced[s, w_f])
                if ft_w >= 0:
                    grid[:, s, w_f] = ft_w
                    for i in range(n_tot):
                        pm.decide(i, w_f, ft_w)
            for v in order:
                ft = int(forced[s, v])
                if ft >= 0:
                    stats["forced"] += 1
                    continue

                # True polyphonic sequence copy across all active voices (PER-CANDIDATE, vetted by ParallelMask!)
                seq_soft_target = None
                seq_soft_hold = None
                ok_seq = None
                cand_seq = None
                if (s, v) in dim_seq_at:
                    src_s, d_shift, is_start_q = dim_seq_at[(s, v)]
                    ok_seq = np.zeros(n_tot, dtype=bool)
                    cand_seq = np.full(n_tot, -1, dtype=np.int64)
                    seq_soft_target = np.full(n_tot, -1, dtype=np.int64)
                    seq_soft_hold = np.zeros(n_tot, dtype=bool)
                    cp_seq = plan_chord_s[s]
                    for i in range(n_tot):
                        t0 = int(grid[i, src_s, v])
                        # Find actual sounding pitch at src_s (for seam attacks & drift check)
                        t_snd = t0
                        if t_snd == hold:
                            for bk in range(src_s - 1, -1, -1):
                                tb = int(grid[i, bk, v])
                                if tb != hold:
                                    t_snd = tb
                                    break
                        prev_t = int(grid[i, s - 1, v]) if s > 0 else rest
                        if t0 == rest or t_snd == rest:
                            cand = rest
                        elif t0 == hold and not is_start_q and prev_t != rest:
                            # Keep HOLD if voice v is on the shifted pitch (within ±1 accidental snap)!
                            m_exp = _diatonic(MIDI_LO + t_snd - NOTE0, d_shift, p, s)
                            if s in step_to_beat and cp_seq is not None and (m_exp % 12) not in cp_seq:
                                for dm_q in (-1, 1):
                                    if 36 <= m_exp + dm_q <= 86 and ((m_exp + dm_q) % 12) in cp_seq:
                                        m_exp = m_exp + dm_q
                                        break
                            if pm.pitch[i, v] >= 0 and abs(int(pm.pitch[i, v]) - m_exp) <= 1 and (36 <= m_exp <= 86):
                                cand = hold
                                seq_soft_hold[i] = True
                            elif 36 <= m_exp <= 86:
                                cand = NOTE0 + m_exp - MIDI_LO
                            else:
                                continue
                        elif NOTE0 <= t_snd < NOTE0 + N_NOTES:
                            m_new = _diatonic(MIDI_LO + t_snd - NOTE0, d_shift, p, s)
                            # Snap harmonic-minor accidental (±1 semitone) onto planned chord on beats!
                            if s in step_to_beat and cp_seq is not None and (m_new % 12) not in cp_seq:
                                for dm_q in (-1, 1):
                                    if 36 <= m_new + dm_q <= 86 and ((m_new + dm_q) % 12) in cp_seq:
                                        m_new = m_new + dm_q
                                        break
                            if not (36 <= m_new <= 86):
                                continue
                            # Avoid A -> A re-attack across sequence seam (tie cleanly instead)
                            # and avoid A -> short REST -> A!
                            if pm.pitch[i, v] == m_new and not pm.oblig_hard[i, v]:
                                cand = hold
                                seq_soft_hold[i] = True
                            elif pm.pitch[i, v] < 0 and int(pm.lastp[i, v]) == m_new and (s - int(pm.rest_from[i, v])) <= beat_steps:
                                continue
                            else:
                                cand = NOTE0 + m_new - MIDI_LO
                        else:
                            continue

                        # Verify hard safety (no parallel 5ths/8ves, hidden 5ths, >octave leap,
                        # crossing, harsh m2/M7 clash, bare 2-voice beat diss, or wide upper spacing!)
                        is_ped_seq = "pedal" in p and int(p["pedal"][s]) == 2
                        m_eff = None
                        if NOTE0 <= cand < NOTE0 + N_NOTES:
                            c_idx = cand - NOTE0
                            m_c = MIDI_LO + c_idx
                            m_eff = m_c
                            # Never let sequence hard-copy bypass an active dissonance/7th resolution!
                            if not _dim_seq_respects_obligation(
                                int(pm.oblig[i, v]),
                                bool(pm.oblig_hard[i, v]),
                                int(pm.sev_target[i, v]),
                                int(pm.pitch[i, v]),
                                m_c,
                                is_hold=False,
                                on_beat=(s in step_to_beat),
                                triad_pcs=plan_triad_s[s],
                            ):
                                continue
                            seq_soft_target[i] = cand
                            if pm.banned(i, v)[c_idx] or pm.hard_ban(i, v)[c_idx]:
                                continue
                            if pm.pitch[i, v] >= 0 and abs(m_c - int(pm.pitch[i, v])) > 12:
                                continue
                            # Undecided partners in the same sequence will shift together.
                            cross_bad = False
                            for u in range(v):
                                if (s, u) in dim_seq_at and pm.new[i, u] == -2:
                                    continue
                                xu = int(pm.new[i, u]) if pm.new[i, u] != -2 else int(pm.pitch[i, u])
                                if xu >= 0 and m_c > xu:
                                    cross_bad = True
                                    break
                            if not cross_bad:
                                for w in range(v + 1, nv):
                                    if (s, w) in dim_seq_at and pm.new[i, w] == -2:
                                        continue  # w will shift by the same d_shift next!
                                    xw = int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])
                                    if xw >= 0 and m_c < xw:
                                        cross_bad = True
                                        break
                            if cross_bad:
                                continue
                        elif cand == hold and pm.pitch[i, v] >= 0:
                            m_eff = int(pm.pitch[i, v])
                            if not _dim_seq_respects_obligation(
                                int(pm.oblig[i, v]),
                                bool(pm.oblig_hard[i, v]),
                                int(pm.sev_target[i, v]),
                                m_eff,
                                m_eff,
                                is_hold=True,
                                on_beat=(s in step_to_beat),
                                triad_pcs=plan_triad_s[s],
                            ):
                                continue

                        if m_eff is not None:
                            # Vertical dissonance & upper-voice spacing check (for BOTH attacks & HOLDs!)
                            oth_sq = []
                            for w in range(nv):
                                if w == v or (is_ped_seq and w == nv - 1):
                                    continue
                                if (s, w) in dim_seq_at and pm.new[i, w] == -2:
                                    continue
                                xw = int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])
                                if xw >= 0:
                                    oth_sq.append((w, xw))
                            # Ban ANY harsh m2/M7 clash (prevents quarter-note Eb4/D4 & B3/C3 clashes!)
                            if any(abs(m_eff - xw) % 12 in (1, 11) for _, xw in oth_sq):
                                continue
                            # On beat onsets: require copied note to fit Stage 1.5's planned chord
                            # (never stamp a non-chord sequence copy onto a beat!)
                            if s in step_to_beat:
                                if cp_seq is not None and (m_eff % 12) not in cp_seq:
                                    continue
                                if oth_sq:
                                    if len(oth_sq) == 1 and (abs(m_eff - oth_sq[0][1]) % 12 in (2, 5, 6, 10)):
                                        continue
                                    low_sq = min(xw for _, xw in oth_sq)
                                    if m_eff > low_sq and (m_eff - low_sq) % 12 in (1, 2, 5, 6, 10, 11):
                                        if cp_seq is None or (m_eff % 12) not in cp_seq:
                                            continue
                            # Keep adjacent upper voices within 1 octave (VL-8 spacing)
                            if v < nv - 1:
                                if any(w < nv - 1 and abs(w - v) == 1 and abs(m_eff - xw) > 12 for w, xw in oth_sq):
                                    continue
                        cand_seq[i] = cand
                        ok_seq[i] = True
                    if ok_seq.all():
                        grid[:, s, v] = cand_seq
                        for i in range(n_tot):
                            pm.decide(i, v, int(cand_seq[i]))
                        stats["seq_copied"] += n_tot
                        continue

                x_t, xa_t, cfx_t, nfx_t = build_window(bar_k, s, v, include_skel=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    logits = model(x_t, xa_t, cfx_t, nfx_t)[:, -1].float()

                if use_cfg:
                    xu, xau, cfu, nfu = build_window(bar_k, s, v, include_skel=False)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                        lu = model(xu, xau, cfu, nfu)[:, -1].float()
                    logits = lu.log_softmax(-1) + skel_guidance * (logits.log_softmax(-1) - lu.log_softmax(-1))

                # Grammar mask
                mask = torch.full_like(logits, float("-inf"))
                mask[:, rest] = 0.0
                mask[:, NOTE0:NOTE0 + N_NOTES] = 0.0
                prev_row = grid[:, s - 1, v] if s > 0 else np.full(n_tot, rest)
                mask[torch.tensor(prev_row != rest, device=dev), hold] = 0.0

                # Owner's standing hard contrapuntal rules via ParallelMask
                cp_step = plan_chord_s[s]
                cp_step_has_tt = cp_step is not None and any((a - c_pc) % 12 == 6 for a in cp_step for c_pc in cp_step)
                for i in range(n_tot):
                    hb = pm.hard_ban(i, v)
                    # On a 3+ voice beat whose Stage 1.5 planned chord contains a tritone (V7/vii°7),
                    # allow planned chord-tone tritones against an already-sounding forced leap
                    # (never against a fresh entry after rest, and never m2/M7/M2/m7/bass-4th!)
                    if s in step_to_beat and cp_step_has_tt and not pm.oblig_hard[i, v]:
                        now_chk = [int(pm.new[i, w]) if pm.new[i, w] != -2 else (
                            MIDI_LO + int(forced[s, w]) - NOTE0 if NOTE0 <= int(forced[s, w]) < NOTE0 + N_NOTES
                            else int(pm.pitch[i, w])
                        ) for w in range(nv) if w != v]
                        if sum(x >= 0 for x in now_chk) >= 2:
                            low_chk = min([x for x in now_chk if x >= 0], default=10 ** 6)
                            hb_re = np.zeros(N_NOTES, dtype=bool)
                            in_cp_hb = np.isin(pm.cands % 12, list(cp_step))
                            for w in range(nv):
                                if w == v or not (NOTE0 <= int(forced[s, w]) < NOTE0 + N_NOTES):
                                    continue
                                fw_m = MIDI_LO + int(forced[s, w]) - NOTE0
                                pw_m = int(pm.pitch[i, w])
                                if pw_m < 0:
                                    hb_re |= np.isin(np.abs(pm.cands - fw_m) % 12, (1, 2, 6, 10, 11))
                                    hb_re |= (np.minimum(pm.cands, fw_m) <= low_chk) & (np.abs(pm.cands - fw_m) % 12 == 5)
                                elif abs(fw_m - pw_m) > 2:
                                    hb_re |= np.isin(np.abs(pm.cands - fw_m) % 12, (1, 2, 10, 11))
                                    hb_re |= (np.abs(pm.cands - fw_m) % 12 == 6) & (~in_cp_hb)
                                    hb_re |= (np.minimum(pm.cands, fw_m) <= low_chk) & (np.abs(pm.cands - fw_m) % 12 == 5)
                            hb = hb_re
                    if next_forced[s, v] >= 0 and pm.pitch[i, v] >= 0 \
                            and abs(int(pm.pitch[i, v]) - int(next_forced[s, v])) > 12:
                        mask[i, hold] = float("-inf")
                        mask[i, rest] = float("-inf")
                    if next_forced[s, v] >= 0 and pm.pitch[i, v] < 0 and pm.lastp[i, v] >= 0 \
                            and (s - int(pm.rest_from[i, v])) <= beat_steps \
                            and abs(int(pm.lastp[i, v]) - int(next_forced[s, v])) > 12:
                        mask[i, rest] = float("-inf")
                    if pm.oblig_hard[i, v] or pm.oblig[i, v] > 0:
                        mask[i, rest] = float("-inf")
                    if pm.pitch[i, v] >= 0 and hb[pm.pitch[i, v] - MIDI_LO] and pm.forced_leaps(i, v):
                        mask[i, hold] = float("-inf")

                    # Check written entries and leaps in every other voice.
                    forced_clash_pitches = []
                    for w in range(nv):
                        if w == v or not (NOTE0 <= int(forced[s, w]) < NOTE0 + N_NOTES):
                            continue
                        fw_m = MIDI_LO + int(forced[s, w]) - NOTE0
                        pw_m = int(pm.pitch[i, w])
                        if pw_m < 0 or abs(fw_m - pw_m) > 2:
                            forced_clash_pitches.append((w, fw_m, pw_m < 0))
                    if forced_clash_pitches:
                        now_all = [int(pm.new[i, w]) if pm.new[i, w] != -2 else (
                            MIDI_LO + int(forced[s, w]) - NOTE0 if NOTE0 <= int(forced[s, w]) < NOTE0 + N_NOTES
                            else int(pm.pitch[i, w])
                        ) for w in range(nv) if w != v]
                        low_now = min([x for x in now_all if x >= 0], default=10 ** 6)
                        allow_tt_fc = (s in step_to_beat and cp_step_has_tt and sum(x >= 0 for x in now_all) >= 2)
                        in_cp_fc = np.isin(pm.cands % 12, list(cp_step)) if allow_tt_fc else None
                        for w_f, fw_m, is_entry_f in forced_clash_pitches:
                            if allow_tt_fc and not is_entry_f:
                                hb |= np.isin(np.abs(pm.cands - fw_m) % 12, (1, 2, 10, 11))
                                hb |= (np.abs(pm.cands - fw_m) % 12 == 6) & (~in_cp_fc)
                            else:
                                hb |= np.isin(np.abs(pm.cands - fw_m) % 12, (1, 2, 6, 10, 11))
                            hb |= (np.minimum(pm.cands, fw_m) <= low_now) & (np.abs(pm.cands - fw_m) % 12 == 5)
                            if pm.pitch[i, v] >= 0:
                                pv_i = int(pm.pitch[i, v])
                                ic_f = abs(pv_i - fw_m) % 12
                                tt_ok_hold = (allow_tt_fc and not is_entry_f and ic_f == 6 and (pv_i % 12) in cp_step)
                                if (ic_f in (1, 2, 10, 11) or (ic_f == 6 and not tt_ok_hold)
                                        or (ic_f == 5 and min(pv_i, fw_m) <= low_now)):
                                    mask[i, hold] = float("-inf")  # do NOT hold a clash into a forced entry/leap!

                    # Also ban holding a harsh semitone/M7 clash into a beat onset, past an 8th note,
                    # or IMMEDIATELY against a forced voice! Also ban holding a non-chord beat dissonance
                    # that is not a genuine resolving suspension!
                    is_ped_s = "pedal" in p and int(p["pedal"][s]) == 2
                    cp_now = plan_chord_s[s]
                    if pm.pitch[i, v] >= 0 and mask[i, hold] == 0.0:
                        pv_i = int(pm.pitch[i, v])
                        held_steps = s - int(pm.onset[i, v])
                        oth_p = []
                        oth_forced = []
                        oth_nonped = []
                        for w in range(nv):
                            if w == v:
                                continue
                            if pm.new[i, w] != -2:
                                xw = int(pm.new[i, w])
                            elif NOTE0 <= int(forced[s, w]) < NOTE0 + N_NOTES:
                                xw = MIDI_LO + int(forced[s, w]) - NOTE0
                            else:
                                xw = int(pm.pitch[i, w])
                            if xw >= 0:
                                oth_p.append(xw)
                                if forced[s, w] >= 0:
                                    oth_forced.append(xw)
                                if not (is_ped_s and w == nv - 1):
                                    oth_nonped.append(xw)
                        if oth_p:
                            has_harsh = any(abs(pv_i - xw) % 12 in (1, 11) for xw in oth_p)
                            has_harsh_forced = any(abs(pv_i - xw) % 12 in (1, 11) for xw in oth_forced)
                            if has_harsh_forced and not (is_ped_s and cp_now is not None and (pv_i % 12) in cp_now):
                                mask[i, hold] = float("-inf")
                            elif has_harsh and (s in step_to_beat or held_steps >= max(2, beat_steps // 2)):
                                mask[i, hold] = float("-inf")
                        # On a beat onset, do not hold a pitch outside the planned chord if it clashes
                        # with another non-pedal voice (unless it is a prepared mild suspension resolving down!)
                        if s in step_to_beat and mask[i, hold] == 0.0 and cp_now is not None and (pv_i % 12) not in cp_now:
                            diss_np = any(abs(pv_i - xw) % 12 in (1, 2, 6, 10, 11) for xw in oth_nonped)
                            res_down = (((pv_i - 1) % 12) in cp_now) or (((pv_i - 2) % 12) in cp_now)
                            if not res_down and (diss_np or v == nv - 1) and not (is_ped_s and v == nv - 1):
                                mask[i, hold] = float("-inf")
                        # Off-beat non-chord tones must be quick 16th passing/neighbor tones — never
                        # hold a non-chord pitch (e.g. C4 over E7/G#3!) for 2+ off-beat sixteenths!
                        if (s not in step_to_beat) and mask[i, hold] == 0.0 and cp_now is not None \
                                and (pv_i % 12) not in cp_now and not (is_ped_s and v == nv - 1):
                            # Keep HOLD only if it is a genuine beat-onset suspension still waiting to resolve
                            on_s_prev = int(pm.onset[i, v])
                            if on_s_prev not in step_to_beat or held_steps >= 2:
                                mask[i, hold] = float("-inf")
                        # Non-pedal free voice held >= 3 beats: force it to move (no frozen whole-notes!)
                        if not bass_first and not is_ped_s and held_steps >= 3 * beat_steps and s in step_to_beat:
                            mask[i, hold] = float("-inf")

                    b_mask = pm.banned(i, v)
                    pm.below_next = {w: int(next_forced[s, w]) for w in (v - 1, v + 1)
                                     if 0 <= w < nv and next_forced[s, w] >= 0}
                    c_mask = pm.crossing_banned(i, v)
                    if not (b_mask | c_mask).all():
                        b_mask = b_mask | c_mask

                    kinfo = key_abs[s] if key_abs is not None else None
                    appr = int(next_forced[s, v]) if next_forced[s, v] >= 0 else None
                    pm.ahead = None
                    if s + 1 < n and NOTE0 <= int(forced[s + 1, v]) < NOTE0 + N_NOTES:
                        oth = {}
                        for w in range(nv):
                            if w != v and NOTE0 <= int(forced[s + 1, w]) < NOTE0 + N_NOTES:
                                xw = pm.new[i, w] if pm.new[i, w] != -2 else pm.pitch[i, w]
                                oth[w] = (int(xw), MIDI_LO + int(forced[s + 1, w]) - NOTE0)
                        pm.ahead = (MIDI_LO + int(forced[s + 1, v]) - NOTE0, oth)

                    mb, mp = pm.melodic_rules(i, v, key=kinfo, approach=appr)
                    if not (b_mask | mb).all():
                        b_mask = b_mask | mb
                    else:
                        stats["melodic_relaxed"] += 1
                        bar_dead_ends[i] += 1
                        # Even when relaxing softer melodic rules, preserve keyboard compass [36, 86]
                        # and max-octave-leap (<=12) whenever possible!
                        rl_ban = (pm.cands < 36) | (pm.cands > 86)
                        if pm.pitch[i, v] >= 0:
                            rl_ban |= (np.abs(pm.cands - int(pm.pitch[i, v])) > 12)
                        if not (b_mask | rl_ban).all():
                            b_mask = b_mask | rl_ban
                        elif not rl_ban.all():
                            b_mask = rl_ban
                    if mp.any():
                        logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(mp, device=dev)

                    if hb.any():
                        if not (b_mask | hb).all():
                            b_mask = b_mask | hb
                        else:
                            b_mask = hb if not hb.all() else np.zeros(N_NOTES, dtype=bool)
                            rl_hb = (pm.cands < 36) | (pm.cands > 86)
                            if pm.pitch[i, v] >= 0:
                                rl_hb |= (np.abs(pm.cands - int(pm.pitch[i, v])) > 12)
                            if not (b_mask | rl_hb).all():
                                b_mask = b_mask | rl_hb

                    # Enforce beat-onset suspension / dissonance & chordal-7th resolution (pm.oblig)
                    # as a survival-checked mask:
                    # - For chordal 7ths (pm.sev_target[i, v] >= 0), ALL FIVE authentic Baroque resolution
                    #   modes are accepted (never false dead-ends!):
                    #     1) Direct downward step (m7 - 1 or m7 - 2) [preferred via soft +1.6 logit pull]
                    #     2) Ornamental / arpeggiated continuation inside the same 7th chord -> lands on m7-1/m7-2
                    #     3) Common tone (m7 is now a consonant triad tone of plan_triad_s[s] -> HOLD allowed!)
                    #     4) Passing upward (approached from below by step -> +1/+2 onto plan_triad_s[s])
                    #     5) Transferred resolution (another decided voice already supplies (m7-1)%12 or (m7-2)%12)
                    # - For non-7th held beat dissonances (oblig==2): step DOWN (-1/-2); struck (oblig==1): step (+/-1..2).
                    m7_ob = int(pm.sev_target[i, v])
                    if (pm.oblig[i, v] > 0 or m7_ob >= 0) and pm.pitch[i, v] >= 0:
                        pv_ob = int(pm.pitch[i, v])
                        d_ob = pm.cands - pv_ob
                        tr_now = plan_triad_s[s]
                        if m7_ob >= 0:
                            res_pcs_7 = {(m7_ob - 1) % 12, (m7_ob - 2) % 12}
                            # 1) Direct / ornamental downward target (m7 - 1 or m7 - 2)
                            sev_ok = (pm.cands >= m7_ob - 2) & (pm.cands <= m7_ob - 1)
                            # Soft preference for direct/ornamental downward resolution
                            logits[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(sev_ok, device=dev)] += 1.6
                            # 2) Ornamental / arpeggiated continuation while STILL inside the same 7th chord
                            still_same_7 = (
                                plan_sev_s[s] is not None and (m7_ob % 12) in plan_sev_s[s]
                                and s not in step_to_beat
                            )
                            if still_same_7 and cp_now is not None:
                                sev_ok |= (np.abs(d_ob) <= 5) & np.isin(pm.cands % 12, list(cp_now))
                            # 3) Common tone: m7 is now a consonant triad tone of the new harmony -> HOLD stays open!
                            is_common_tone = (
                                pv_ob == m7_ob and tr_now is not None and (m7_ob % 12) in tr_now
                                and (plan_sev_s[s] is None or (m7_ob % 12) not in plan_sev_s[s])
                            )
                            # 4) Passing upward (e.g. V4/3 -> I6): approached from below by step into triad tone
                            p2_ob = int(pm.prev2[i, v])
                            if p2_ob >= 0 and 1 <= (m7_ob - p2_ob) <= 2 and tr_now is not None:
                                up_ok = (pm.cands >= m7_ob + 1) & (pm.cands <= m7_ob + 2) & np.isin(pm.cands % 12, list(tr_now))
                                if not plan_dom7_s[max(0, s - 1)] or not (sev_ok & ~b_mask).any():
                                    sev_ok |= up_ok
                            # 5) Transferred resolution: another already-decided voice covers (m7-1)%12 or (m7-2)%12
                            other_resolved_7 = any(
                                w != v and pm.new[i, w] >= 0 and (int(pm.new[i, w]) % 12) in res_pcs_7
                                and (cp_now is None or (int(pm.new[i, w]) % 12) in cp_now)
                                for w in range(nv)
                            )
                            if other_resolved_7 and (tr_now is not None or cp_now is not None):
                                rel_pcs = tr_now if tr_now is not None else cp_now
                                sev_ok |= np.isin(pm.cands % 12, list(rel_pcs))
                            ob_ban = ~sev_ok
                            if not (b_mask | ob_ban).all():
                                b_mask = b_mask | ob_ban
                                held_ob = s - int(pm.onset[i, v])
                                if mask[i, hold] == 0.0 and not still_same_7 and not is_common_tone and not other_resolved_7:
                                    if s in step_to_beat and held_ob >= max(2, beat_steps // 2):
                                        mask[i, hold] = float("-inf")
                        else:
                            ob_ban = _oblig_non_seventh_ban(
                                pm.cands, pv_ob, int(pm.oblig[i, v]), b_mask,
                                on_beat=(s in step_to_beat), chord_pcs=cp_now,
                            )
                            if ob_ban is not None:
                                b_mask = b_mask | ob_ban
                                held_ob = s - int(pm.onset[i, v])
                                if mask[i, hold] == 0.0 and (
                                    (s in step_to_beat and held_ob >= max(2, beat_steps // 2))
                                    or (pm.oblig[i, v] == 2 and (cp_now is None or (pv_ob % 12) not in cp_now)
                                        and held_ob >= max(2, beat_steps // 2))
                                ):
                                    mask[i, hold] = float("-inf")

                    # Off-beat & beat doubled leading-tone guard + minor-key chromatic flicker guard
                    # (stops G#3+G#4 doubled leading tones, D#4->D4 inside B:dom7, and descending #7->#6!)
                    if kinfo is not None:
                        kt_k, min_k = kinfo
                        lt_k = (kt_k + 11) % 12
                        # 1) Never double the local-key leading tone against another sounding non-pedal voice
                        oth_has_lt = any(
                            (int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) >= 0
                            and ((int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) % 12 == lt_k)
                            for w in range(nv) if w != v and not (is_ped_s and w == nv - 1)
                        )
                        if oth_has_lt:
                            lt_ban = (pm.cands % 12 == lt_k)
                            if not (b_mask | lt_ban).all():
                                b_mask = b_mask | lt_ban
                            if pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12 == lt_k) and mask[i, hold] == 0.0:
                                mask[i, hold] = float("-inf")
                        # 2) Minor-key dominant-3rd / chromatic inflection / III+ (b3 + #7) / b6+#7 discipline
                        if min_k:
                            nat7_k = (kt_k + 10) % 12
                            b3_k = (kt_k + 3) % 12
                            b6_k = (kt_k + 8) % 12
                            nat6_k = (kt_k + 9) % 12
                            chrom_ban = np.zeros(N_NOTES, dtype=bool)
                            # Never sound b3 against #7 simultaneously (diminished 4th / III+ augmented triad!)
                            oth_pcs_k = {
                                (int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) % 12
                                for w in range(nv) if w != v and not (is_ped_s and w == nv - 1)
                                and (int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) >= 0
                            }
                            if b3_k in oth_pcs_k:
                                chrom_ban |= (pm.cands % 12 == lt_k)
                                if pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12 == lt_k) and mask[i, hold] == 0.0:
                                    mask[i, hold] = float("-inf")
                            if lt_k in oth_pcs_k:
                                chrom_ban |= (pm.cands % 12 == b3_k)
                                if pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12 == b3_k) and mask[i, hold] == 0.0:
                                    mask[i, hold] = float("-inf")
                            # Never sound b6 against #7 simultaneously (augmented 2nd clash like Ab2* vs B4 on G7!)
                            # UNLESS the planned chord genuinely contains BOTH (i.e. vii°7!).
                            cp_has_dim7_b6_lt = cp_now is not None and (b6_k in cp_now) and (lt_k in cp_now)
                            if not cp_has_dim7_b6_lt:
                                if b6_k in oth_pcs_k:
                                    chrom_ban |= (pm.cands % 12 == lt_k)
                                    if pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12 == lt_k) and mask[i, hold] == 0.0:
                                        mask[i, hold] = float("-inf")
                                if lt_k in oth_pcs_k:
                                    chrom_ban |= (pm.cands % 12 == b6_k)
                                    if pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12 == b6_k) and mask[i, hold] == 0.0:
                                        mask[i, hold] = float("-inf")
                            # If planned chord contains the raised leading tone (e.g. V / V7 / vii°),
                            # block natural-7 (e.g. D♮ inside B:dom7, G♮ inside E:maj)!
                            if cp_now is not None and (lt_k in cp_now) and (nat7_k not in cp_now):
                                chrom_ban |= (pm.cands % 12 == nat7_k)
                            if pm.pitch[i, v] >= 0:
                                pv_c = int(pm.pitch[i, v])
                                if (pv_c % 12) == lt_k:
                                    # Never descend #7 -> #6 in minor (e.g. G#3 -> F#3) or flicker #7 -> b7 on V!
                                    chrom_ban |= (pm.cands == pv_c - 2)
                                    if cp_now is not None and (lt_k in cp_now):
                                        chrom_ban |= (pm.cands == pv_c - 1)
                                elif (pv_c % 12) == nat7_k:
                                    # Melodic minor descends via b7 -> b6, NOT b7 -> #6 (e.g. Bb4 -> A4 in Cm/Eb)
                                    # unless #6 is a planned chord tone now or on the next beat!
                                    if (cp_now is None or nat6_k not in cp_now) and (
                                        next_beat_chord_s[s] is None or nat6_k not in next_beat_chord_s[s]
                                    ):
                                        chrom_ban |= (pm.cands == pv_c - 1)
                            if chrom_ban.any() and not (b_mask | chrom_ban).all():
                                b_mask = b_mask | chrom_ban

                    # Stage 1.5 strict harmonic guards in Stage 3 (applied softly via survival check):
                    # 1) Never attack a harsh m2/M7 clash directly against a forced voice on THIS step
                    #    (even when the forced voice moved by step, e.g. C#4 vs C4*!).
                    f_harsh_ban = np.zeros(N_NOTES, dtype=bool)
                    for w in range(nv):
                        if w != v and forced[s, w] >= 0 and pm.new[i, w] >= 0:
                            if is_ped_s and w == nv - 1:
                                continue
                            f_harsh_ban |= np.isin(np.abs(pm.cands - int(pm.new[i, w])) % 12, (1, 11))
                    if f_harsh_ban.any() and not (b_mask | f_harsh_ban).all():
                        b_mask = b_mask | f_harsh_ban

                    # 2) Vertical dissonance discipline:
                    #    - On beat onsets: ban out-of-key attacks (unless in Stage 1.5 chord), ban harsh
                    #      m2/M7 clashes, and in exposed 2-voice texture ban ALL fresh beat dissonances!
                    #    - On ANY step: never leap onto a dissonance, never form parallel 2nds/7ths/9ths,
                    #      and when resolving a previous dissonance (oblig/oblig_hard), land on a CONSONANCE!
                    oth_cur = []
                    for w in range(nv):
                        if w == v or (is_ped_s and w == nv - 1):
                            continue
                        xw = int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])
                        if xw >= 0:
                            oth_cur.append((w, xw))
                    low_cur = min((xw for _, xw in oth_cur), default=10 ** 6)

                    # Split harsh m2/M7 (high priority, applied on ALL steps! On odd 16ths, only permit
                    # a single-16th stepwise oblique passing/neighbor tone against a HELD voice, never a
                    # simultaneous moving-voice collision like G3+F#4 or F3+E4!)
                    if oth_cur:
                        pv_hm = int(pm.pitch[i, v])
                        harsh_m27 = np.zeros(N_NOTES, dtype=bool)
                        for w_h, xw in oth_cur:
                            is_m27 = np.isin(np.abs(pm.cands - xw) % 12, (1, 11))
                            if (s not in step_to_beat) and (s % 2 == 1) and pv_hm >= 0:
                                # Allow oblique stepwise 16th passing tone ONLY if voice w_h is HOLDING
                                w_holding = (pm.new[i, w_h] == -2) or (int(pm.pitch[i, w_h]) == xw)
                                if w_holding:
                                    is_m27 &= ~((np.abs(pm.cands - pv_hm) >= 1) & (np.abs(pm.cands - pv_hm) <= 2))
                            harsh_m27 |= is_m27
                        if harsh_m27.any():
                            if not (b_mask | harsh_m27).all():
                                b_mask = b_mask | harsh_m27
                            elif s in step_to_beat:
                                # Even under tight oblig/melodic constraints, prefer avoiding m2/M7
                                # while keeping compass [36, 86] and max-octave leap intact!
                                base_safe = pm.banned(i, v) | (pm.cands < 36) | (pm.cands > 86) | harsh_m27
                                if pm.pitch[i, v] >= 0:
                                    base_safe |= (np.abs(pm.cands - int(pm.pitch[i, v])) > 12)
                                if not base_safe.all():
                                    b_mask = base_safe

                    if s in step_to_beat:
                        if plan_key_s[s] is not None:
                            ok_k = plan_key_s[s] if cp_now is None else (plan_key_s[s] | cp_now)
                            ook_ban = ~np.isin(pm.cands % 12, list(ok_k))
                            if not (b_mask | ook_ban).all():
                                b_mask = b_mask | ook_ban
                        # Strict Stage 1.5 beat-onset chord adherence: free attacks on beat onsets MUST
                        # land on a planned chord tone (prepared suspensions still flow via HOLD!).
                        # If no legal chord tone survives, flag a dead-end for backtracking!
                        if cp_now is not None:
                            chord_ban = ~np.isin(pm.cands % 12, list(cp_now))
                            if not (b_mask | chord_ban).all():
                                b_mask = b_mask | chord_ban
                            elif bass_first and v == nv - 1 and not is_ped_s:
                                # Preserve voice leading and chord membership before softer
                                # melodic preferences when their intersection is empty.
                                legal = ~(pm.banned(i, v) | c_mask | hb | chord_ban)
                                legal &= (pm.cands >= 36) & (pm.cands <= 86)
                                if pm.pitch[i, v] >= 0:
                                    legal &= np.abs(pm.cands - pm.pitch[i, v]) <= 12
                                if legal.any():
                                    b_mask = ~legal
                                else:
                                    bar_dead_ends[i] += 1
                            elif mask[i, hold] != 0.0:
                                bar_dead_ends[i] += 1
                        if len(oth_cur) == 1:
                            # Bare 2-voice beat onset: no unprepared 2nd/7th/tritone/P4!
                            bh_2v = np.isin(np.abs(pm.cands - oth_cur[0][1]) % 12, (2, 5, 6, 10))
                            if bh_2v.any() and not (b_mask | bh_2v).all():
                                b_mask = b_mask | bh_2v
                    else:
                        # Off-beat out-of-key guard: block random off-beat accidentals (e.g. G#5 in D maj / Bmin)
                        # while allowing all in-key notes, current planned chord tones, and approaching next-beat chord tones.
                        if plan_key_s[s] is not None:
                            ook_off = _offbeat_ook_ban(pm.cands, plan_key_s[s], cp_now, next_beat_chord_s[s])
                            if ook_off.any() and not (b_mask | ook_off).all():
                                b_mask = b_mask | ook_off

                    # Unplanned 2-consecutive-semitone chromatic crawl guard (all steps):
                    # blocks G->G#->A and B->Bb->A onto non-chord tones while preserving genuine Bach
                    # chromatic progressions (lament basses, secondary dominants) landing on planned chord tones.
                    crawl_ban = _chromatic_crawl_ban(
                        pm.cands, int(pm.pitch[i, v]), int(pm.prev2[i, v]), cp_now
                    )
                    if crawl_ban.any() and not (b_mask | crawl_ban).all():
                        b_mask = b_mask | crawl_ban

                    if oth_cur:
                        diss_any = np.zeros(N_NOTES, dtype=bool)
                        for _, xw in oth_cur:
                            ic_w = np.abs(pm.cands - xw) % 12
                            diss_any |= np.isin(ic_w, (1, 2, 6, 10, 11))
                            diss_any |= (ic_w == 5) & (np.minimum(pm.cands, xw) <= low_cur)
                        pv_d = int(pm.pitch[i, v])
                        # Resolve-to-consonance: never chain consecutive dissonances (e.g. M9 -> M9 -> m7!)
                        if (pm.oblig[i, v] > 0 or pm.oblig_hard[i, v]) and not (b_mask | diss_any).all():
                            b_mask = b_mask | diss_any
                        # Ban parallel 2nds/7ths/9ths against any moving voice w, AND parallel bare
                        # perfect 4ths in 2-voice textures (and unprepared bare 4ths on 8th sub-beats)!
                        if pv_d >= 0:
                            p27_ban = np.zeros(N_NOTES, dtype=bool)
                            for w, xw in oth_cur:
                                pw = int(pm.pitch[i, w])
                                if pw >= 0 and abs(pv_d - pw) % 12 in (1, 2, 10, 11):
                                    p27_ban |= np.isin(np.abs(pm.cands - xw) % 12, (1, 2, 10, 11))
                                if len(oth_cur) == 1 and pw >= 0 and abs(pv_d - pw) % 12 == 5:
                                    p27_ban |= (np.abs(pm.cands - xw) % 12 == 5)
                            if len(oth_cur) == 1 and (s % 2 == 0) and (s not in step_to_beat):
                                p27_ban |= (np.abs(pm.cands - oth_cur[0][1]) % 12 == 5)
                            if p27_ban.any() and not (b_mask | p27_ban).all():
                                b_mask = b_mask | p27_ban
                            # Never leap onto ANY vertical dissonance (except a small chord-arpeggio
                            # onto a planned 3+ voice tritone chord tone on a beat onset!)
                            if s in step_to_beat and len(oth_cur) >= 2 and cp_now is not None and any(
                                (a - c_pc) % 12 == 6 for a in cp_now for c_pc in cp_now
                            ):
                                diss_no_tt = np.zeros(N_NOTES, dtype=bool)
                                in_cp_d = np.isin(pm.cands % 12, list(cp_now))
                                for _, xw in oth_cur:
                                    ic_w = np.abs(pm.cands - xw) % 12
                                    diss_no_tt |= np.isin(ic_w, (1, 2, 10, 11))
                                    diss_no_tt |= (ic_w == 6) & (~in_cp_d)
                                    diss_no_tt |= (ic_w == 5) & (np.minimum(pm.cands, xw) <= low_cur)
                                leap_diss = ((np.abs(pm.cands - pv_d) > 2) & diss_no_tt) | ((np.abs(pm.cands - pv_d) > 4) & diss_any)
                            else:
                                leap_diss = (np.abs(pm.cands - pv_d) > 2) & diss_any
                            if leap_diss.any() and not (b_mask | leap_diss).all():
                                b_mask = b_mask | leap_diss

                        # Pre-beat dissonance lookahead: on the subdivision before a beat onset,
                        # avoid striking a dissonant/off-chord tone with no viable stepwise resolution
                        # into the next beat's planned chord (respecting compass and next-beat forced voices).
                        if (s + 1) in step_to_beat and plan_chord_s[s + 1] is not None:
                            forced_nxt_p = [
                                (wf, MIDI_LO + int(forced[s + 1, wf]) - NOTE0)
                                for wf in range(nv)
                                if wf != v and NOTE0 <= int(forced[s + 1, wf]) < NOTE0 + N_NOTES
                                and not (is_ped_s and wf == nv - 1)
                            ]
                            pb_ban = _prebeat_trapped_diss_ban(
                                pm.cands, diss_any, cp_now, plan_chord_s[s + 1], v, forced_nxt_p
                            )
                            if pb_ban.any() and not (b_mask | pb_ban).all():
                                b_mask = b_mask | pb_ban

                    # 2b) Never form an unplanned augmented triad {0, 4, 8} (e.g. G#3 + C4 + E5 over E7!)
                    if len(oth_cur) >= 2 and cp_now is not None:
                        cp_has_aug = any(((a + 4) % 12 in cp_now and (a + 8) % 12 in cp_now) for a in cp_now)
                        if not cp_has_aug:
                            oth_pcs_a = {xw % 12 for _, xw in oth_cur}
                            aug_bad_pcs = set()
                            for pa in oth_pcs_a:
                                if (pa + 4) % 12 in oth_pcs_a:
                                    aug_bad_pcs.add((pa + 8) % 12)
                            if aug_bad_pcs:
                                aug_ban = np.isin(pm.cands % 12, list(aug_bad_pcs)) & (~np.isin(pm.cands % 12, list(cp_now)))
                                if aug_ban.any() and not (b_mask | aug_ban).all():
                                    b_mask = b_mask | aug_ban

                    # 3) Leaps (and beat entries after rest) land on Stage 1.5's planned chord tones!
                    if cp_now is not None:
                        pv_i = int(pm.pitch[i, v])
                        in_cp = np.isin(pm.cands % 12, list(cp_now))
                        if pv_i >= 0:
                            da_l = np.abs(pm.cands - pv_i)
                            leap_bad = (da_l > 2) & (~in_cp)
                            if plan_triad_s[s] is not None:
                                in_tr = np.isin(pm.cands % 12, list(plan_triad_s[s]))
                                leap_bad |= (da_l > 4) & (~in_tr)
                            if leap_bad.any() and not (b_mask | leap_bad).all():
                                b_mask = b_mask | leap_bad
                        elif s in step_to_beat:
                            if not (b_mask | (~in_cp)).all():
                                b_mask = b_mask | (~in_cp)

                    # 4) Bach ML-1 (minor-7th leap) & ML-3 (two same-direction leaps into dissonant span)
                    #    hard-banned whenever an unbanned alternative exists (never relaxes parallel/hidden5!)
                    pv_ml = int(pm.pitch[i, v])
                    if pv_ml >= 0:
                        d_ml = pm.cands - pv_ml
                        da_ml = np.abs(d_ml)
                        ml_ban = (da_ml == 10)
                        p2_ml = int(pm.prev2[i, v])
                        if p2_ml >= 0 and abs(pv_ml - p2_ml) > 2:
                            d0_ml = pv_ml - p2_ml
                            span_ml = np.abs(d0_ml + d_ml)
                            ml_ban |= (np.sign(d_ml) == np.sign(d0_ml)) & (da_ml > 2) & (
                                (span_ml > 12) | np.isin(span_ml % 12, (1, 2, 6, 10, 11))
                            )
                        if ml_ban.any() and not (b_mask | ml_ban).all():
                            b_mask = b_mask | ml_ban

                    # Rule 1: Pre-cadence dominant beat MUST contain the cadence leading tone!
                    if s in cad_dom_lt_s and v < nv - 1:
                        cad_lt_s, _ = cad_dom_lt_s[s]
                        has_lt_s = any(
                            (int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) >= 0
                            and ((int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) % 12) == cad_lt_s
                            for w in range(nv) if w != v
                        )
                        if not has_lt_s:
                            v_oi = order.index(v)
                            is_last_free_upper = not any(
                                order[oj2] < nv - 1 and int(forced[s, order[oj2]]) < 0
                                for oj2 in range(v_oi + 1, nv)
                            )
                            is_lt_c = (pm.cands % 12) == cad_lt_s
                            if is_last_free_upper:
                                lt_ok = is_lt_c & ~b_mask
                                if not lt_ok.any():
                                    lt_ok = is_lt_c & ~(pm.banned(i, v) | c_mask) & (pm.cands >= 36) & (pm.cands <= 86)
                                if not lt_ok.any():
                                    lt_ok = is_lt_c & ~c_mask & (pm.cands >= 36) & (pm.cands <= 86)
                                if lt_ok.any():
                                    b_mask = ~lt_ok
                                    if pm.pitch[i, v] < 0 or (int(pm.pitch[i, v]) % 12) != cad_lt_s:
                                        mask[i, hold] = float("-inf")
                                    mask[i, rest] = float("-inf")
                            else:
                                logits[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(is_lt_c, device=dev)] += 4.0

                    # Cadence resolution beat: PAC/final bass lands on tonic; leading tone resolves +1st to tonic!
                    if s in cad_res_s:
                        cad_kt_r, cad_lt_r, ctype_r = cad_res_s[s]
                        if v == nv - 1 and ctype_r in ("PAC", "final"):
                            is_kt_c = (pm.cands % 12) == cad_kt_r
                            kt_ok = is_kt_c & ~b_mask
                            if not kt_ok.any():
                                kt_ok = is_kt_c & ~(pm.banned(i, v) | c_mask) & (pm.cands >= 36) & (pm.cands <= 86)
                            if kt_ok.any():
                                b_mask = ~kt_ok
                                if pm.pitch[i, v] < 0 or (int(pm.pitch[i, v]) % 12) != cad_kt_r:
                                    mask[i, hold] = float("-inf")
                                mask[i, rest] = float("-inf")
                        elif v < nv - 1 and pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12) == cad_lt_r:
                            res_up = (pm.cands == int(pm.pitch[i, v]) + 1)
                            if (res_up & ~b_mask).any():
                                b_mask = b_mask | ~res_up
                                mask[i, hold] = float("-inf")
                                mask[i, rest] = float("-inf")

                    # Rule 3: Final chord MUST keep the planned third (including Picardy third in minor)!
                    if final_chord is not None and s >= final_chord["from"]:
                        ok_pc = final_chord["bass"] if v == nv - 1 else final_chord["pcs"]
                        in_fc = np.array([((MIDI_LO + j) % 12) in ok_pc for j in range(N_NOTES)])
                        in_fc &= (pm.cands >= 36) & (pm.cands <= 86)
                        if (in_fc & ~b_mask).any():
                            b_mask = b_mask | ~in_fc
                        else:
                            fc_ok = in_fc & ~c_mask
                            if pm.pitch[i, v] >= 0 and (fc_ok & (np.abs(pm.cands - int(pm.pitch[i, v])) <= 12)).any():
                                fc_ok = fc_ok & (np.abs(pm.cands - int(pm.pitch[i, v])) <= 12)
                            b_mask = ~fc_ok if fc_ok.any() else ~in_fc
                        if s == final_chord["from"]:
                            mask[i, hold] = float("-inf")
                            mask[i, rest] = float("-inf")
                        elif v == nv - 1:
                            mask[i, rest] = float("-inf")
                        if v < nv - 1 and fc_third_s3 is not None:
                            oth_has_3 = any(
                                (int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) >= 0
                                and ((int(pm.new[i, w]) if pm.new[i, w] != -2 else int(pm.pitch[i, w])) % 12) == fc_third_s3
                                for w in range(nv) if w != v
                            )
                            if not oth_has_3:
                                is_3_c = (pm.cands % 12) == fc_third_s3
                                if s > final_chord["from"] and pm.pitch[i, v] >= 0 and (int(pm.pitch[i, v]) % 12) == fc_third_s3:
                                    # Sole holder of the planned third inside the final chord: stay on it!
                                    if (is_3_c & ~b_mask).any():
                                        b_mask = b_mask | ~is_3_c
                                    elif (is_3_c & ~c_mask & (pm.cands >= 36) & (pm.cands <= 86)).any():
                                        b_mask = ~(is_3_c & ~c_mask & (pm.cands >= 36) & (pm.cands <= 86))
                                    mask[i, rest] = float("-inf")
                                else:
                                    v_oi = order.index(v)
                                    is_last_free_upper = not any(
                                        order[oj2] < nv - 1 and int(forced[s, order[oj2]]) < 0
                                        for oj2 in range(v_oi + 1, nv)
                                    )
                                    if is_last_free_upper:
                                        ok3 = is_3_c & ~b_mask
                                        if not ok3.any():
                                            ok3 = is_3_c & ~c_mask & (pm.cands >= 36) & (pm.cands <= 86)
                                        if ok3.any():
                                            b_mask = ~ok3
                                            mask[i, hold] = float("-inf")
                                            mask[i, rest] = float("-inf")
                                    else:
                                        logits[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(is_3_c, device=dev)] += 3.5

                    # Hard-ban A -> A (same-pitch re-attack) AND A -> short space (rest <= 1 beat) -> A
                    # on free notes (normal A-B-A where B is a different note stays allowed!).
                    # Also hard-ban A-B-A -> B (2-note ping-pong) using duration-independent attack lookback!
                    in_fc_onset = (final_chord is not None and s >= final_chord["from"])
                    if not in_fc_onset:
                        if pm.pitch[i, v] >= 0:
                            pv_aa = int(pm.pitch[i, v])
                            same_p_ban = (pm.cands == pv_aa)
                            if (mask[i, hold] == 0.0) or not (b_mask | same_p_ban).all():
                                b_mask = b_mask | same_p_ban
                            # Check last 3 distinct note attacks (up to 6 beats back) for A-B-A -> B ping-pong
                            p2_pp = int(pm.prev2[i, v])
                            if p2_pp >= 0 and p2_pp != pv_aa:
                                prev_atts = []
                                for bk_p in range(s - 1, max(-1, s - 6 * beat_steps), -1):
                                    tb_p = int(grid[i, bk_p, v])
                                    if NOTE0 <= tb_p < NOTE0 + N_NOTES:
                                        prev_atts.append(MIDI_LO + tb_p - NOTE0)
                                        if len(prev_atts) >= 3:
                                            break
                                if len(prev_atts) >= 3 and prev_atts[0] == pv_aa and prev_atts[1] == p2_pp and prev_atts[2] == pv_aa:
                                    pp_ban = (pm.cands == p2_pp)
                                    if (mask[i, hold] == 0.0) or not (b_mask | pp_ban).all():
                                        b_mask = b_mask | pp_ban
                        elif int(pm.lastp[i, v]) >= 0 and (s - int(pm.rest_from[i, v])) <= beat_steps:
                            # A -> short REST (<= 1 beat) -> A banned!
                            lp_aa = int(pm.lastp[i, v])
                            sp_aa_ban = (pm.cands == lp_aa)
                            if not (b_mask | sp_aa_ban).all():
                                b_mask = b_mask | sp_aa_ban

                    if b_mask.any():
                        mask[i, NOTE0:NOTE0 + N_NOTES][torch.tensor(b_mask, device=dev)] = float("-inf")

                    # Proper voice exits & anti-Swiss-cheese holes:
                    # 1) Never start a NEW free REST off-beat, right after a 16th note (dur==1),
                    #    or while dissonant (voices must land cleanly on a beat & consonance before exiting!).
                    # 2) Never start an unplanned REST when Stage 2 planned sound or <=1 other voice sounds.
                    # 3) Once a free voice DOES enter REST, keep resting for at least 1 beat (no 1-3 sixteenth holes!).
                    bi_cur = int(beat_of_step[s])
                    skel_wants_sound = (int(skel_tok[bi_cur, v]) >= NOTE0 and int(skel_attr[bi_cur, v]) in (1, 2, 3, 4))
                    n_oth_snd = sum(
                        1 for w in range(nv) if w != v and (
                            (pm.new[i, w] != -2 and pm.new[i, w] >= 0)
                            or (pm.new[i, w] == -2 and pm.pitch[i, w] >= 0)
                        )
                    )
                    has_non_rest = (mask[i, hold] == 0.0) or (not b_mask.all())
                    if has_non_rest:
                        if s < expo_end_step_s3 and s >= first_in_end_s3.get(v, n):
                            # Exposition continuity: once a voice has entered, keep it continuous until expo ends!
                            mask[i, rest] = float("-inf")
                        elif pm.pitch[i, v] >= 0:
                            held_now = s - int(pm.onset[i, v])
                            is_offbeat_exit = (s not in step_to_beat)
                            is_16th_exit = (held_now < 2)
                            # Check if currently dissonant with any other sounding voice
                            pv_ex = int(pm.pitch[i, v])
                            is_diss_exit = any(abs(pv_ex - xw) % 12 in (1, 2, 6, 10, 11) for _, xw in oth_cur)
                            if is_offbeat_exit or is_16th_exit or is_diss_exit or (n_oth_snd <= 1):
                                mask[i, rest] = float("-inf")
                            elif skel_wants_sound:
                                logits[i, rest] -= 1.0 if bass_first else 4.5
                        else:
                            # Currently resting: avoid re-entering after a tiny 1-3 sixteenth hole
                            # unless Stage 2 wants sound on this beat or <=1 other voice is sounding!
                            rest_dur = s - int(pm.rest_from[i, v])
                            if n_oth_snd <= 1 and (skel_wants_sound or s in step_to_beat):
                                mask[i, rest] = float("-inf")
                            elif 1 <= rest_dur < beat_steps and (s not in step_to_beat) and n_oth_snd >= 2:
                                logits[i, rest] += 3.5  # stay silent cleanly until at least the next beat!
                            elif skel_wants_sound:
                                logits[i, rest] -= 1.0 if bass_first else 3.8

                    # Encourage singing stepwise lines, directional 2-4 note Bach arcs, & tight upper-voice
                    # leap discipline (cuts sudden upper-voice 5th/6th/octave jumps 2-3x!)
                    is_bass_v = (v == nv - 1 and nv >= 2)
                    if pv_ml >= 0:
                        d_ml = pm.cands - pv_ml
                        da_ml = np.abs(d_ml)
                        held_ml = s - int(pm.onset[i, v])
                        step_bias = np.zeros(N_NOTES, dtype=np.float32)
                        step_bias += np.where((da_ml >= 1) & (da_ml <= 2), 0.7 if is_bass_v else 1.35, 0.0)
                        if not is_bass_v:
                            step_bias -= np.where(da_ml == 5, 0.9, 0.0)
                            step_bias -= np.where(da_ml == 7, 1.8, 0.0)
                            if held_ml == 1:
                                # Extra deterrent against jarring leaps right off a 16th note!
                                step_bias -= np.where(da_ml >= 5, 1.8, 0.0)
                        else:
                            # Keep wide bass leaps (6ths, octaves, 5ths) on the beat — deter syncopated
                            # off-beat / 16th-note spikes like Eb3 -> G2 -> Eb3!
                            if (s not in step_to_beat) or held_ml == 1:
                                step_bias -= np.where(da_ml >= 8, 3.8, np.where(da_ml >= 6, 2.8, 0.0))
                            else:
                                step_bias -= np.where((da_ml >= 8) & (da_ml != 12), 1.2, 0.0)
                        step_bias -= np.where(da_ml == 6, 2.2, 0.0)
                        step_bias -= np.where((da_ml == 8) | (da_ml == 9), 1.1 if is_bass_v else 2.4, 0.0)
                        step_bias -= np.where(da_ml == 10, 3.0, 0.0)
                        step_bias -= np.where(da_ml == 12, 1.5 if is_bass_v else 3.0, 0.0)
                        p2_ml = int(pm.prev2[i, v])
                        if p2_ml >= 0:
                            d0_ml = pv_ml - p2_ml
                            if abs(d0_ml) >= 5:
                                step_back = (da_ml >= 1) & (da_ml <= 2) & (np.sign(d_ml) == -np.sign(d0_ml))
                                step_bias += np.where(step_back, 1.5, 0.0)
                                step_bias -= np.where((da_ml > 2) | (np.sign(d_ml) == np.sign(d0_ml)), 2.2, 0.0)
                            elif 1 <= abs(d0_ml) <= 2:
                                # Gentle directional momentum for graceful 2-4 note Bach phrases (lifts mean_run -> ~1.98!)
                                same_step = (da_ml >= 1) & (da_ml <= 2) & (np.sign(d_ml) == np.sign(d0_ml))
                                step_bias += np.where(same_step, 0.45 if is_bass_v else 0.65, 0.0)
                        # Let a short passing figure settle before the same
                        # step bias turns the whole free line into scales.
                        if (held_ml <= max(1, beat_steps // 2)
                                and not (pm.oblig[i, v] or pm.oblig_hard[i, v])
                                and (s, v) not in dim_seq_at and (s, v) not in dim_copy_at
                                and (s, v) not in step_hints
                                and (not has_rrole or int(rrole_s[s, v]) < 4)):
                            run = _recent_fast_steps(grid[i, :, v], forced[:, v], s, max(1, beat_steps // 2))
                            if run >= 2:
                                rscale = 0.55 if has_rrole else 1.0
                                weight = rscale * (run - 1) * (1.6 if v == 0 else 0.85)
                                step_bias[(da_ml >= 1) & (da_ml <= 2)] -= weight
                                if cp_now:
                                    third = (da_ml >= 3) & (da_ml <= 4)
                                    step_bias[third & np.isin(pm.cands % 12, list(cp_now))] += 0.4 * weight
                                    if pv_ml % 12 in cp_now:
                                        logits[i, hold] += 0.65 * weight
                        logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(step_bias, device=dev)
                        # Break aperiodic narrow-cage oscillation: if the last 6+ free attacks in this
                        # voice stayed trapped inside a <=3 semitone span (e.g. {D#4, E4, F#4}),
                        # gently nudge the next note OUTSIDE that cage!
                        if not (is_ped_s and v == nv - 1) and (s, v) not in dim_seq_at:
                            rec_p = []
                            for bk_c in range(s - 1, max(-1, s - 4 * beat_steps), -1):
                                if forced[bk_c, v] >= 0:
                                    break
                                tc_c = int(grid[i, bk_c, v])
                                if NOTE0 <= tc_c < NOTE0 + N_NOTES:
                                    rec_p.append(MIDI_LO + tc_c - NOTE0)
                                    if len(rec_p) >= 6:
                                        break
                            if len(rec_p) >= 6 and (max(rec_p) - min(rec_p)) <= 3:
                                lo_c, hi_c = min(rec_p), max(rec_p)
                                in_cage = (pm.cands >= lo_c) & (pm.cands <= hi_c)
                                logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(
                                    np.where(in_cage, 2.0, 0.0).astype(np.float32), device=dev
                                )
                    elif int(pm.lastp[i, v]) >= 0 and (s - int(pm.rest_from[i, v])) <= 2 * beat_steps:
                        # Cross-rest continuity: resume smoothly near pitch before short rest
                        da_r = np.abs(pm.cands - int(pm.lastp[i, v]))
                        logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(
                            np.where(da_r >= 6, 2.4, 0.0).astype(np.float32), device=dev
                        )

                    # Same-beat upcoming-forced clash guard: penalize attacking a non-chord pitch
                    # that will clash by m2/M7 with a forced note arriving later inside the same beat!
                    b_end = int(ends[bi_cur])
                    if s + 1 < b_end:
                        up_pcs = set()
                        for ss_u in range(s + 1, b_end):
                            for w in range(nv):
                                if w != v and NOTE0 <= int(forced[ss_u, w]) < NOTE0 + N_NOTES:
                                    up_pcs.add((MIDI_LO + int(forced[ss_u, w]) - NOTE0) % 12)
                        if up_pcs:
                            clash_up = np.zeros(N_NOTES, dtype=np.float32)
                            for upc in up_pcs:
                                is_cl = np.isin((pm.cands % 12 - upc) % 12, (1, 11))
                                if cp_now is not None:
                                    is_cl &= ~np.isin(pm.cands % 12, list(cp_now))
                                clash_up += np.where(is_cl, 4.0, 0.0)
                            if clash_up.any():
                                logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(clash_up, device=dev)
                    # Bass avoids clashing dissonantly under a pinned subject note that cannot resolve itself
                    if s in step_to_beat:
                        lowest_now = not any(
                            pm.new[i, w] >= 0 or (pm.new[i, w] == -2 and pm.pitch[i, w] >= 0)
                            for w in range(v + 1, nv)
                        )
                        if lowest_now:
                            cp_has_tt_b = cp_now is not None and any((a - c_pc) % 12 == 6 for a in cp_now for c_pc in cp_now)
                            for u in range(v):
                                x_u = pm.new[i, u] if pm.new[i, u] != -2 else pm.pitch[i, u]
                                if x_u < 0 or not fixed_res[s, u]:
                                    continue
                                if cp_has_tt_b and len(oth_cur) >= 2:
                                    diss_u = np.isin((x_u - pm.cands) % 12, (1, 2, 5, 10, 11)) | (
                                        ((x_u - pm.cands) % 12 == 6) & (~np.isin(pm.cands % 12, list(cp_now)))
                                    )
                                else:
                                    diss_u = np.isin((x_u - pm.cands) % 12, (1, 2, 5, 6, 10, 11))
                                logits[i, NOTE0:NOTE0 + N_NOTES] -= 2.5 * torch.tensor(diss_u, device=dev, dtype=torch.float32)
                    # Stage 3 beat-onset skeleton anchor, planned bass anchor, & tritone/7th tension completion
                    if s in step_to_beat:
                        # Lock lowest active free voice strongly onto Stage 1.5's planned bass pitch class!
                        if plan_bass_s[s] is not None and not is_ped_s:
                            lowest_here = not any(
                                pm.new[i, w] >= 0 or (pm.new[i, w] == -2 and pm.pitch[i, w] >= 0)
                                for w in range(v + 1, nv)
                            )
                            if lowest_here:
                                is_b3 = (pm.cands % 12) == plan_bass_s[s]
                                if pv_ml >= 0:
                                    near_b3 = is_b3 & (np.abs(pm.cands - pv_ml) <= 7)
                                    b_hit = np.where(near_b3, 3.2, np.where(is_b3, 0.5, 0.0)).astype(np.float32)
                                else:
                                    b_hit = np.where(is_b3, 3.2, 0.0).astype(np.float32)
                                logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(b_hit, device=dev)
                        bi_tt = int(beat_of_step[s])
                        st_b3 = int(skel_tok[bi_tt, v])
                        if NOTE0 <= st_b3 < NOTE0 + N_NOTES and (s, v) not in dim_copy_at:
                            sk_w = 1.8
                            if cp_now is not None and len(oth_cur) >= 2 and any(
                                (a - c_pc) % 12 == 6 for a in cp_now for c_pc in cp_now
                            ):
                                m_sk3 = MIDI_LO + st_b3 - NOTE0
                                if any(abs(m_sk3 - xw) % 12 == 6 for _, xw in oth_cur):
                                    sk_w = 3.8
                            logits[i, st_b3] += sk_w
                        if cp_now is not None and len(oth_cur) >= 2:
                            if any((a - c_pc) % 12 == 6 for a in cp_now for c_pc in cp_now):
                                snd_pcs_3 = {xw % 12 for _, xw in oth_cur}
                                if not any((a - c_pc) % 12 == 6 for a in snd_pcs_3 for c_pc in snd_pcs_3):
                                    tt_need_3 = {(pc_k + 6) % 12 for pc_k in snd_pcs_3 if ((pc_k + 6) % 12) in cp_now}
                                    if tt_need_3:
                                        tt3_b = np.where(np.isin(pm.cands % 12, list(tt_need_3)), 4.2, 0.0).astype(np.float32)
                                        logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(tt3_b, device=dev)
                                    elif plan_triad_s[s] is not None and len(cp_now) >= 4:
                                        sev_3 = cp_now - plan_triad_s[s]
                                        if sev_3 and not (snd_pcs_3 & sev_3):
                                            s73_b = np.where(np.isin(pm.cands % 12, list(sev_3)), 2.8, 0.0).astype(np.float32)
                                            logits[i, NOTE0:NOTE0 + N_NOTES] += torch.tensor(s73_b, device=dev)
                    # Soft fallback penalties (when hard mask had to relax) for same-pitch re-attack
                    # and A-B-A -> B ping-pong; normal single A-B-A (where B is a note) is left free!
                    if pm.pitch[i, v] >= 0:
                        pv_pp = int(pm.pitch[i, v])
                        held_steps = s - int(pm.onset[i, v])
                        rep_pen = 6.0 if held_steps >= beat_steps else 4.0
                        logits[i, NOTE0 + pv_pp - MIDI_LO] -= rep_pen
                        p2_pp = int(pm.prev2[i, v])
                        if p2_pp >= 0 and p2_pp != pv_pp:
                            prev_atts = []
                            for bk_p in range(s - 1, max(-1, s - 6 * beat_steps), -1):
                                tb_p = int(grid[i, bk_p, v])
                                if NOTE0 <= tb_p < NOTE0 + N_NOTES:
                                    prev_atts.append(MIDI_LO + tb_p - NOTE0)
                                    if len(prev_atts) >= 3:
                                        break
                            if len(prev_atts) >= 3 and prev_atts[0] == pv_pp and prev_atts[1] == p2_pp and prev_atts[2] == pv_pp:
                                logits[i, NOTE0 + p2_pp - MIDI_LO] -= 5.0
                    elif int(pm.lastp[i, v]) >= 0 and (s - int(pm.rest_from[i, v])) <= beat_steps:
                        logits[i, NOTE0 + int(pm.lastp[i, v]) - MIDI_LO] -= 5.0
                    # Stage 3 VL-8 spacing: keep adjacent upper voices within an octave (cuts spacing 2x!)
                    if v < nv - 1:
                        sp_pen = np.zeros(N_NOTES, dtype=np.float32)
                        for adj_u in (v - 1, v + 1):
                            if 0 <= adj_u < nv - 1:
                                xa_u = int(pm.new[i, adj_u]) if pm.new[i, adj_u] != -2 else int(pm.pitch[i, adj_u])
                                if xa_u >= 0:
                                    sp_pen += np.where(np.abs(pm.cands - xa_u) > 12, 2.2, 0.0)
                        if sp_pen.any():
                            logits[i, NOTE0:NOTE0 + N_NOTES] -= torch.tensor(sp_pen, device=dev)
                    # Staggered-attack & two-voice polyphonic texture coordination
                    in_final_or_cad = (final_chord is not None and s >= final_chord["from"]) or (
                        "to_cad" in p and int(p["to_cad"][s]) <= 2
                    )
                    bi_s = int(beat_of_step[s])
                    b_start_s = int(starts[bi_s])
                    if not has_rrole and not in_final_or_cad and mask[i, hold] == 0.0 and pm.pitch[i, v] >= 0 \
                            and not pm.oblig[i, v] and not pm.oblig_hard[i, v] \
                            and (s, v) not in dim_copy_at:
                        held_steps = s - int(pm.onset[i, v])
                        sa_v = int(skel_attr[bi_s, v])
                        st_v = int(skel_tok[bi_s, v])
                        pv_now = int(pm.pitch[i, v])
                        matches_skel = (NOTE0 + pv_now - MIDI_LO) == st_v
                        oth_now = []
                        for w in range(nv):
                            if w == v:
                                continue
                            if pm.new[i, w] != -2:
                                xw = int(pm.new[i, w])
                            elif NOTE0 <= int(forced[s, w]) < NOTE0 + N_NOTES:
                                xw = MIDI_LO + int(forced[s, w]) - NOTE0
                            else:
                                xw = int(pm.pitch[i, w])
                            if xw >= 0:
                                oth_now.append(xw)
                        is_cons_now = (not oth_now) or all(abs(pv_now - xw) % 12 in (0, 3, 4, 7, 8, 9) for xw in oth_now)
                        k_att = sum(
                            1 for w in range(nv) if w != v and pm.new[i, w] != -2 and pm.new[i, w] >= 0
                            and (pm.new[i, w] != pm.pitch[i, w] or pm.onset[i, w] == s)
                        )
                        tex_v = int(p["texture"][s, v]) if "texture" in p else 0
                        # Count attacks so far inside this beat so at least 2 voices stay genuinely active!
                        if s > b_start_s:
                            seg_b = grid[i, b_start_s:s]
                            is_att_b = (seg_b >= NOTE0) & (seg_b < NOTE0 + N_NOTES)
                            att_cnt_b = is_att_b.sum(axis=0)
                            my_att_beat = int(att_cnt_b[v])
                            n_act_oth = int((att_cnt_b >= 2).sum()) - (1 if my_att_beat >= 2 else 0)
                        else:
                            my_att_beat = 0
                            n_act_oth = 0
                        off_in_b = s - b_start_s
                        post_expo = (s >= expo_end_step_s3) and not (is_ped_s and v == nv - 1)
                        # Clean Baroque durations: never slice a held note into weird 5/7/9/11-sixteenth values!
                        if held_steps in (5, 7, 9, 10, 11, 13, 14, 15) and is_cons_now:
                            logits[i, hold] += 2.2
                        if post_expo:
                            if matches_skel and sa_v in (3, 4) and is_cons_now:
                                logits[i, hold] += 0.5
                            elif held_steps >= 3 * beat_steps and n_act_oth == 0:
                                logits[i, hold] -= 0.75
                        elif held_steps < 2 * beat_steps:
                            if s in step_to_beat:
                                if sa_v in (3, 4) and matches_skel:
                                    logits[i, hold] += 1.2
                                elif k_att >= 2 and is_cons_now:
                                    logits[i, hold] += 0.8
                                elif tex_v == 2 and held_steps >= beat_steps and k_att <= 1:
                                    logits[i, hold] -= 1.8
                            else:
                                if k_att >= 2 and is_cons_now:
                                    logits[i, hold] += 1.0
                                elif tex_v == 1 and n_act_oth >= 2 and is_cons_now and (matches_skel or held_steps < beat_steps):
                                    logits[i, hold] += 1.0
                                elif my_att_beat <= 1 and k_att <= 1 and (tex_v == 2 or n_act_oth < 2):
                                    if off_in_b == max(2, beat_steps // 2) and held_steps in (2, 4, 6) and n_act_oth == 0:
                                        logits[i, hold] -= 1.6

                # Apply Stage 1.5 key + scale_penalty + chord + beat_chord tables (matches v7t consonance!)
                if kb_dim is not None:
                    logits[:, NOTE0:NOTE0 + N_NOTES] += kb_dim[s]
                if cb_dim is not None:
                    logits[:, NOTE0:NOTE0 + N_NOTES] += cb_dim[s]
                # Returning Countersubject pull (p["copies"]): key-aware diatonic transposition +
                # preserved rests/holds, strictly inside all hard contrapuntal rules!
                dc_q = dim_copy_at.get((s, v))
                if dc_q is not None:
                    src_sq, src_vq, sh_q, is_st_q = dc_q
                    for i in range(n_tot):
                        sh_eff = _dim_resolve_shift(i, s, v)
                        t0_q = int(grid[i, src_sq, src_vq])
                        if t0_q == rest:
                            if mask[i, rest] == 0.0:
                                logits[i, rest] += 5.5
                            continue
                        t_snd_q = t0_q
                        if t_snd_q == hold:
                            for bk in range(src_sq - 1, -1, -1):
                                tb = int(grid[i, bk, src_vq])
                                if tb != hold:
                                    t_snd_q = tb
                                    break
                        if t0_q == hold and not is_st_q and mask[i, hold] == 0.0 and NOTE0 <= t_snd_q < NOTE0 + N_NOTES:
                            m_exp_q = cs_transpose_pitch(MIDI_LO + t_snd_q - NOTE0, p, src_sq, s, sh_eff)
                            if pm.pitch[i, v] == m_exp_q:
                                logits[i, hold] += 6.5
                            elif 36 <= m_exp_q <= 86:
                                logits[i, NOTE0 + m_exp_q - MIDI_LO] += 7.0
                        elif NOTE0 <= t_snd_q < NOTE0 + N_NOTES:
                            m_q = cs_transpose_pitch(MIDI_LO + t_snd_q - NOTE0, p, src_sq, s, sh_eff)
                            if 36 <= m_q <= 86:
                                # Keep strong beats consonant: full pull when in planned chord or off-beat
                                pull_q = 8.0
                                if s in step_to_beat and plan_chord_s[s] is not None and (m_q % 12) not in plan_chord_s[s]:
                                    pull_q = 2.5
                                logits[i, NOTE0 + m_q - MIDI_LO] += pull_q
                # Baroque Fortspinnung (self-motivic 1-beat figure reuse within 4 bars, strictly soft inside masks!)
                elif s not in step_to_beat and (s, v) not in dim_seq_at and (s, v) not in step_hints:
                    bi_f = int(beat_of_step[s])
                    off_f = s - int(starts[bi_f])
                    for i in range(n_tot):
                        af = active_fig[i][v]
                        if af is not None and af[0] == bi_f:
                            tgt_map = af[1]
                            if off_f in tgt_map:
                                m_f = tgt_map[off_f]
                                if 36 <= m_f <= 86:
                                    logits[i, NOTE0 + m_f - MIDI_LO] += 3.2
                                if mask[i, hold] == 0.0:
                                    logits[i, hold] -= 1.0
                            elif mask[i, hold] == 0.0 and not pm.oblig[i, v] and not pm.oblig_hard[i, v]:
                                logits[i, hold] += 1.6
                # Soft motivic variation echo pull (strictly inside all hard counterpoint/key/chord masks!)
                sh = step_hints.get((s, v))
                if sh is not None:
                    if sh[0] == "note":
                        logits[:, NOTE0 + sh[1] - MIDI_LO] += sh[2]
                    elif sh[0] == "hold":
                        for i in range(n_tot):
                            if pm.pitch[i, v] == sh[1] and mask[i, hold] == 0.0:
                                logits[i, hold] += sh[2]
                if seq_soft_target is not None:
                    for i in range(n_tot):
                        if seq_soft_target[i] >= NOTE0:
                            logits[i, int(seq_soft_target[i])] += 6.0
                        elif seq_soft_hold is not None and seq_soft_hold[i] and mask[i, hold] == 0.0:
                            logits[i, hold] += 4.0

                ch, lp_step = _top_p_sample(logits + mask, temperature, top_p, g)
                ch_np = ch.cpu().numpy()
                # Per-candidate sequence copy override: every candidate that passed ParallelMask
                # keeps its exact transposed sequence token (never aborted by another candidate's clash!)
                if ok_seq is not None and ok_seq.any():
                    n_cp_here = 0
                    for i in range(n_tot):
                        if ok_seq[i]:
                            ch_np[i] = int(cand_seq[i])
                            n_cp_here += 1
                    stats["seq_copied"] += n_cp_here
                grid[:, s, v] = ch_np
                lp_bar += lp_step.cpu().numpy()
                for i in range(n_tot):
                    pm.decide(i, v, int(ch_np[i]))
                stats["decisions"] += n_tot - (int(ok_seq.sum()) if ok_seq is not None else 0)

                # Baroque Fortspinnung: plan figure reuse on beat onsets & record clean free figures at beat end
                bi_now_f = int(beat_of_step[s])
                bs_f, be_f = int(starts[bi_now_f]), int(ends[bi_now_f])
                if s == bs_f:
                    ok_key_f = plan_key_s[s]
                    in_cad_f = (final_chord is not None and s >= final_chord["from"]) or (
                        "to_cad" in p and int(p["to_cad"][s]) <= 2
                    )
                    for i in range(n_tot):
                        active_fig[i][v] = None
                        if in_cad_f or dc_q is not None or (s, v) in dim_seq_at or (s, v) in step_hints:
                            continue
                        t_on = int(ch_np[i])
                        if not (NOTE0 <= t_on < NOTE0 + N_NOTES):
                            continue
                        m0_f = MIDI_LO + t_on - NOTE0
                        # Look for a clean figure of this voice from the last 4 bars
                        for rec_b, rec_fig in reversed(voice_figs[i][v]):
                            if bi_now_f - rec_b > 4 * bar_beats_cnt or rec_b >= bi_now_f:
                                continue
                            cur_m_f = m0_f
                            tgt_map: dict[int, int] = {}
                            fit_ok = True
                            for r_off, r_iv in rec_fig:
                                if bs_f + r_off >= be_f or forced[bs_f + r_off, v] >= 0:
                                    fit_ok = False
                                    break
                                cur_m_f += r_iv
                                if cur_m_f < 38 or cur_m_f > 84:
                                    fit_ok = False
                                    break
                                if ok_key_f is not None and (cur_m_f % 12) not in ok_key_f:
                                    fit_ok = False
                                    break
                                tgt_map[r_off] = cur_m_f
                            if fit_ok and tgt_map:
                                active_fig[i][v] = (bi_now_f, tgt_map)
                                break
                elif s == be_f - 1 and (forced[bs_f:be_f, v] < 0).all():
                    for i in range(n_tot):
                        t0_b = int(grid[i, bs_f, v])
                        if not (NOTE0 <= t0_b < NOTE0 + N_NOTES):
                            continue
                        pts = [(0, MIDI_LO + t0_b - NOTE0)]
                        for off_b in range(1, be_f - bs_f):
                            tb_i = int(grid[i, bs_f + off_b, v])
                            if NOTE0 <= tb_i < NOTE0 + N_NOTES:
                                pts.append((off_b, MIDI_LO + tb_i - NOTE0))
                        if 2 <= len(pts) <= 4:
                            ivs = [(pts[k_p][0], pts[k_p][1] - pts[k_p - 1][1]) for k_p in range(1, len(pts))]
                            uniq_p = len({p_m for _, p_m in pts})
                            # Never memorize 2-pitch ping-pong oscillations (e.g. A-B-A or A-B-A-B)!
                            not_osc = (len(pts) == 2) or (uniq_p >= 3)
                            if not_osc and all(1 <= abs(iv_p) <= 5 for _, iv_p in ivs):
                                vf = [e for e in voice_figs[i][v] if bi_now_f - e[0] <= 4 * bar_beats_cnt and e[1] != ivs]
                                vf.append((bi_now_f, ivs))
                                voice_figs[i][v] = vf[-4:]

                # Track beat-onset skeleton agreement on sample 0
                if s in step_to_beat:
                    bi_now = step_to_beat[s]
                    tgt_t = int(skel_tok[bi_now, v])
                    if tgt_t >= NOTE0:
                        stats["beat_skel_total"] += 1
                        cur_t = int(ch_np[0])
                        if cur_t == hold and pm.pitch[0, v] >= 0:
                            cur_t = NOTE0 + int(pm.pitch[0, v]) - MIDI_LO
                        if cur_t == tgt_t:
                            stats["beat_skel_match"] += 1

        # Bar-level K-candidate selection + 1-bar dead-end backtracking!
        if K > 1:
            a0 = max(prompt_steps, s0_k)
            did_backtrack = False
            for gi in range(n_out):
                idx = np.arange(gi * K, (gi + 1) * K)
                harmony = [
                    bar_harmony_cost(grid[i, :s1_k], starts[b0_k:b1_k], ends[b0_k:b1_k],
                                     a0, plan_chord_s, meta, fixed, pm.pedal)
                    for i in idx
                ]
                scores = [
                    bar_score_v2(grid[i, :s1_k], a0, s1_k, meta)
                    + skel_adherence_w * skel_adherence_cost(grid[i], b0_k, b1_k)
                    + cs_invention_cost(grid[i], a0, s1_k, beat_steps, cs_span_s3)
                    + cs_return_cost(
                        grid[i], a0, s1_k, p, dim_copy_at,
                        shift_override={
                            k_ov: dim_copy_shifts[i][ci_ov]
                            for k_ov, ci_ov in dim_copy_seg.items()
                            if a0 <= k_ov[0] < s1_k and ci_ov in dim_copy_shifts[i]
                        },
                    )
                    + rrole_adherence_cost(grid[i], a0, s1_k, beat_steps, rrole_s, forced)
                    + _cadence_and_resolution_bar_cost(
                        grid[i], a0, s1_k, starts, beat_steps, tonic,
                        cad_dom_lt_s, final_chord, fc_third_s3,
                        plan_chord_s, plan_sev_s, plan_dom7_s, forced,
                    )
                    + harmony[j][0] + 12.0 * float(bar_dead_ends[i])
                    - select_lambda * lp_bar[i]
                    for j, i in enumerate(idx)
                ]
                bar_dead_ends[idx] += [bad for _, bad in harmony]
                best_pos = int(np.argmin(scores))
                if motif_starts:
                    histories = [motif_starts[a0][gi].fork() for _ in idx]
                    timing = [h.score(grid[i, a0:s1_k], fixed[a0:s1_k])
                              for h, i in zip(histories, idx)]
                    # A musical preference may only displace the baseline winner
                    # if both the dead-end count and harmony cost are no worse.
                    baseline = best_pos
                    eligible = [j for j, i in enumerate(idx)
                                if bar_dead_ends[i] <= bar_dead_ends[idx[baseline]]
                                and harmony[j][0] <= harmony[baseline][0]]
                    best_pos = min(eligible, key=lambda j: scores[j] - motif_timing_weight * timing[j])
                    stats["motif_selection_changes"] += int(best_pos != baseline)
                    motif_starts.setdefault(s1_k, [None] * n_out)[gi] = histories[best_pos]
                best = idx[best_pos]
                # Retry the preceding bar when the selected candidate has a dead end.
                if (first_gen_bar is not None and bar_k > first_gen_bar
                        and bar_dead_ends[best] > 0
                        and bar_bt_cnt.get(bar_k, 0) < 2 and (bar_k - 1) in bar_snaps):
                    bar_bt_cnt[bar_k] = bar_bt_cnt.get(bar_k, 0) + 1
                    stats["backtracks"] += 1
                    g_s, pm_s, vf_s, af_s = bar_snaps[bar_k - 1]
                    grid[:, :g_s.shape[1]] = g_s
                    grid[:, g_s.shape[1]:] = rest
                    _restore_pm(pm_s)
                    voice_figs = [[list(vf_v) for vf_v in vf_i] for vf_i in vf_s]
                    active_fig = [[af_v for af_v in af_i] for af_i in af_s]
                    bar_k -= 1
                    did_backtrack = True
                    break
                others = idx[idx != best]
                grid[others, :s1_k] = grid[best, :s1_k]
                pm.copy_from(best, others)
                for oi_c in others:
                    voice_figs[int(oi_c)] = [list(vf_v) for vf_v in voice_figs[int(best)]]
                    active_fig[int(oi_c)] = [None for _ in range(nv)]
                    dim_copy_shifts[int(oi_c)] = dict(dim_copy_shifts[int(best)])
            if did_backtrack:
                continue
        bar_k += 1

    out = grid[::K]
    if stats["beat_skel_total"]:
        stats["beat_skel_match_pct"] = round(100.0 * stats["beat_skel_match"] / stats["beat_skel_total"], 1)
    return out, stats
