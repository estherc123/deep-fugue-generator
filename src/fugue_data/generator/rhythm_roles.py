"""Per-bar, per-voice rhythmic role extraction and complementary Baroque planning.

Each ``(bar, voice)`` cell is classified into 5 discrete rhythmic roles:

    0 = UNKNOWN      (unconditioned / dropped during training or non-music chunks)
    1 = REST         (silent bar: 0 attacks and >= 75% REST tokens)
    2 = SUSTAINED    (sparse long notes / ties: <= 1.0 attack per beat)
    3 = STEADY_8THS  (moderate contrapuntal motion: 1.0 < rate <= 2.25 attacks/beat)
    4 = ACTIVE_16THS (running 16th-note figure carrier: > 2.25 attacks/beat)

Empirical Bach fugue distribution (60 WTC/organ/AoF fugues):
    REST 15.5% | SUSTAINED 32.1% | STEADY_8THS 33.6% | ACTIVE_16THS 18.8%
    with 0–1 voice in ACTIVE_16THS and 1–2 voices in STEADY_8THS per bar.
"""

from __future__ import annotations

import numpy as np

from .countersubject import cs_source_span
from .encode import NOTE0, STOI
from .skeleton import N_NOTES

RROLE_UNKNOWN = 0
RROLE_REST = 1
RROLE_SUSTAINED = 2
RROLE_STEADY_8THS = 3
RROLE_ACTIVE_16THS = 4
N_RHYTHM_ROLES = 5


def classify_bar_voice_role(seg: np.ndarray, n_beats: int) -> int:
    """Classify one ``(bar, voice)`` 16th-note token slice into ``1..4``."""
    L = len(seg)
    if L == 0:
        return RROLE_REST
    rest = STOI["REST"]
    n_att = int(((seg >= NOTE0) & (seg < NOTE0 + N_NOTES)).sum())
    n_rest = int((seg == rest).sum())
    if n_att == 0 and n_rest >= 0.75 * L:
        return RROLE_REST
    rate = n_att / float(max(1, n_beats))
    if rate <= 1.0:
        return RROLE_SUSTAINED
    if rate <= 2.25:
        return RROLE_STEADY_8THS
    return RROLE_ACTIVE_16THS


def extract_rhythm_roles(grid: np.ndarray, bd: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract ground-truth per-bar ``(n_bars, nv)`` and per-step ``(n_steps, nv)`` rhythm roles."""
    n_steps, nv = grid.shape
    bar_beats = bd["bar_beats"]
    starts = bd["starts"]
    ends = bd["ends"]
    n_bars = len(bar_beats)
    bar_roles = np.zeros((n_bars, nv), dtype=np.int64)
    step_roles = np.zeros((n_steps, nv), dtype=np.int64)
    for bi, (b0, b1) in enumerate(bar_beats):
        s0 = int(starts[b0])
        s1 = int(ends[b1 - 1])
        nb = max(1, b1 - b0)
        for v in range(nv):
            r = classify_bar_voice_role(grid[s0:s1, v], nb)
            bar_roles[bi, v] = r
            step_roles[s0:s1, v] = r
    return bar_roles, step_roles


def _piece_prefers_16ths(p: dict, bd: dict, forced: np.ndarray) -> bool:
    """Infer whether the fugue subject has brisk 16th-note subdivisions."""
    prompt_steps = int(p.get("prompt_steps", 0))
    if prompt_steps <= 0 or forced is None:
        return False
    nv = int(p["nv"])
    # Find the prompt voice with forced notes
    best_rate = 0.0
    for b0, b1 in bd["bar_beats"]:
        s0 = int(bd["starts"][b0])
        s1 = int(bd["ends"][b1 - 1])
        if s0 >= prompt_steps:
            break
        nb = max(1, b1 - b0)
        for v in range(nv):
            seg = forced[s0:min(s1, prompt_steps), v]
            n_att = int(((seg >= NOTE0) & (seg < NOTE0 + N_NOTES)).sum())
            if n_att > 0:
                best_rate = max(best_rate, n_att / float(nb))
    return best_rate > 2.25


def plan_complementary_rhythm_roles(
    p: dict,
    bd: dict,
    forced: np.ndarray | None = None,
) -> np.ndarray:
    """Plan Bach-calibrated complementary per-bar ``rhythm_role`` ``(n_steps, nv)`` for generation.

    Design principles:
      - Forced entries (subject, answer, pedal, pre-entry silence) use their true rhythmic role.
      - Entry bars give the countersubject and 3rd/4th free voices genuinely contrasting
        roles (never 3 voices simultaneously running in 8ths/16ths).
      - Episode bars rotate a single lead carrier (``ACTIVE_16THS`` or ``STEADY_8THS``) across
        voices bar-by-bar while accompanying voices stay ``STEADY_8THS`` / ``SUSTAINED``.
      - Locked polyphonic sequences inherit their source unit's rhythm role.
      - Cadential / final-chord bars settle into ``SUSTAINED``.
    """
    n_steps = int(p["n_steps"])
    nv = int(p["nv"])
    bar_beats = bd["bar_beats"]
    starts = bd["starts"]
    ends = bd["ends"]
    n_bars = len(bar_beats)
    rest = STOI["REST"]

    bar_roles = np.full((n_bars, nv), RROLE_SUSTAINED, dtype=np.int64)
    step_roles = np.full((n_steps, nv), RROLE_SUSTAINED, dtype=np.int64)
    if n_bars == 0:
        return step_roles

    # Pre-index CS source span, returning CS spans, pedal, final chord, and active mask
    cs_span = cs_source_span(p)
    cs_copy_steps: set[tuple[int, int]] = set()
    for q in p.get("copies") or []:
        tv_q = int(q["voice"])
        s0_q = int(q["start"])
        L_q = int(q["length"])
        for sq in range(s0_q, min(n_steps, s0_q + L_q)):
            cs_copy_steps.add((sq, tv_q))

    pedal = p.get("pedal")
    final_chord = p.get("final_chord")
    active = p.get("active")
    to_cad = p.get("to_cad")
    subj_is_16th = _piece_prefers_16ths(p, bd, forced)
    ep_lead_role = RROLE_ACTIVE_16THS if subj_is_16th else RROLE_STEADY_8THS
    ep_mid_role = RROLE_STEADY_8THS if subj_is_16th else RROLE_SUSTAINED

    # Map sequence bars so transposed copies mirror the source bar's rhythm role
    seq_src_bar: dict[tuple[int, int], int] = {}
    bar_of_step = np.zeros(n_steps, dtype=np.int64)
    for bi, (b0, b1) in enumerate(bar_beats):
        bar_of_step[int(starts[b0]):int(ends[b1 - 1])] = bi
    for seq in p.get("poly_sequences") or []:
        a_s = int(seq["start"])
        U_s = int(seq["unit"])
        k_s = int(seq["statements"])
        vs_s = [int(vv) for vv in seq["voices"]]
        for j in range(1, k_s):
            seg_a = a_s + j * U_s
            seg_b = min(n_steps, seg_a + U_s)
            for s_q in range(seg_a, seg_b):
                src_s = s_q - j * U_s
                if src_s < 0:
                    continue
                b_dst = int(bar_of_step[s_q])
                b_src = int(bar_of_step[src_s])
                if b_src < b_dst:
                    for vv in vs_s:
                        if 0 <= vv < nv:
                            seq_src_bar.setdefault((b_dst, vv), b_src)

    ep_rot = 0
    for bi, (b0, b1) in enumerate(bar_beats):
        s0 = int(starts[b0])
        s1 = int(ends[b1 - 1])
        nb = max(1, b1 - b0)
        is_final = final_chord is not None and s1 > int(final_chord["from"])
        is_cad = is_final or (to_cad is not None and int(to_cad[max(s0, s1 - 1)]) <= 2)

        # 1. Determine fixed voices (forced notes, pre-entry rests, pedal, planned resting)
        fixed_role: dict[int, int] = {}
        entry_voices: list[int] = []
        for v in range(nv):
            if forced is not None:
                seg_f = forced[s0:s1, v]
                n_forced_att = int(((seg_f >= NOTE0) & (seg_f < NOTE0 + N_NOTES)).sum())
                n_forced_rest = int((seg_f == rest).sum())
                if n_forced_rest >= 0.75 * len(seg_f) and n_forced_att == 0:
                    fixed_role[v] = RROLE_REST
                    continue
                if n_forced_att >= max(2, nb // 2):
                    fixed_role[v] = classify_bar_voice_role(seg_f, nb)
                    entry_voices.append(v)
                    continue
            if active is not None and (active[s0:s1, v] == 1).mean() >= 0.75:
                fixed_role[v] = RROLE_REST
                continue
            if pedal is not None and v == nv - 1 and (pedal[s0:s1] > 0).mean() >= 0.5:
                fixed_role[v] = RROLE_SUSTAINED
                continue

        free_voices = [v for v in range(nv) if v not in fixed_role]

        # 2. Final / cadential bar: settle free voices into SUSTAINED
        if is_final:
            for v in free_voices:
                fixed_role[v] = RROLE_SUSTAINED
            free_voices = []

        # 3. Entry bar: assign complementary roles to CS and 3rd/4th free voices
        if entry_voices and free_voices:
            max_ent_role = max(fixed_role[v] for v in entry_voices)
            # Identify CS voice in this bar (Entry 2 CS or returning CS copy)
            cs_voices = []
            for v in free_voices:
                is_e2_cs = (cs_span is not None and v == cs_span[0] and s1 > cs_span[2] and s0 < cs_span[3])
                is_ret_cs = any((sq, v) in cs_copy_steps for sq in range(s0, s1, max(1, (s1 - s0) // 4)))
                if is_e2_cs or is_ret_cs:
                    cs_voices.append(v)

            for v in cs_voices:
                if max_ent_role >= RROLE_ACTIVE_16THS:
                    fixed_role[v] = RROLE_SUSTAINED if (bi % 2 == 0) else RROLE_STEADY_8THS
                elif max_ent_role == RROLE_STEADY_8THS:
                    # Complementary to steady-8th theme (e.g. Grieg): alternate sustained / 8ths
                    fixed_role[v] = RROLE_SUSTAINED if (bi % 2 == 1) else RROLE_STEADY_8THS
                else:
                    # Slow subject -> lively CS!
                    fixed_role[v] = RROLE_ACTIVE_16THS if subj_is_16th else RROLE_STEADY_8THS

            rem_free = [v for v in free_voices if v not in fixed_role]
            active_so_far = sum(1 for r in fixed_role.values() if r >= RROLE_STEADY_8THS)
            for idx_r, v in enumerate(rem_free):
                if is_cad:
                    fixed_role[v] = RROLE_SUSTAINED
                elif active_so_far >= 2:
                    # Two voices already moving -> 3rd/4th voice breathes in sustained long notes!
                    fixed_role[v] = RROLE_SUSTAINED
                elif active_so_far == 1:
                    # One voice moving: give gentle steady 8ths on alternating bars, sustained otherwise
                    if idx_r == 0 and (bi + v) % 2 == 0 and max_ent_role <= RROLE_STEADY_8THS:
                        fixed_role[v] = RROLE_STEADY_8THS
                        active_so_far += 1
                    else:
                        fixed_role[v] = RROLE_SUSTAINED
                else:
                    # Slow entry only -> first free voice supplies Baroque forward motion
                    fixed_role[v] = ep_lead_role if idx_r == 0 else RROLE_SUSTAINED
                    active_so_far += 1

        # 4. Episode / free bar (no forced subject entry)
        elif free_voices:
            # First check sequence inheritance
            seq_assigned = []
            for v in free_voices:
                if (bi, v) in seq_src_bar:
                    fixed_role[v] = int(bar_roles[seq_src_bar[(bi, v)], v])
                    seq_assigned.append(v)
            rem_free = [v for v in free_voices if v not in fixed_role]
            if rem_free:
                if is_cad:
                    for v in rem_free:
                        fixed_role[v] = RROLE_SUSTAINED
                else:
                    # Rotate lead Baroque figure carrier across free voices bar-by-bar!
                    lead_idx = ep_rot % len(rem_free)
                    ep_rot += 1
                    has_lead = any(r >= RROLE_STEADY_8THS for r in fixed_role.values())
                    for idx_r, v in enumerate(rem_free):
                        if idx_r == lead_idx and not has_lead:
                            fixed_role[v] = ep_lead_role
                            has_lead = True
                        elif idx_r == (lead_idx + 1) % len(rem_free) and len(rem_free) >= 2:
                            fixed_role[v] = ep_mid_role
                        else:
                            fixed_role[v] = RROLE_SUSTAINED

        for v in range(nv):
            r = int(fixed_role.get(v, RROLE_SUSTAINED))
            bar_roles[bi, v] = r
            step_roles[s0:s1, v] = r

    return step_roles


def rrole_adherence_cost(
    grid: np.ndarray,
    a: int,
    b: int,
    beat_steps: int,
    rrole_s: np.ndarray | None,
    forced: np.ndarray | None = None,
) -> float:
    """Bar-selection cost rewarding free voices that match their planned ``rhythm_role``.

    Operates strictly at bar selection (never distorts token-level duration logits) and
    stays well below forbidden-rule weights (20.0) so contrapuntal safety always wins.
    """
    if rrole_s is None or b <= a:
        return 0.0
    nv = grid.shape[1]
    n_beats = max(1, int(round((b - a) / float(max(1, beat_steps)))))
    cost = 0.0
    for v in range(nv):
        if forced is not None and (forced[a:b, v] >= 0).mean() >= 0.5:
            continue
        target = int(rrole_s[a, v])
        if target == RROLE_UNKNOWN:
            continue
        actual = classify_bar_voice_role(grid[a:b, v], n_beats)
        diff = abs(actual - target)
        if diff == 0:
            cost -= 0.65
        elif diff == 1:
            cost += 1.6 if target == RROLE_REST else 0.45
        else:
            cost += 2.2
    return cost
