"""Unit tests for Path 2 invertible Countersubject scoring and key-aware transposition."""

from __future__ import annotations

import numpy as np

from fugue_data.generator.countersubject import (
    cs_best_octave_shift,
    cs_invention_cost,
    cs_return_cost,
    cs_skeleton_invention_cost,
    cs_skeleton_return_cost,
    cs_source_span,
    cs_transpose_pitch,
)
from fugue_data.generator.encode import MIDI_LO, NOTE0, STOI


def _make_grid(n, nv):
    return np.full((n, nv), STOI["REST"], dtype=np.int64)


def _put_note(g, s0, s1, v, midi):
    g[s0, v] = NOTE0 + midi - MIDI_LO
    if s1 > s0 + 1:
        g[s0 + 1:s1, v] = STOI["HOLD"]


def test_cs_transpose_pitch_preserves_diatonic_degrees_minor_to_major():
    # Home tonic B minor (11); Entry 2 in F# minor (rel=7 -> key code 1+7*2+1=16),
    # Return in D major (rel=3 -> key code 1+3*2+0=7).
    key = np.zeros(128, dtype=np.int64)
    key[0:64] = 16   # F# minor
    key[64:128] = 7  # D major
    p = {"tonic": 11, "mode": "minor", "key": key}

    # F#3 (54, degree 1 of F#m) -> D4 (62, degree 1 of D major) with approx shift +8
    assert cs_transpose_pitch(54, p, 16, 80, 8) == 62
    # A3 (57, degree 3 of F#m) -> F#4 (66, degree 3 of D major!) — major 3rd, not chromatic F4!
    assert cs_transpose_pitch(57, p, 16, 80, 8) == 66
    # C#4 (61, degree 5 of F#m) -> A4 (69, degree 5 of D major)
    assert cs_transpose_pitch(61, p, 16, 80, 8) == 69


def test_cs_invention_cost_prefers_invertible_complementary_over_fifths_and_scales():
    # Answer in v1 (4 beats of steady 8th notes), CS in v0 above it
    n = 32
    cs_span = (0, 1, 0, 16)

    # Good CS: 3rds & 6ths on beats, contrasting sustained/syncopated rhythm + skip
    g_good = _make_grid(n, 3)
    ans_p = [60, 62, 64, 65, 67, 65, 64, 62]
    for k, m in enumerate(ans_p):
        _put_note(g_good, 2 * k, 2 * k + 2, 1, m)
    # CS hits E4(64, M3 above C4), syncopates at step 3, A4(69, M3 above F4), B4(71, m6/M3)
    _put_note(g_good, 0, 3, 0, 64)
    _put_note(g_good, 3, 7, 0, 69)
    _put_note(g_good, 7, 11, 0, 72)
    _put_note(g_good, 11, 16, 0, 67)

    # Bad CS: lockstep 8th notes running straight up a scale, hitting beat 5ths & >octave
    g_bad = _make_grid(n, 3)
    for k, m in enumerate(ans_p):
        _put_note(g_bad, 2 * k, 2 * k + 2, 1, m)
    bad_cs = [67, 69, 71, 72, 74, 76, 77, 79]  # beat 0=G4 (P5), beat 1=B4 (P5), straight scale!
    for k, m in enumerate(bad_cs):
        _put_note(g_bad, 2 * k, 2 * k + 2, 0, m)

    c_good = cs_invention_cost(g_good, 0, 16, 4, cs_span)
    c_bad = cs_invention_cost(g_bad, 0, 16, 4, cs_span)
    assert c_good < c_bad - 5.0


def test_cs_skeleton_invention_cost_penalizes_beat_fifths():
    skel_3rd = np.full((4, 3), STOI["REST"], dtype=np.int64)
    skel_5th = np.full((4, 3), STOI["REST"], dtype=np.int64)
    for b in range(4):
        skel_3rd[b, 1] = NOTE0 + (60 - MIDI_LO)
        skel_3rd[b, 0] = NOTE0 + (64 - MIDI_LO)  # M3
        skel_5th[b, 1] = NOTE0 + (60 - MIDI_LO)
        skel_5th[b, 0] = NOTE0 + (67 - MIDI_LO)  # P5
    starts = np.array([0, 4, 8, 12])
    span = (0, 1, 0, 16)
    assert cs_skeleton_invention_cost(skel_3rd, starts, 0, 4, span) < cs_skeleton_invention_cost(skel_5th, starts, 0, 4, span)


def test_cs_return_cost_rewards_exact_diatonic_restatement():
    p = {"tonic": 0, "mode": "minor", "key": np.zeros(64, dtype=np.int64)}
    g_match = _make_grid(64, 3)
    g_drift = _make_grid(64, 3)
    for g in (g_match, g_drift):
        _put_note(g, 0, 4, 0, 60)
        _put_note(g, 4, 8, 0, 63)
        _put_note(g, 8, 12, 0, 67)
    # Matching restatement transposed up +12 in voice 1 at steps 32..44
    _put_note(g_match, 32, 36, 1, 72)
    _put_note(g_match, 36, 40, 1, 75)
    _put_note(g_match, 40, 44, 1, 79)
    # Drifting voice
    _put_note(g_drift, 32, 36, 1, 65)
    _put_note(g_drift, 36, 40, 1, 66)
    _put_note(g_drift, 40, 44, 1, 68)

    dim_copy = {(32 + k, 1): (k, 0, 12, k == 0) for k in range(12)}
    assert cs_return_cost(g_match, 32, 44, p, dim_copy) < cs_return_cost(g_drift, 32, 44, p, dim_copy) - 2.5


def test_cs_source_span():
    p = {
        "n_steps": 256,
        "form": {
            "countersubject": True,
            "subject_steps": 32,
            "entries": [
                {"voice": 2, "start": 0},
                {"voice": 1, "start": 32},
                {"voice": 0, "start": 64},
            ],
        },
    }
    assert cs_source_span(p) == (2, 1, 32, 64)


def test_cs_best_octave_shift_avoids_crossing_subject():
    # Grieg-like scenario: Entry 2 CS in F# minor bass (M45..M54) returning in
    # alto (v1) over a D major bass subject (v2, M50..M57). Initial shift=+9
    # maps M45->M54 (below bass M57!), whereas +21 maps M45..M54->M66..M74 cleanly.
    key = np.zeros(400, dtype=np.int64)
    key[64:128] = 1 + 2 * 7 + 1   # F# minor (tonic=11 + 7 = 6, minor)
    key[320:384] = 1 + 2 * 3 + 0  # D major (tonic=11 + 3 = 2, major)
    p = {"tonic": 11, "mode": "minor", "key": key}
    src_pitches = [(64, 320, 45), (68, 324, 47), (72, 328, 45), (76, 332, 54)]
    forced_at = {(320, 2): 50, (324, 2): 54, (328, 2): 57, (332, 2): 57}
    sh_opt = cs_best_octave_shift(src_pitches, p, approx_shift=9, dst_voice=1, forced_at=forced_at, nv=3)
    assert sh_opt == 21
