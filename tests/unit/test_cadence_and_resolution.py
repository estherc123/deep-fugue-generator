"""Unit tests for pre-cadence leading tone, chordal-7th downward resolution,
beat upper-voice/off-chord resolution, and final-chord planned third preservation."""

import numpy as np

from fugue_data.generator.encode import MIDI_LO, NOTE0, STOI
from fugue_data.generator.repair import repair
from fugue_data.generator.rewards_hier import classify_seventh_resolutions, score_diminution_rollout
from fugue_data.generator.sample import ParallelMask, _seventh_pcs
from fugue_data.generator.sample_hier import (
    N_NOTES,
    _cadence_and_resolution_bar_cost,
    _cadence_beat_maps,
    _chromatic_crawl_ban,
    _dim_seq_respects_obligation,
    _final_chord_third_pc,
    _oblig_non_seventh_ban,
    _offbeat_ook_ban,
    _prebeat_trapped_diss_ban,
)


def _tok(midi: int) -> int:
    return NOTE0 + midi - MIDI_LO


def test_seventh_pcs_identifies_chordal_seventh():
    # Edom7 = {E=4, G#=8, B=11, D=2} -> 7th is D (2)
    assert _seventh_pcs({4, 8, 11, 2}) == {2}
    # Gmin7 = {G=7, Bb=10, D=2, F=5} -> 7th is F (5)
    assert _seventh_pcs({7, 10, 2, 5}) == {5}
    # Cmaj7 = {C=0, E=4, G=7, B=11} -> 7th is B (11)
    assert _seventh_pcs({0, 4, 7, 11}) == {11}
    # Plain triad -> empty
    assert _seventh_pcs({0, 4, 7}) == set()


def test_chordal_seventh_forces_downward_stepwise_resolution():
    # Edom7 on beat 0: v0=D5(74, chordal 7th!), v1=G#4(68), v2=E3(52), v3=E2(40)
    pm = ParallelMask(1, 4, beat_steps=6)
    pm.diss_rules = True
    pm.chord_pcs_at = [{4, 8, 11, 2}] * 12
    pm.chord_seventh_at = [{2}] * 12

    row0 = np.array([[_tok(74), _tok(68), _tok(52), _tok(40)]], dtype=np.int64)
    pm.start_step(row0, s=1)
    assert pm.oblig[0, 0] == 2
    _, pen = pm.melodic_rules(0, 0)
    # Downward steps C#5(73) and C5(72) incur zero oblig penalty; upward E5(76) and leaps incur penalty
    assert pen[73 - MIDI_LO] < pen[76 - MIDI_LO]
    assert pen[72 - MIDI_LO] < pen[71 - MIDI_LO]
    assert pen[72 - MIDI_LO] < pen[79 - MIDI_LO]


def test_held_off_chord_beat_soprano_cannot_leap_away():
    # Reproduces BWV 543 Sample 2 bar 53: v0=G5(79) held over Dmin ({2,5,9})
    # against bass G2(43) and inner F4(65)/F3(53) — consonant with bass (octave),
    # but off-chord AND clashing M2 against F!
    pm = ParallelMask(1, 4, beat_steps=6)
    pm.diss_rules = True
    pm.chord_pcs_at = [{2, 5, 9}] * 12
    # v0 struck G5 at step 0, then held onto beat step 6
    pm.start_step(np.array([[_tok(79), _tok(65), _tok(53), _tok(43)]], dtype=np.int64), s=1)
    pm.start_step(np.array([[STOI["HOLD"], _tok(65), _tok(53), _tok(43)]], dtype=np.int64), s=7)
    assert pm.oblig[0, 0] == 2
    _, pen = pm.melodic_rules(0, 0)
    # Downward step F5(77) incurs zero oblig penalty; leaping down to D5(74) is penalized
    assert pen[77 - MIDI_LO] < pen[74 - MIDI_LO]


def test_cadence_beat_maps_and_pre_cadence_leading_tone_cost():
    starts = np.arange(0, 120, 6, dtype=np.int64)
    p = {
        "form": {
            "cadences": [
                {"step": 36, "type": "PAC", "key": [0, True]},     # A minor -> LT = G# (8)
                {"step": 114, "type": "final", "key": [0, True]},  # final chord starts at 108 -> dom beat at 102
            ]
        },
        "final_chord": {"from": 108, "pcs": {9, 1, 4}, "bass": {9}},
    }
    dom_lt_b, res_b = _cadence_beat_maps(p, starts, tonic=9)
    # Beat 6 is step 36 -> dom beat is beat 5 (step 30), LT = 8 (G#)
    assert dom_lt_b[5] == (8, 9)
    assert res_b[6] == (9, 8, "PAC")
    # Final chord starts at step 108 (beat 18) -> dom beat is beat 17 (step 102)
    assert dom_lt_b[17] == (8, 9)
    assert _final_chord_third_pc(p["final_chord"]) == 1  # C# (Picardy 3rd in A minor)

    # Bar cost penalizes missing LT on pre-cadence dominant beat and missing final third
    g_with_lt = np.full((120, 3), STOI["HOLD"], dtype=np.int64)
    g_no_lt = np.full((120, 3), STOI["HOLD"], dtype=np.int64)
    # Pre-cadence dominant at step 30: with G#4(68) vs without G# (only E4/B3/E2)
    g_with_lt[30] = [_tok(68), _tok(59), _tok(40)]
    g_no_lt[30] = [_tok(64), _tok(59), _tok(40)]
    cad_dom_s = {30: (8, 9)}
    c_ok = _cadence_and_resolution_bar_cost(
        g_with_lt, 24, 36, starts, 6, 9, cad_dom_s, None, None, [None] * 120, [None] * 120, [False] * 120
    )
    c_bad = _cadence_and_resolution_bar_cost(
        g_no_lt, 24, 36, starts, 6, 9, cad_dom_s, None, None, [None] * 120, [None] * 120, [False] * 120
    )
    assert c_bad >= c_ok + 12.0

    # Final chord at step 108..120: with C#5(73) vs missing C# (only A4/E4/A2)
    g_with_3 = np.full((120, 3), STOI["HOLD"], dtype=np.int64)
    g_no_3 = np.full((120, 3), STOI["HOLD"], dtype=np.int64)
    g_with_3[108] = [_tok(73), _tok(64), _tok(45)]
    g_no_3[108] = [_tok(69), _tok(64), _tok(45)]
    c3_ok = _cadence_and_resolution_bar_cost(
        g_with_3, 108, 120, starts, 6, 9, {}, p["final_chord"], 1, [None] * 120, [None] * 120, [False] * 120
    )
    c3_bad = _cadence_and_resolution_bar_cost(
        g_no_3, 108, 120, starts, 6, 9, {}, p["final_chord"], 1, [None] * 120, [None] * 120, [False] * 120
    )
    assert c3_bad >= c3_ok + 15.0


def test_repair_preserves_final_chord_planned_third():
    # 2-bar 3-voice piece ending on A major (Picardy third C#=1) at step 12..24
    # Introduce a par5 into the final chord on v1 (E4), keeping v0=C#5(73) as sole 3rd
    g = np.full((24, 3), STOI["HOLD"], dtype=np.int64)
    g[0] = [_tok(71), _tok(62), _tok(40)]   # B4, D4, E2 (V7)
    g[12] = [_tok(73), _tok(64), _tok(45)]  # C#5, E4, A2 (I with Picardy 3rd C#)
    fixed = np.zeros((24, 3), dtype=bool)
    kw = {"meter": (6, 8), "tonic": 9, "mode": "minor", "keys": [(9, True)] * 24}
    g2, _ = repair(
        g, fixed, kw, bar=12, start=0,
        final_from=12, final_pcs={9, 1, 4}, bass_pcs={9}, beat_steps=6,
    )
    # Final chord must STILL contain C# (pc == 1)
    pcs_end = {(int(g2[12, v]) - NOTE0 + MIDI_LO) % 12 for v in range(3) if g2[12, v] >= NOTE0}
    assert 1 in pcs_end


def _snd_of(g: np.ndarray) -> np.ndarray:
    T, V = g.shape
    snd = np.full((T, V), -1, dtype=np.int32)
    cur = np.full(V, -1, dtype=np.int32)
    for t in range(T):
        for v in range(V):
            tk = int(g[t, v])
            if tk == STOI["REST"]:
                cur[v] = -1
            elif tk >= NOTE0:
                cur[v] = MIDI_LO + tk - NOTE0
        snd[t] = cur
    return snd


def test_classify_seventh_resolutions_all_six_modes():
    starts = np.array([0, 4, 8, 12], dtype=np.int64)
    # Beat 0: Cmaj / prep; Beat 1 (s=4): Edom7 ({4,8,11,2}, 7th=D=2); Beat 2 (s=8): Amin ({9,0,4})
    plan_ch = [{0, 4, 7}] * 4 + [{4, 8, 11, 2}] * 4 + [{9, 0, 4}] * 8
    plan_sev = [None] * 4 + [{2}] * 4 + [None] * 8
    plan_dom7 = [False] * 4 + [True] * 4 + [False] * 8

    def _run(build_fn):
        g = np.full((16, 3), STOI["HOLD"], dtype=np.int64)
        g[0] = [_tok(72), _tok(64), _tok(48)]
        build_fn(g)
        ev = classify_seventh_resolutions(
            g, _snd_of(g), 0, 16, starts, 4, tonic=9,
            plan_chord_s=plan_ch, plan_sev_s=plan_sev, plan_dom7_s=plan_dom7,
        )
        return [cat for sb, v, cat, _, _ in ev if sb == 4 and v == 0]

    # 1. direct_down: D5(74) -> C5(72)
    assert _run(lambda g: (g.__setitem__(4, [_tok(74), _tok(68), _tok(40)]), g.__setitem__(8, [_tok(72), _tok(69), _tok(45)]))) == ["direct_down"]
    # 2. orn_or_arp_down: D5(74) -> B4(71) inside Edom7, then lands on C5(72) on Amin!
    def _orn(g):
        g[4] = [_tok(74), _tok(68), _tok(40)]
        g[6, 0] = _tok(71)
        g[8] = [_tok(72), _tok(69), _tok(45)]
    assert _run(_orn) == ["orn_or_arp_down"]
    # 3. common_tone: D5(74) stays held into Dmin ({2,5,9})
    g_ct = np.full((16, 3), STOI["HOLD"], dtype=np.int64)
    g_ct[0] = [_tok(74), _tok(65), _tok(50)]
    g_ct[4] = [_tok(74), _tok(68), _tok(40)]
    g_ct[8] = [STOI["HOLD"], _tok(69), _tok(50)]
    ev_ct = classify_seventh_resolutions(
        g_ct, _snd_of(g_ct), 0, 16, starts, 4, tonic=9,
        plan_chord_s=[{2, 5, 9}] * 4 + [{4, 8, 11, 2}] * 4 + [{2, 5, 9}] * 8,
        plan_sev_s=plan_sev, plan_dom7_s=plan_dom7,
    )
    assert [c for sb, v, c, _, _ in ev_ct if sb == 4 and v == 0] == ["common_tone"]
    # 4. passing_up: C5(72) -> D5(74) -> E5(76) on Amin
    assert _run(lambda g: (g.__setitem__(4, [_tok(74), _tok(68), _tok(40)]), g.__setitem__(8, [_tok(76), _tok(69), _tok(45)]))) == ["passing_up"]
    # 5. transferred: v0 leaps D5(74)->A4(69), while v1 picks up C4(60) on Amin
    def _trans(g):
        g[0] = [_tok(76), _tok(64), _tok(48)]  # not ascending approach
        g[4] = [_tok(74), _tok(68), _tok(40)]
        g[8] = [_tok(69), _tok(60), _tok(45)]
    assert _run(_trans) == ["transferred"]
    # 6. unresolved: v0 leaps D5(74)->A4(69) and NO voice plays C/C# on Amin!
    def _unres(g):
        g[0] = [_tok(76), _tok(64), _tok(48)]
        g[4] = [_tok(74), _tok(68), _tok(40)]
        g[8] = [_tok(69), _tok(64), _tok(45)]
    assert _run(_unres) == ["unresolved"]


def test_parallel_mask_sev_target_survives_intra_chord_arpeggio():
    pm = ParallelMask(1, 3, beat_steps=4)
    pm.diss_rules = True
    # Steps 0..3: Cmaj7 ({0,4,7,11}, 7th=B=11); steps 4..7: Fmaj ({5,9,0})
    pm.chord_pcs_at = [{0, 4, 7, 11}] * 4 + [{5, 9, 0}] * 4
    pm.chord_seventh_at = [{11}] * 4 + [None] * 4
    pm.start_step(np.array([[_tok(71), _tok(64), _tok(48)]], dtype=np.int64), s=1)
    assert int(pm.sev_target[0, 0]) == 71  # B4 recorded as active 7th
    # Arpeggiate B4 -> G4(67) inside the same Cmaj7 chord at step 1 -> sev_target stays 71!
    pm.start_step(np.array([[_tok(67), STOI["HOLD"], STOI["HOLD"]]], dtype=np.int64), s=2)
    assert int(pm.sev_target[0, 0]) == 71
    # Resolve to A4(69) -> sev_target clears!
    pm.start_step(np.array([[_tok(69), STOI["HOLD"], STOI["HOLD"]]], dtype=np.int64), s=3)
    assert int(pm.sev_target[0, 0]) == -1


def test_diminution_reward_credits_ornamental_and_penalizes_unresolved_seventh():
    # Compare two 4-bar 3-voice grids: identical except beat 5 Edom7 (7th=D5) resolves
    # ornamentally (D5->B4->C5) vs truly unresolved (D5->A4 with no C in any voice).
    from fugue_data.generator.labels import QUAL_NAMES
    edom7_code = 2 + QUAL_NAMES.index("dom7") * 12 + ((4 - 9) % 12)  # Edom7 in tonic=A(9)
    amin_code = 2 + QUAL_NAMES.index("min") * 12 + 0                  # Amin in tonic=A(9)
    chords_b = np.array([amin_code, edom7_code, amin_code, amin_code] * 2, dtype=np.int64)
    starts_b = np.arange(0, 32, 4, dtype=np.int64)
    skel_tok = np.full((8, 3), _tok(69), dtype=np.int64)
    keys = [(9, True)] * 32

    def _score_case(ornamental: bool):
        g = np.full((32, 3), STOI["HOLD"], dtype=np.int64)
        for b in range(0, 32, 16):
            g[b] = [_tok(76), _tok(64), _tok(45)]
            g[b + 4] = [_tok(74), _tok(68), _tok(40)]  # Edom7 with soprano 7th D5
            if ornamental:
                g[b + 6, 0] = _tok(71)                # ornamental B4 inside Edom7
                g[b + 8] = [_tok(72), _tok(69), _tok(45)]  # lands on C5!
            else:
                g[b + 8] = [_tok(69), _tok(64), _tok(45)]  # unresolved leap to A4!
            g[b + 12] = [_tok(69), _tok(64), _tok(45)]
        fe = np.zeros((32, 3), dtype=np.float32)
        _, comps = score_diminution_rollout(
            g, 16, 32, meter=(4, 4), tonic=9, mode="minor",
            bar_steps=16, beat_steps=4, keys=keys, skel_tok=skel_tok,
            starts_b=starts_b, chords=chords_b, failure_events=fe,
        )
        return comps["seventh_res"], float(fe.sum())

    r_orn, fe_orn = _score_case(True)
    r_unres, fe_unres = _score_case(False)
    assert r_orn > 0.5
    assert r_unres < -2.0
    assert fe_orn == 0.0
    assert fe_unres >= 1.0


def test_dim_seq_respects_obligation_blocks_grieg_bar18_leap():
    # Grieg bar 18 s=276: A5(81) was an off-chord m7 over B2 (oblig=1); sequence tried to leap -7st to D5(74)
    assert not _dim_seq_respects_obligation(oblig=1, oblig_hard=False, sev_target=-1, prev_pitch=81, cand_pitch=74)
    # Stepwise resolution A5(81) -> G5(79) or B5(83) is allowed
    assert _dim_seq_respects_obligation(oblig=1, oblig_hard=False, sev_target=-1, prev_pitch=81, cand_pitch=79)
    assert _dim_seq_respects_obligation(oblig=1, oblig_hard=False, sev_target=-1, prev_pitch=81, cand_pitch=83)
    # Chordal 7th D5(74): sequence hard-copy only allowed if stepping down to C#5(73) or C5(72)
    assert not _dim_seq_respects_obligation(oblig=2, oblig_hard=False, sev_target=74, prev_pitch=74, cand_pitch=69)
    assert _dim_seq_respects_obligation(oblig=2, oblig_hard=False, sev_target=74, prev_pitch=74, cand_pitch=72)
    # Holding a chordal 7th across a beat boundary blocked unless common tone of new triad
    assert not _dim_seq_respects_obligation(
        oblig=2, oblig_hard=False, sev_target=74, prev_pitch=74, cand_pitch=74,
        is_hold=True, on_beat=True, triad_pcs={9, 0, 4},
    )
    assert _dim_seq_respects_obligation(
        oblig=2, oblig_hard=False, sev_target=74, prev_pitch=74, cand_pitch=74,
        is_hold=True, on_beat=True, triad_pcs={2, 5, 9},
    )
    # No active obligation -> any sequence pitch allowed
    assert _dim_seq_respects_obligation(oblig=0, oblig_hard=False, sev_target=-1, prev_pitch=81, cand_pitch=74)


def test_offbeat_ook_ban_blocks_random_accidental_but_allows_approaching_chord():
    cands = np.arange(MIDI_LO, MIDI_LO + N_NOTES, dtype=np.int64)
    d_maj = {2, 4, 6, 7, 9, 11, 1}
    b_min = {11, 2, 6}
    e_dom7 = {4, 8, 11, 2}  # contains G# (8)
    # Grieg bar 18 s=274: D major, B:min -> B:min: G#5(80) MUST be banned!
    ban = _offbeat_ook_ban(cands, d_maj, b_min, b_min)
    assert ban[80 - MIDI_LO]
    assert not ban[79 - MIDI_LO]  # G5 in D major -> allowed
    assert not ban[78 - MIDI_LO]  # F#5 in B:min -> allowed
    # Approaching E:dom7 on next beat -> G#5(80) IS allowed!
    ban_mod = _offbeat_ook_ban(cands, d_maj, b_min, e_dom7)
    assert not ban_mod[80 - MIDI_LO]


def test_chromatic_crawl_ban_blocks_unplanned_but_keeps_lament_bass():
    cands = np.arange(MIDI_LO, MIDI_LO + N_NOTES, dtype=np.int64)
    # Grieg bar 18: G5(79) -> G#5(80) -> A5(81) over B:min ({11,2,6}) -> A5 banned!
    ban_g = _chromatic_crawl_ban(cands, prev_pitch=80, prev2_pitch=79, chord_pcs={11, 2, 6})
    assert ban_g[81 - MIDI_LO]
    assert not ban_g[82 - MIDI_LO]
    # WTC I/2 bar 8: B4(71) -> Bb4(70) -> A4(69) over Eb:maj7 ({3,7,10,2}) -> A4 banned!
    ban_w = _chromatic_crawl_ban(cands, prev_pitch=70, prev2_pitch=71, chord_pcs={3, 7, 10, 2})
    assert ban_w[69 - MIDI_LO]
    # Authentic Bach lament bass: B4(71) -> Bb4(70) -> A4(69) landing on F:maj ({5,9,0}) -> A4 ALLOWED!
    ban_ok = _chromatic_crawl_ban(cands, prev_pitch=70, prev2_pitch=71, chord_pcs={5, 9, 0})
    assert not ban_ok[69 - MIDI_LO]


def test_prebeat_trapped_diss_ban_catches_forced_voice_trap():
    cands = np.arange(MIDI_LO, MIDI_LO + N_NOTES, dtype=np.int64)
    diss_any = np.zeros(len(cands), dtype=bool)
    # Suppose next beat is Eb:maj ({3,7,10}) with a forced voice w=1 at G4(67).
    # For soprano v=0, pitch F#4(66) is off-chord and its only chord-tone stepwise target
    # in {3,7,10} is G4(67) (wait: G4 doesn't cross v=1 at G4), whereas F4(65) has only Eb4(63)
    # and G4(67) — if forced v=1 is at F#4(66), BOTH G4(67, m2 clash!) and Eb4(63, crosses below 66!)
    # are blocked, so F4(65) is trapped!
    diss_any[65 - MIDI_LO] = True
    ban = _prebeat_trapped_diss_ban(
        cands, diss_any, chord_pcs_now={0, 4, 7}, chord_pcs_next={3, 7, 10},
        voice=0, forced_next_pitches=[(1, 66)],
    )
    assert ban[65 - MIDI_LO]
    # Meanwhile A4(69) can step up to Bb4(70) (not clashing with F#4(66) and >= 66) -> allowed!
    diss_any[69 - MIDI_LO] = True
    ban2 = _prebeat_trapped_diss_ban(
        cands, diss_any, chord_pcs_now={0, 4, 7}, chord_pcs_next={3, 7, 10},
        voice=0, forced_next_pitches=[(1, 66)],
    )
    assert not ban2[69 - MIDI_LO]


def test_offbeat_chord_tone_not_obligated_by_other_voice_passing_tone():
    # Reproduces BWV 543 bar 12 beat 3.75 (s=143): E:min ({4, 7, 11}), v1=F#4(66) off-chord passing tone
    # against v2=E3(52) chord tone -> ONLY F#4 owes stepwise resolution, NOT E3!
    pm = ParallelMask(1, 4, beat_steps=6)
    pm.diss_rules = True
    pm.chord_pcs_at = [{4, 7, 11}] * 12
    row = np.array([[STOI["REST"], _tok(66), _tok(52), STOI["REST"]]], dtype=np.int64)
    pm.start_step(row, s=4)  # b=3 is off-beat (3 % 6 != 0)
    assert int(pm.oblig[0, 1]) == 1  # F#4 (off-chord passing tone) MUST resolve by step
    assert int(pm.oblig[0, 2]) == 0  # E3 (chord tone of E:min) NOT forced off the chord!


def test_oblig_non_seventh_ban_never_overrides_beat_chord_adherence():
    cands = np.arange(MIDI_LO, MIDI_LO + N_NOTES, dtype=np.int64)
    base_ban = np.zeros(N_NOTES, dtype=bool)
    # Reproduces BWV 543 bar 13 beat 1 (s=144): A:min ({9, 0, 4}), prev_pitch=E3(52), oblig=1.
    # None of E3 +/- 1..2 ({D3, Eb3, F3, F#3}) is in A:min -> must return None so chord_ban stays active!
    assert _oblig_non_seventh_ban(cands, prev_pitch=52, oblig=1, base_ban=base_ban, on_beat=True, chord_pcs={9, 0, 4}) is None
    # Genuine 4-3 suspension F4(65) resolving down into C:maj ({0, 4, 7}) -> still forces downward step E4(64)!
    ob = _oblig_non_seventh_ban(cands, prev_pitch=65, oblig=2, base_ban=base_ban, on_beat=True, chord_pcs={0, 4, 7})
    assert ob is not None
    assert not ob[64 - MIDI_LO]  # E4 allowed
    assert ob[67 - MIDI_LO]      # leap to G4 banned
