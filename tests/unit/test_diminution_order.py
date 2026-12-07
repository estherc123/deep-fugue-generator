import numpy as np
import pytest

from fugue_data.generator.bach_rules import sounding
from fugue_data.generator.beat_harmony import beat_harmony_cost
from fugue_data.generator.encode import MIDI_LO, NOTE0, STOI
from fugue_data.generator.train_diminution import _bar_music_chunk, _bar_skel_chunk


@pytest.mark.parametrize("nv", [3, 4])
def test_diminution_stream_permutation(nv):
    grid = np.arange(4 * nv).reshape(4, nv)
    coords = {k: np.arange(4) for k in ("bar", "beat", "sub", "prog")}
    p = dict(nv=nv, grid=grid, role=grid + 10, pnote=grid + 20, epc=grid + 30,
             feats=coords, has_plan=True, to_cad=np.zeros(4), cad_key=np.zeros(4),
             pedal=np.zeros(4))
    bd = dict(bar_beats=[(0, 2)], starts=[0, 2], ends=[2, 4], skel_tok=grid[::2],
              skel_attr=grid[1::2], feats_b={**coords, "key": np.arange(2)}, role_b=grid[::2])
    order = [nv - 1, *range(nv - 1)]
    for build in (_bar_skel_chunk, _bar_music_chunk):
        old = build(p, bd, 0, True)
        new = build(p, bd, 0, True, "bass_first")
        for before, after in zip(old, new):
            pairs = ((before[k], after[k]) for k in before) if isinstance(before, dict) else [(before, after)]
            for canonical, emitted in pairs:
                np.testing.assert_array_equal(emitted.reshape(-1, nv), canonical.reshape(-1, nv)[:, order])
        np.testing.assert_array_equal(new[2]["voice"][:nv], np.array(order) + 1)


def test_beat_cost_requires_real_resolution_and_exempts_pedal():
    held = STOI["HOLD"]
    grid = np.full((4, 3), held)
    grid[0] = NOTE0 + np.array([67, 64, 50]) - MIDI_LO
    pcs = {0, 4, 7}

    def cost(pedal=False):
        snd, _ = sounding(grid)
        return beat_harmony_cost(grid, snd, 1, 4, pcs, (0, False), pedal=pedal)

    assert cost() == 25
    assert cost(pedal=True) == 0
    grid[3, -1] = NOTE0 + 48 - MIDI_LO
    assert cost() == 0
    grid[2, -1] = STOI["REST"]
    assert cost() == 25


def test_future_failure_credit_follows_emission_order_and_musical_time():
    from fugue_data.generator.rewards_hier import discounted_failure_costs

    events = np.zeros((10, 3), dtype=np.float32)
    events[5, 2] = 2  # bass is first at step 5
    costs = discounted_failure_costs(events, [2, 0, 1], beat_steps=4)
    assert costs[15] == 2
    assert costs[3] == pytest.approx(1)
    assert np.all(np.diff(costs[:16]) > 0)
    assert np.all(costs[16:] == 0)
    assert events.sum() == 2


def test_pinned_attack_after_free_leap_has_no_legal_alternative():
    from fugue_data.generator.rewards_hier import score_diminution_rollout

    grid = np.full((8, 3), STOI["REST"])
    grid[3, 2] = NOTE0 + 40 - MIDI_LO
    grid[4, 2] = NOTE0 + 60 - MIDI_LO
    fixed = np.zeros_like(grid, dtype=bool)
    for first_fixed, second_fixed, expected in [(False, False, 1), (False, True, 2), (True, True, 0)]:
        events = np.zeros_like(grid, dtype=np.float32)
        fixed[3:5, 2] = [first_fixed, second_fixed]
        score_diminution_rollout(grid, 1, 8, meter=(4, 4), tonic=0, mode="major",
                                 bar_steps=16, beat_steps=4, keys=[(0, False)] * 8,
                                 skel_tok=grid[::4], starts_b=np.array([0, 4]),
                                 forced_mask=fixed, failure_events=events, last_voice=1)
        assert events[4, 2] == expected


def test_pinned_bass_retains_cadential_chord_in_a_compatible_inversion():
    from fugue_data.generator import harmony
    from fugue_data.generator.harmony_neural import (
        _fixed_bass_mask, _legacy_allowed_to_mask, _STATE_ROOT_REL, _STATE_BASS_REL, _STATE_QUAL,
    )

    root_position = _legacy_allowed_to_mask(harmony.state_ids(0, ("maj",), (0,)))
    mask = _fixed_bass_mask(root_position, 7)
    assert mask.any()
    assert np.all(_STATE_BASS_REL[mask] == 7)
    assert np.all(_STATE_ROOT_REL[mask] == 0)
    assert all(_STATE_QUAL[i] == "maj" for i in np.flatnonzero(mask))
    fallback = _fixed_bass_mask(root_position, 1)
    assert fallback.any() and np.all(_STATE_BASS_REL[fallback] == 1)
