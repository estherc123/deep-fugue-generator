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
