import numpy as np
import pytest

pytest.importorskip("torch")
from fugue_data.generator.encode import NOTE0, STOI
from fugue_data.generator.sample_hier import _recent_fast_steps


def test_turning_and_crossing_a_barline_continue_a_fast_stepwise_passage():
    line = np.full(19, STOI["HOLD"])
    line[12:19:2] = NOTE0 + np.array([45, 47, 46, 44])
    forced = np.full(len(line), -1)
    assert _recent_fast_steps(line, forced, 19, 2) == 3
    # A written motif or a rest separates two independently shaped phrases.
    forced[15] = STOI["HOLD"]
    assert _recent_fast_steps(line, forced, 19, 2) == 1
    forced[15] = -1
    line[15] = STOI["REST"]
    assert _recent_fast_steps(line, forced, 19, 2) == 1


def test_a_skip_or_a_sustained_arrival_ends_run_pressure():
    line = np.array([NOTE0 + p for p in (45, 47, 48, 50, 54)])
    assert _recent_fast_steps(line, [-1] * 5, 5, 2) == 0
    line = np.array([NOTE0 + 45, NOTE0 + 47, NOTE0 + 48, STOI["HOLD"], STOI["HOLD"]])
    assert _recent_fast_steps(line, [-1] * 5, 5, 2) == 0
