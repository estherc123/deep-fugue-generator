from dataclasses import replace

import numpy as np
import pytest

from fugue_data.generator.encode import NOTE0, STOI
from fugue_data.generator.motif_history import MotifHistory, OMEGA, figure


def event(t, v=0):
    return figure([(t + i, NOTE0 + p) for i, p in enumerate((40, 42, 45, 44))], v, 16)


@pytest.mark.parametrize("bar", [6, 12, 16, 24])
def test_exact_recent_boundary_and_older_rotations(bar):
    history = MotifHistory(3, bar)
    now = 4 * bar + 20
    recent, rotary, count, gap = history.encoding(
        event(now), [event(now - 1), event(now - 4 * bar, 1), event(now - 4 * bar - 1, 1)]
    )
    assert recent.shape == (3, 4 * bar)
    assert recent[0, 0] == recent[1, -1] == 1
    assert recent.sum() == 2
    np.testing.assert_allclose(rotary[1, ::2], np.cos((4 * bar + 1) * OMEGA), atol=1e-6)
    np.testing.assert_allclose(rotary[1, 1::2], np.sin((4 * bar + 1) * OMEGA), atol=1e-6)
    np.testing.assert_equal(count, [1, 2, 0])
    np.testing.assert_equal(gap, [1, 4 * bar, -1])


def test_prefix_forks_and_completed_statement_across_cut():
    grid = np.full((28, 3), STOI["REST"])
    notes = NOTE0 + np.array([40, 42, 45, 44])
    grid[0:4, 0] = notes
    grid[16:20, 1] = notes + 5
    prefix = MotifHistory(3, 16)
    prefix.observe(grid[:18])
    empty = prefix.fork()
    branch = prefix.fork()
    score = branch.score(grid[18:])
    assert score > 0
    assert empty.score(grid[18:], fixed=np.ones_like(grid[18:], dtype=bool)) == 0
    assert branch.events == empty.events
    assert len(prefix.events[event(0).family]) == 1
    whole = MotifHistory(3, 16)
    assert whole.score(grid) * (28 / 16) == pytest.approx(score)
    assert whole.events == branch.events


def test_transposition_augmentation_and_rest_boundaries():
    a = event(0)
    b = figure([(5, 63), (7, 64), (9, 68), (11, 66)], 1, 16)
    assert a.family == b.family and a.gaps != b.gaps
    grid = np.full((12, 1), STOI["REST"])
    grid[[0, 1, 4, 5], 0] = NOTE0 + np.array([40, 42, 45, 44])
    h = MotifHistory(1, 16)
    h.observe(grid)
    assert not h.events


def test_simultaneous_doubling_and_overlapping_duplicate_windows():
    h = MotifHistory(2, 16)
    grid = np.tile(np.arange(8)[:, None], (1, 2)) + NOTE0
    matches = []
    h.observe(grid, lambda history, e: matches.append((e, history.prior(e))))
    assert [(e.onset, e.voice) for e, _ in matches] == [(0, 0), (0, 1), (4, 0), (4, 1)]
    assert matches[0][1] == matches[1][1] == []
    assert h.prior(replace(matches[0][0], onset=1)) == [matches[0][0], matches[1][0]]


def test_handoff_credit_tapers_and_ignores_fixed_completions(monkeypatch):
    from fugue_data.generator import motif_history

    # Isolate the handoff term from the learned timing preference.
    h = MotifHistory(3, 16)
    shape = h.features(event(8), [event(0)]).shape
    monkeypatch.setattr(motif_history, "timing_weights", lambda: (np.zeros(shape), 0.))
    notes = NOTE0 + np.array([40, 42, 45, 44])

    def statement(v):
        grid = np.full((8, 3), STOI["REST"])
        grid[:4, v] = notes
        return grid

    h.observe(statement(0))
    assert h.fork().score(statement(0)) == 0
    assert h.score(statement(1)) == pytest.approx(0.25)
    assert h.score(statement(2)) == pytest.approx(0.125)
    assert h.score(statement(0), np.ones((8, 3), dtype=bool)) == 0
