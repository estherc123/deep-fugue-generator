"""Regression checks for the subject fragments heard between full entries."""

from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("torch")

from fugue_data.generator.encode import MIDI_LO, NOTE0, STOI
from fugue_data.generator.motives import extract_subject_elements, plan_varied_episode_motives, vary_motif
from fugue_data.generator.plan import MAJOR, _to_degree
from fugue_data.generator.sample import plan_tokens


def test_episode_lineage_is_written_into_the_score():
    # The first episode has room for two sequential statements before its cadence.
    # The following episodes can develop what the listener heard there.
    subject = [(Fraction(i, 2), Fraction(1, 2), m) for i, m in enumerate([60, 64, 62, 65, 64, 67])]
    n = 208
    sections = [{"type": "episode", "start": start, "end": start + 48,
                 "sequence": "rising56", "locked_sequence": True} for start in (16, 80, 144)]
    form = {"tonic": 0, "mode": "major", "nv": 2, "n_steps": n, "bar": 16,
            "beat": 4, "sections": sections, "entries": []}
    p = {"nv": 2, "n_steps": n, "chord": np.ones(n), "active": np.full((n, 2), 2),
         "pnote": np.zeros((n, 2), dtype=int), "grid": np.full((n, 2), STOI["REST"])}
    p["active"][:64, 1] = 1
    plan_varied_episode_motives(p, form, subject, [(0, False)] * n, [70, 52], np.random.default_rng(4))

    roots = {cell.key: cell for cell in extract_subject_elements(subject, 0, "major", 4)}
    played = plan_tokens(p)
    logs = p["motif_log"]
    assert len(logs) == 3
    previous = None
    for sec, episode in zip(sections, logs):
        placements = episode["placements"]
        key = placements[0]["motif"]
        if previous:
            assert key.rsplit(":", 1)[0] == previous
        previous = placements[-1]["motif"]
        for event in placements:
            root, *changes = event["motif"].split(":")
            cell = roots[root]
            for op in changes:
                cell = vary_motif(cell, op, 4)
            t, v = event["start"], event["voice"]
            line = played[t:t + cell.span, v]
            assert list(np.flatnonzero(line >= NOTE0)) == [o for o, _, _ in cell.notes]
            degrees = [_to_degree(int(line[o]) - NOTE0 + MIDI_LO, 0, MAJOR)[0] for o, _, _ in cell.notes]
            assert [d - degrees[0] for d in degrees] == [d for _, _, d in cell.notes]
            assert t + cell.span <= sec["end"] - form["bar"]
    assert not np.any(p["pnote"][:64, 1])
    first, second = logs[0]["placements"]
    assert second["start"] == first["start"] + form["bar"]
    assert played[second["start"], 0] > played[first["start"], 0]


def test_slow_subject_can_yield_a_short_rhythmic_fragment():
    subject = [(Fraction(2 * i), Fraction(2), m) for i, m in enumerate([60, 62, 65, 64])]
    cells = extract_subject_elements(subject, 0, "major", 4)
    assert cells
    assert all(1 < len(c.notes) < len(subject) and c.span <= 8 for c in cells)
