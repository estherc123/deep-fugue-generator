"""Tests for oracle-path pre-entry silence schedule and shared forced mask."""

from __future__ import annotations

import numpy as np

from fugue_data.generator.compose_hier import oracle_form_for_piece
from fugue_data.generator.encode import NOTE0, STOI
from fugue_data.generator.sample import plan_tokens
from fugue_data.generator.sample_hier import forced_tokens_for_piece
from fugue_data.generator.samples_site import _changed


def _synthetic_wtc_oracle():
    """Minimal 3-voice fugue matching WTC I/2 entry offsets: v1=2, v0=34, v2=98."""
    n, nv = 160, 3
    rest, hold = STOI["REST"], STOI["HOLD"]
    grid = np.full((n, nv), rest, dtype=np.int64)
    pnote = np.zeros((n, nv), dtype=np.int64)
    role = np.ones((n, nv), dtype=np.int64)

    # Opening subject in v1 (steps 2..31)
    for s in range(2, 32, 2):
        grid[s, 1] = NOTE0 + 48
        grid[s + 1, 1] = hold
        pnote[s, 1] = 2 + 48
        pnote[s + 1, 1] = 1
        role[s:s + 2, 1] = 2
    # Answer in v0 (steps 34..63)
    for s in range(34, 64, 2):
        grid[s, 0] = NOTE0 + 55
        grid[s + 1, 0] = hold
        pnote[s, 0] = 2 + 55
        pnote[s + 1, 0] = 1
        role[s:s + 2, 0] = 3
    # Bass subject in v2 (steps 98..127)
    for s in range(98, 128, 2):
        grid[s, 2] = NOTE0 + 36
        grid[s + 1, 2] = hold
        pnote[s, 2] = 2 + 36
        pnote[s + 1, 2] = 1
        role[s:s + 2, 2] = 2

    p = {
        "n_steps": n, "nv": nv, "meter_tok": "METER_4_4",
        "mode": "minor", "tonic": 0, "has_plan": True,
        "grid": grid, "pnote": pnote, "role": role,
    }
    bd = {"beat_steps": 4}
    return p, bd


def test_oracle_form_derives_exposition_entries_and_silence():
    p, bd = _synthetic_wtc_oracle()
    form = oracle_form_for_piece(p, bd)
    p["form"] = form

    by_voice = {e["voice"]: e["start"] for e in form["entries"]}
    assert by_voice == {1: 2, 0: 34, 2: 98}
    assert form["subject_steps"] == 30
    assert form["sections"] == [{"type": "exposition", "start": 0, "end": 128}]

    base_plan = plan_tokens(p)
    forced = forced_tokens_for_piece(p)
    rest = STOI["REST"]

    # Every pre-entry cell is protected as REST
    assert (forced[:2, 1] == rest).all()
    assert (forced[:34, 0] == rest).all()
    assert (forced[:98, 2] == rest).all()

    # Every annotated entry token from plan_tokens is preserved verbatim
    planned_mask = base_plan >= 0
    assert (forced[planned_mask] == base_plan[planned_mask]).all()

    # Free cells after each voice's entry remain -1
    assert (forced[64:160, 0] == -1).all()
    assert (forced[32:160, 1] == -1).all()
    assert (forced[128:160, 2] == -1).all()


def test_oracle_form_never_silences_earlier_grid_notes():
    p, bd = _synthetic_wtc_oracle()
    # Suppose voice 2 has an unannotated note at step 50 before its pnote at 98
    p["grid"][50, 2] = NOTE0 + 36
    form = oracle_form_for_piece(p, bd)
    by_voice = {e["voice"]: e["start"] for e in form["entries"]}
    assert by_voice[2] == 50


def test_changed_flags_ignore_forced_rests():
    p, bd = _synthetic_wtc_oracle()
    p["form"] = oracle_form_for_piece(p, bd)
    forced = forced_tokens_for_piece(p)
    flags = _changed(p["grid"], forced)
    # Only actual note attacks are flagged, and every entry attack in p["grid"] is outlined
    assert len(flags[0]) == 15 and all(x == 1 for x in flags[0])
    assert len(flags[1]) == 15 and all(x == 1 for x in flags[1])
    assert len(flags[2]) == 15 and all(x == 1 for x in flags[2])
