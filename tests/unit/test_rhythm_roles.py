"""Unit tests for Path 1 per-bar per-voice rhythm_role extraction and planning."""

import numpy as np
import torch

from fugue_data.generator.encode import MIDI_LO, NOTE0, STOI, VOCAB
from fugue_data.generator.model_diminution import (
    DiminutionGenerator,
    NEXT_FEATURES,
    NEXT_FEATURES_RROLE,
)
from fugue_data.generator.rhythm_roles import (
    RROLE_ACTIVE_16THS,
    RROLE_REST,
    RROLE_STEADY_8THS,
    RROLE_SUSTAINED,
    classify_bar_voice_role,
    extract_rhythm_roles,
    plan_complementary_rhythm_roles,
    rrole_adherence_cost,
)


def _bar_with_attacks(n_steps: int, attack_steps: list[int], pitch: int = 60) -> np.ndarray:
    arr = np.full(n_steps, STOI["REST"], dtype=np.int64)
    if not attack_steps:
        return arr
    tok = NOTE0 + pitch - MIDI_LO
    for idx, s in enumerate(attack_steps):
        end = attack_steps[idx + 1] if idx + 1 < len(attack_steps) else n_steps
        arr[s] = tok
        if end > s + 1:
            arr[s + 1:end] = STOI["HOLD"]
    return arr


def test_classify_bar_voice_role():
    assert classify_bar_voice_role(_bar_with_attacks(16, []), 4) == RROLE_REST
    # Tied hold across entire bar (0 fresh attacks, 0 rests) -> SUSTAINED, not REST
    held = np.full(16, STOI["HOLD"], dtype=np.int64)
    assert classify_bar_voice_role(held, 4) == RROLE_SUSTAINED
    # Quarter notes (4 attacks / 4 beats = 1.0) -> SUSTAINED
    assert classify_bar_voice_role(_bar_with_attacks(16, [0, 4, 8, 12]), 4) == RROLE_SUSTAINED
    # Eighth notes (8 attacks / 4 beats = 2.0) -> STEADY_8THS
    assert classify_bar_voice_role(_bar_with_attacks(16, [0, 2, 4, 6, 8, 10, 12, 14]), 4) == RROLE_STEADY_8THS
    # Sixteenth notes (12 attacks / 4 beats = 3.0) -> ACTIVE_16THS
    assert classify_bar_voice_role(_bar_with_attacks(16, list(range(12))), 4) == RROLE_ACTIVE_16THS


def test_extract_rhythm_roles_shapes_and_values():
    grid = np.zeros((32, 3), dtype=np.int64)
    grid[:16, 0] = _bar_with_attacks(16, [])
    grid[:16, 1] = _bar_with_attacks(16, [0, 4, 8, 12])
    grid[:16, 2] = _bar_with_attacks(16, list(range(12)))
    grid[16:, 0] = _bar_with_attacks(16, [0, 2, 4, 6, 8, 10])
    grid[16:, 1] = _bar_with_attacks(16, [0, 8])
    grid[16:, 2] = _bar_with_attacks(16, [])
    bd = {
        "bar_beats": [(0, 4), (4, 8)],
        "starts": np.arange(0, 32, 4, dtype=np.int64),
        "ends": np.arange(4, 36, 4, dtype=np.int64),
    }
    bar_r, step_r = extract_rhythm_roles(grid, bd)
    assert bar_r.shape == (2, 3)
    assert step_r.shape == (32, 3)
    assert list(bar_r[0]) == [RROLE_REST, RROLE_SUSTAINED, RROLE_ACTIVE_16THS]
    assert list(bar_r[1]) == [RROLE_STEADY_8THS, RROLE_SUSTAINED, RROLE_REST]
    assert (step_r[:16, 2] == RROLE_ACTIVE_16THS).all()


def test_plan_complementary_rhythm_roles_prevents_3voice_scramble():
    # 4-bar 3-voice piece:
    # Bar 0: forced steady-8th subject in bass (v2), v0/v1 resting (exposition)
    # Bar 1: forced steady-8th subject in bass (v2), returning CS in alto (v1), free soprano (v0)
    # Bars 2-3: free episode (all 3 voices free)
    n_steps = 64
    bd = {
        "bar_beats": [(0, 4), (4, 8), (8, 12), (12, 16)],
        "starts": np.arange(0, n_steps, 4, dtype=np.int64),
        "ends": np.arange(4, n_steps + 4, 4, dtype=np.int64),
    }
    forced = np.full((n_steps, 3), -1, dtype=np.int64)
    forced[:16, 0] = STOI["REST"]
    forced[:16, 1] = STOI["REST"]
    forced[:16, 2] = _bar_with_attacks(16, [0, 2, 4, 6, 8, 10, 12], pitch=48)
    forced[16:32, 2] = _bar_with_attacks(16, [0, 2, 4, 6, 8, 10, 12], pitch=50)
    p = {
        "n_steps": n_steps,
        "nv": 3,
        "prompt_steps": 16,
        "copies": [{"voice": 1, "start": 16, "length": 16, "src_voice": 2, "src_start": 0, "shift": 12}],
    }
    rrole = plan_complementary_rhythm_roles(p, bd, forced)
    assert rrole.shape == (n_steps, 3)
    # Bar 0: pre-entry silent voices get REST, bass gets STEADY_8THS
    assert int(rrole[0, 0]) == RROLE_REST
    assert int(rrole[0, 1]) == RROLE_REST
    assert int(rrole[0, 2]) == RROLE_STEADY_8THS
    # Bar 1 (like Grieg bar 21): bass is STEADY_8THS; never all 3 voices >= STEADY_8THS!
    bar1_roles = [int(rrole[16, v]) for v in range(3)]
    assert sum(1 for r in bar1_roles if r >= RROLE_STEADY_8THS) <= 2
    # Bars 2-3 (episode): lead carrier rotates across voices and at least 1 voice is SUSTAINED
    bar2_roles = [int(rrole[32, v]) for v in range(3)]
    bar3_roles = [int(rrole[48, v]) for v in range(3)]
    assert RROLE_SUSTAINED in bar2_roles
    assert RROLE_SUSTAINED in bar3_roles
    assert bar2_roles != bar3_roles


def test_diminution_model_rhythm_role_backward_compat():
    m_old = DiminutionGenerator(len(VOCAB), d=32, layers=1, heads=2, ctx=64, next_features=NEXT_FEATURES)
    m_new = DiminutionGenerator(len(VOCAB), d=32, layers=1, heads=2, ctx=64, next_features=NEXT_FEATURES_RROLE)
    assert "rhythm_role" not in m_old.next_feat
    assert "rhythm_role" in m_new.next_feat
    # Warm-start m_new from m_old state_dict + zero-init rhythm_role -> identical logits!
    missing, unexpected = m_new.load_state_dict(m_old.state_dict(), strict=False)
    assert missing == ["next_feat.rhythm_role.weight"]
    assert unexpected == []
    torch.nn.init.zeros_(m_new.next_feat["rhythm_role"].weight)
    m_old.eval()
    m_new.eval()
    x = torch.randint(0, len(VOCAB), (2, 16))
    xa = torch.zeros((2, 16), dtype=torch.long)
    cfx = {k: torch.zeros((2, 16), dtype=torch.long) for k in m_old.cur_feat}
    nfx_old = {k: torch.zeros((2, 16), dtype=torch.long) for k in NEXT_FEATURES}
    nfx_new = {**nfx_old, "rhythm_role": torch.full((2, 16), RROLE_ACTIVE_16THS, dtype=torch.long)}
    with torch.no_grad():
        out_old = m_old(x, xa, cfx, nfx_old)
        out_new = m_new(x, xa, cfx, nfx_new)
    assert torch.allclose(out_old, out_new, atol=1e-6)


def test_rrole_adherence_cost():
    g_sust = np.zeros((16, 3), dtype=np.int64)
    g_fast = np.zeros((16, 3), dtype=np.int64)
    for v in range(3):
        g_sust[:, v] = _bar_with_attacks(16, [0, 8])
        g_fast[:, v] = _bar_with_attacks(16, list(range(12)))
    rrole = np.full((16, 3), RROLE_SUSTAINED, dtype=np.int64)
    assert rrole_adherence_cost(g_sust, 0, 16, 4, rrole) < rrole_adherence_cost(g_fast, 0, 16, 4, rrole) - 5.0
