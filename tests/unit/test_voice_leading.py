import numpy as np
import torch

from fugue_data.generator.encode import NOTE0, STOI
from fugue_data.generator.voice_leading import VoiceLeadingScorer, pair_features


def test_representation_retains_holds_and_register_under_transposition():
    s = np.array([[72, 60], [72, 59], [74, 58], [72, 60]])
    a = np.array([[1, 1], [0, 1], [1, 1], [1, 1]], bool)
    context = (np.arange(4) + 1, np.ones(4), np.ones_like(s), np.zeros(4))
    def encode(grid, attacks):
        return pair_features(grid, attacks, (0, 1), *context)
    base = encode(s, a)
    np.testing.assert_array_equal(base, encode(s + 5, a))
    assert not np.array_equal(base, encode(s + [12, 0], a))
    b = a.copy()
    b[1, 0] = True
    assert not np.array_equal(base, encode(s, b))


def test_completed_windows_credit_only_generated_free_parts():
    g = np.full((36, 3), STOI["HOLD"])
    g[::4] = NOTE0 + np.array([55, 49, 40])
    fixed = np.zeros_like(g, bool)
    fixed[:, 2] = True
    scorer = VoiceLeadingScorer().eval()
    with torch.no_grad():
        scorer.head.bias.fill_(1)
    t = np.arange(36)
    rewards, valid = scorer.local_rewards(g, 16, 4, t % 4 + 1, t // 4 % 4 + 1,
                                          np.ones_like(g), np.zeros_like(t), fixed)
    assert not valid[:16].any() and not valid[:, 2].any()
    assert valid[16:, :2].all() and np.any(rewards[16:, :2])
    np.testing.assert_array_equal(rewards[~valid], 0)
