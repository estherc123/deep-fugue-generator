"""Pairwise phrase ranker for coordinated rhythm, spacing and melodic motion."""
from itertools import combinations

import numpy as np
import torch
from torch import nn

from .bach_rules import sounding

WINDOW = 16  # sixteen sixteenth-note ticks, with metrical position supplied separately


def pair_features(pitches, attacks, voices, sub, beat, roles, cadence):
    """One row per grid tick. MIDI differences retain spacing under transposition."""
    hi, lo = voices
    nvoices = pitches.shape[1]
    sounding_now = pitches >= 0
    features = [
        sub == 1, beat == 1, attacks.mean(axis=1), sounding_now.mean(axis=1),
        (cadence > 0) & (cadence <= 4),
        np.full(len(pitches), hi == 0), np.full(len(pitches), lo == nvoices - 1),
    ]
    for v in voices:
        line = pitches[:, v]
        prev = np.r_[line[0], line[:-1]]
        motion = np.where((prev >= 0) & (line >= 0), line - prev, 0)
        on = attacks[:, v]
        t = np.arange(len(line))
        last = np.maximum.accumulate(np.where(on, t, -16))
        features.extend([line < 0, on, (line >= 0) & ~on, on & (motion == 0),
                         np.clip(motion, -12, 12) / 12, abs(motion) > 2,
                         np.minimum(16, t - last) / 16, np.isin(roles[:, v], [2, 3])])
    active = sounding_now[:, hi] & sounding_now[:, lo]
    gap = pitches[:, hi] - pitches[:, lo]
    features.extend([active, np.where(active, np.clip(gap, -24, 48) / 24, 0)])
    features.extend(active & (gap % 12 == ic) for ic in range(12))
    return np.stack(features, axis=1).astype(np.float32)


class VoiceLeadingScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pattern = nn.Sequential(
            nn.Conv1d(37, 32, 3, padding=1), nn.GELU(),
            nn.Conv1d(32, 32, 3, dilation=2, padding=2), nn.GELU(),
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.pattern(x.transpose(1, 2))
        return self.head(torch.cat((h.mean(-1), h.amax(-1)), dim=1)).squeeze(-1)

    @torch.no_grad()
    def local_rewards(self, grid, start, beat_steps, sub, beat, roles, cadence, forced):
        """Score completed, overlapping phrases. Attribute only to their generated pair."""
        pitches, attacks = sounding(grid)
        windows, destinations = [], []
        n, nv = grid.shape
        ends = list(range(start + beat_steps, n, beat_steps)) + [n]
        for voices in combinations(range(nv), 2):
            feats = pair_features(pitches, attacks, voices, sub, beat, roles, cadence)
            for end in ends:
                begin = end - WINDOW
                if begin < 0:
                    continue
                if np.mean(np.all(pitches[begin:end, voices] >= 0, axis=1)) < 0.5:
                    continue
                windows.append(feats[begin:end])
                destinations.append((max(start, begin), end, voices))
        credit = np.zeros(grid.shape, dtype=np.float32)
        count = np.zeros_like(credit)
        if windows:
            x = torch.from_numpy(np.stack(windows)).to(self.head.weight.device)
            values = torch.tanh(self(x) / 2).cpu().numpy()
            for (begin, end, voices), value in zip(destinations, values):
                credit[begin:end, voices] += value
                count[begin:end, voices] += 1
        valid = count > 0
        if forced is not None:
            valid &= ~forced
        return np.divide(credit, count, out=np.zeros_like(credit), where=valid), valid
