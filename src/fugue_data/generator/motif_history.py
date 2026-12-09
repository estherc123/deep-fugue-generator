"""Causal timing of performed four-attack figures on the Stage 3 sixteenth grid."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np

from .encode import MIDI_HI, MIDI_LO, NOTE0, STOI

PERIODS = np.geomspace(2.0, 1024.0, 32)
OMEGA = 2 * np.pi / PERIODS
WEIGHTS = Path(__file__).with_name("motif_timing.npz")
# 4 bars of the longest named Stage 3 meter (4/2).
MAX_RECENT = 128


@dataclass(frozen=True)
class Statement:
    onset: int
    end: int  # final attack, when the figure can first be identified
    voice: int
    family: tuple
    pitch: int
    gaps: tuple


def figure(attacks, voice, bar_steps):
    """Pool transpositions, diatonic step variants and proportional rhythms."""
    times, pitches = zip(*attacks)
    if len(set(pitches)) < 3 or times[-1] - times[0] > bar_steps:
        return None
    gaps = tuple(b - a for a, b in zip(times, times[1:]))
    unit = gcd(*gaps)
    # Half/whole steps share a class, as do minor/major thirds.
    def interval(n):
        size = abs(n)
        if size in (1, 2):
            size = 1
        elif size in (3, 4):
            size = 3
        return size if n >= 0 else -size
    family = (tuple(interval(b - a) for a, b in zip(pitches, pitches[1:])),
              tuple(g // unit for g in gaps))
    return Statement(times[0], times[-1], voice, family, pitches[0], gaps)


class MotifHistory:
    def __init__(self, voices, bar_steps):
        self.voices = voices
        self.bar_steps = bar_steps
        self.attacks = [[] for _ in range(voices)]
        self.events = defaultdict(tuple)
        self.step = 0

    def fork(self):
        other = MotifHistory(self.voices, self.bar_steps)
        other.events = self.events.copy()  # tuples and statements are immutable
        other.attacks = [a.copy() for a in self.attacks]
        other.step = self.step
        return other

    def observe(self, grid, visit=None):
        """Call visit(history, statement) before committing any matches at this tick."""
        for row in grid:
            pending = []
            for v, tok in enumerate(row):
                attacks = self.attacks[v]
                if tok == STOI["REST"]:
                    attacks.clear()
                if not NOTE0 <= tok <= NOTE0 + MIDI_HI - MIDI_LO:
                    continue
                attacks.append((self.step, int(tok)))
                del attacks[:-4]
                if len(attacks) == 4:
                    event = figure(attacks, v, self.bar_steps)
                    if event is not None:
                        last = next((e for e in reversed(self.events.get(event.family, ()))
                                     if e.voice == v), None)
                        if last is None or last.end < event.onset:
                            pending.append(event)
            for event in pending:
                if visit is not None:
                    visit(self, event)
            for event in pending:
                self.events[event.family] += (event,)
            self.step += 1

    def prior(self, event):
        return [e for e in self.events.get(event.family, ()) if e.onset < event.onset]

    def encoding(self, event, prior):
        """One row per source voice. Recent bin 0 means one sixteenth ago."""
        width = self.bar_steps * 4
        recent = np.zeros((self.voices, width), dtype=np.float32)
        rotary = np.zeros((self.voices, 64), dtype=np.float32)
        counts = np.zeros(self.voices, dtype=np.int32)
        last_gap = np.full(self.voices, -1, dtype=np.int32)
        for e in prior:
            lag = event.onset - e.onset
            v = e.voice
            counts[v] += 1
            if last_gap[v] < 0 or lag < last_gap[v]:
                last_gap[v] = lag
            if lag <= width:
                recent[v, lag - 1] += 1
            else:
                phase = OMEGA * lag
                rotary[v, 0::2] += np.cos(phase)
                rotary[v, 1::2] += np.sin(phase)
        return recent, rotary, counts, last_gap

    def features(self, event, prior):
        recent, rotary, counts, gaps = self.encoding(event, prior)
        # Shared scorer across ensemble sizes. Keep the played voice separate
        # from higher and lower source voices. The raw encoding retains each voice.
        rows = np.zeros((3, MAX_RECENT + 64 + 4), dtype=np.float32)
        for v in np.flatnonzero(counts):
            r = rows[0 if v == event.voice else 1 if v < event.voice else 2]
            width = min(MAX_RECENT, recent.shape[1])
            r[:width] += recent[v, :width]
            r[MAX_RECENT:-4] += rotary[v]
            r[-4] += counts[v]
            r[-3] = max(r[-3], 1 / (1 + gaps[v] / self.bar_steps))
            latest = max((e for e in prior if e.voice == v), key=lambda e: e.onset)
            r[-2] += latest.pitch == event.pitch
            r[-1] += latest.gaps == event.gaps
        rows[:, -4] = np.log1p(rows[:, -4])
        return rows.ravel()

    def score(self, grid, fixed=None):
        """Advance over a candidate. Only its freely completed returns earn credit."""
        start = self.step
        weights, bias = timing_weights()
        values = []

        def rate(history, event):
            if fixed is not None and fixed[event.end - start, event.voice]:
                return
            prior = history.prior(event)
            if prior:
                logit = history.features(event, prior) @ weights + bias
                # Credit a short exchange, with diminishing returns as the
                # same idea fills the surrounding four bars. Simultaneous
                # doubling does not qualify as a handoff.
                last = max(prior, key=lambda e: e.onset)
                recent = sum(event.onset - e.onset <= 4 * self.bar_steps for e in prior)
                answer = (last.voice != event.voice and last.end <= event.onset
                          and event.onset - last.end <= self.bar_steps)
                values.append(np.tanh(0.5 * logit) + (0.25 / max(1, recent) if answer else 0.0))

        self.observe(grid, rate)
        # Bound the incentive for packing many overlapping figures into one bar.
        return float(np.clip(sum(values) / max(1, len(grid) / self.bar_steps), -1, 1))


@lru_cache(maxsize=1)
def timing_weights():
    with np.load(WEIGHTS, allow_pickle=False) as model:
        return model["weights"], model["bias"].item()
