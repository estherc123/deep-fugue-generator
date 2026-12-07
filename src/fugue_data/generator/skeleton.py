"""Beat-level contrapuntal skeleton extraction and token representation.

Shared by Stage 2 (Beat-Level Skeleton Transformer) and Stage 3 (Anticipatory-
Interleaved 16th-Note Diminution Transformer).

For every beat [s0, s1) and voice v, a piece's 16th-note grid is reduced to:
  - pitch:  STOI["REST"] or NOTE0 + (midi - MIDI_LO)  (reuses encode.VOCAB)
  - mode:   0 = ON_BEAT (struck at s0), 1 = HELD (tied/suspended across s0),
            2 = OFF_BEAT (rests at s0, enters mid-beat inside (s0, s1))
  - act:    0 = sustain (0-1 attacks in beat, or held with no resolution move),
            1 = active  (moves inside the beat: >=2 attacks, or held + move)

Jointly, when sounding, `attr = 1 + 2 * mode + act` (values 1..6; 0 = REST/n/a).
This single compact attribute captures prepared suspensions (HELD + active),
sustained ties (HELD + sustain), after-rest subject heads (OFF_BEAT), and
complementary active/sustain texture natively from Bach's canonical scores.
"""

from __future__ import annotations

import numpy as np

from .encode import (FEATURES, MIDI_HI, MIDI_LO, NOTE0, SEG, STOI, VOCAB,
                     prefix_tokens)

N_NOTES = MIDI_HI - MIDI_LO + 1

# Sounding attribute codes (0 = n/a or REST, 1..6 = 2*mode + act + 1)
ATTR_NAMES = (
    "none",
    "on_sust",    # 1: struck on beat, sustains (1 attack in beat)
    "on_act",     # 2: struck on beat, active (>=2 attacks in beat)
    "held_sust",  # 3: held across beat boundary, keeps holding
    "held_act",   # 4: held across beat boundary, then moves (e.g. suspension!)
    "off_sust",   # 5: rests on beat, enters mid-beat (1 attack)
    "off_act",    # 6: rests on beat, enters mid-beat and moves (>=2 attacks)
)
N_ATTRS = len(ATTR_NAMES)  # 7 (0..6)

# Stage 2 features: macro plan + time/voice coordinates + Stage 1.5 chord/bass
SKEL_FEATURES = {
    "voice": FEATURES["voice"],
    "beat": FEATURES["beat"],
    "bar": FEATURES["bar"],
    "prog": FEATURES["prog"],
    "role": FEATURES["role"],
    "to_entry": FEATURES["to_entry"],
    "to_cad": FEATURES["to_cad"],
    "cad_key": FEATURES["cad_key"],
    "pedal": FEATURES["pedal"],
    "seg": FEATURES["seg"],
    "pnote": FEATURES["pnote"],
    "pattr": N_ATTRS,           # planned attr for pinned entries/pedals (0 = free)
    "epc": FEATURES["epc"],
    "key": FEATURES["key"],
    "next_key": FEATURES["next_key"],
    "to_key": FEATURES["to_key"],
    "area": FEATURES["area"],
    "next_area": FEATURES["next_area"],
    "to_area": FEATURES["to_area"],
    "seq": FEATURES["seq"],
    "active": FEATURES["active"],
    "chord": FEATURES["chord"],
    "next_chord": FEATURES["next_chord"],
    "bass": FEATURES["bass"],
}


def bass_first_order(nv: int) -> list[int]:
    """Voice generation order within each beat: Bass, Soprano, then inner voices.

    encode.py orders voices 0 (highest) .. nv-1 (lowest). Placing bass first
    lets it set the harmonic root/inversion and trigger suspensions against
    held upper voices; soprano next forms the 2-voice outer frame.
    """
    if nv <= 1:
        return [0]
    return [nv - 1] + list(range(nv - 1))


def diminution_order(nv: int, voice_order: str) -> list[int]:
    if voice_order == "bass_first":
        return bass_first_order(nv)
    if voice_order == "top_down":
        return list(range(nv))
    raise ValueError(f"Unknown diminution voice order {voice_order!r}")


def beat_spans(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) step indices for each beat covering [0, n_steps)."""
    n = int(p["n_steps"])
    sub = p["feats"]["sub"][:n]
    starts = np.flatnonzero(sub == 1)
    if len(starts) == 0 or starts[0] != 0:
        starts = np.concatenate(([0], starts))
    ends = np.append(starts[1:], n)
    return starts.astype(np.int64), ends.astype(np.int64)


def bar_beat_spans(p: dict, starts: np.ndarray) -> list[tuple[int, int]]:
    """List of (beat_start_idx, beat_end_idx) for each bar in beat coordinates."""
    beat = p["feats"]["beat"]
    b_idx = [0]
    for bi in range(1, len(starts)):
        s = int(starts[bi])
        if beat[s] == 1 and p["feats"]["sub"][s] == 1:
            b_idx.append(bi)
    b_idx.append(len(starts))
    return [(b_idx[i], b_idx[i + 1]) for i in range(len(b_idx) - 1)]


def sounding_grid(grid: np.ndarray) -> np.ndarray:
    """(n_steps, nv) MIDI pitch sounding at each step, or -1 if resting."""
    n, nv = grid.shape
    snd = np.full((n, nv), -1, dtype=np.int16)
    hold = STOI["HOLD"]
    for v in range(nv):
        cur = -1
        for s in range(n):
            t = int(grid[s, v])
            if NOTE0 <= t < NOTE0 + N_NOTES:
                cur = MIDI_LO + t - NOTE0
            elif t != hold:
                cur = -1
            snd[s, v] = cur
    return snd


def extract_skeleton(grid: np.ndarray, starts: np.ndarray,
                     ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a (n_steps, nv) 16th-note token grid to beat-level (pitch, attr).

    Returns:
      skel_tok:  (n_beats, nv) int64 — STOI["REST"] or NOTE0 + (midi - MIDI_LO)
      skel_attr: (n_beats, nv) int64 — 0 if REST, else 1..6 (see ATTR_NAMES)
    """
    n_beats = len(starts)
    nv = grid.shape[1]
    rest = STOI["REST"]
    hold = STOI["HOLD"]
    snd = sounding_grid(grid)

    skel_tok = np.full((n_beats, nv), rest, dtype=np.int64)
    skel_attr = np.zeros((n_beats, nv), dtype=np.int64)

    for b in range(n_beats):
        s0, s1 = int(starts[b]), int(ends[b])
        for v in range(nv):
            seg = grid[s0:s1, v]
            t0 = int(seg[0])
            atts = np.flatnonzero((seg >= NOTE0) & (seg < NOTE0 + N_NOTES))
            n_att = len(atts)
            if t0 == hold and snd[s0, v] >= 0:
                m = int(snd[s0, v])
                mode = 1  # HELD across beat boundary
                act = 1 if n_att >= 1 else 0
                skel_tok[b, v] = NOTE0 + (m - MIDI_LO)
                skel_attr[b, v] = 1 + 2 * mode + act
            elif NOTE0 <= t0 < NOTE0 + N_NOTES:
                mode = 0  # ON_BEAT
                act = 1 if n_att >= 2 else 0
                skel_tok[b, v] = t0
                skel_attr[b, v] = 1 + 2 * mode + act
            else:
                # REST on beat: check if voice enters mid-beat
                if n_att > 0:
                    first_t = int(seg[atts[0]])
                    mode = 2  # OFF_BEAT entry
                    act = 1 if n_att >= 2 else 0
                    skel_tok[b, v] = first_t
                    skel_attr[b, v] = 1 + 2 * mode + act
                else:
                    skel_tok[b, v] = rest
                    skel_attr[b, v] = 0
    return skel_tok, skel_attr


def reduce_subject(subj: np.ndarray | None, beat_steps: int = 4) -> np.ndarray | None:
    """Beat-reduce a 1D subject token array for Stage 2's prefix."""
    if subj is None or len(subj) == 0:
        return None
    beat_steps = max(1, int(beat_steps))
    n = len(subj)
    starts = np.arange(0, n, beat_steps, dtype=np.int64)
    ends = np.append(starts[1:], n)
    tok, _ = extract_skeleton(subj.reshape(-1, 1), starts, ends)
    return tok[:, 0]


def piece_beat_data(p: dict) -> dict:
    """Compute and attach all beat-level skeleton + macro arrays for piece `p`.

    Returns a dict with:
      starts, ends, n_beats, beat_steps, bar_beats,
      skel_tok (B, nv), skel_attr (B, nv),
      pnote_b (B, nv), pattr_b (B, nv), epc_b (B, nv),
      role_b (B, nv), seq_b (B, nv), active_b (B, nv),
      feats_b (dict of 1D length-B arrays), subject_b (1D or None)
    """
    starts, ends = beat_spans(p)
    n_beats = len(starts)
    nv = int(p["nv"])
    skel_tok, skel_attr = extract_skeleton(p["grid"], starts, ends)

    # Planned (pinned) beat-level entries/pedals from p["pnote"] + p["grid"]
    pnote = p["pnote"]
    pnote_b = np.zeros((n_beats, nv), dtype=np.int64)
    pattr_b = np.zeros((n_beats, nv), dtype=np.int64)
    if p.get("has_plan") or (pnote > 0).any():
        # Build a masked grid containing ONLY pinned tokens so free notes never leak
        masked = np.full(p["grid"].shape, STOI["REST"], dtype=np.int16)
        pin_on = pnote >= 2
        pin_hold = pnote == 1
        masked[pin_on] = NOTE0 + (pnote[pin_on] - 2)
        masked[pin_hold] = STOI["HOLD"]
        # When a pinned HOLD starts on a beat without an earlier pinned NOTE_ON,
        # fall back to the actual planned pitch from p["grid"] if pinned there.
        ptok, pattr = extract_skeleton(masked, starts, ends)
        for b in range(n_beats):
            s0, s1 = int(starts[b]), int(ends[b])
            for v in range(nv):
                if (pnote[s0:s1, v] > 0).any():
                    if NOTE0 <= ptok[b, v] < NOTE0 + N_NOTES:
                        pnote_b[b, v] = 2 + (int(ptok[b, v]) - NOTE0)
                        pattr_b[b, v] = int(pattr[b, v])
                    elif NOTE0 <= skel_tok[b, v] < NOTE0 + N_NOTES:
                        # Pinned HOLD spanning beat without earlier pinned attack
                        pnote_b[b, v] = 2 + (int(skel_tok[b, v]) - NOTE0)
                        pattr_b[b, v] = int(skel_attr[b, v])

    # Per-beat 2D features (B, nv)
    role_b = np.zeros((n_beats, nv), dtype=np.int64)
    epc_b = np.zeros((n_beats, nv), dtype=np.int64)
    seq_b = np.zeros((n_beats, nv), dtype=np.int64)
    active_b = np.zeros((n_beats, nv), dtype=np.int64)
    for b in range(n_beats):
        s0, s1 = int(starts[b]), int(ends[b])
        role_b[b] = p["role"][s0:s1].max(axis=0)
        # First non-zero epc in beat per voice
        ep_slice = p["epc"][s0:s1]
        for v in range(nv):
            nz = ep_slice[:, v][ep_slice[:, v] > 0]
            if len(nz):
                epc_b[b, v] = int(nz[0])
        seq_b[b] = p["seq"][s0:s1].max(axis=0)
        active_b[b] = p["active"][s0]

    # Per-beat 1D features
    feats_b = {
        "beat": p["feats"]["beat"][starts].astype(np.int64),
        "bar": p["feats"]["bar"][starts].astype(np.int64),
        "prog": p["feats"]["prog"][starts].astype(np.int64),
        "to_entry": p["to_entry"][starts].astype(np.int64),
        "to_cad": p["to_cad"][starts].astype(np.int64),
        "cad_key": p["cad_key"][starts].astype(np.int64),
        "pedal": p["pedal"][starts].astype(np.int64),
        "key": p["key"][starts].astype(np.int64),
        "next_key": p["next_key"][starts].astype(np.int64),
        "to_key": p["to_key"][starts].astype(np.int64),
        "area": p["area"][starts].astype(np.int64) if "area" in p else np.zeros(n_beats, dtype=np.int64),
        "next_area": p["next_area"][starts].astype(np.int64) if "next_area" in p else np.zeros(n_beats, dtype=np.int64),
        "to_area": p["to_area"][starts].astype(np.int64) if "to_area" in p else np.zeros(n_beats, dtype=np.int64),
        "chord": p["chord"][starts].astype(np.int64) if "chord" in p else np.zeros(n_beats, dtype=np.int64),
        "next_chord": p["next_chord"][starts].astype(np.int64) if "next_chord" in p else np.zeros(n_beats, dtype=np.int64),
        "bass": p["bass"][starts].astype(np.int64) if "bass" in p else np.zeros(n_beats, dtype=np.int64),
    }

    beat_steps = int(np.median(ends - starts)) if n_beats else 4
    subj_b = reduce_subject(p.get("subject"), beat_steps)
    bar_beats = bar_beat_spans(p, starts)

    return {
        "starts": starts,
        "ends": ends,
        "n_beats": n_beats,
        "beat_steps": beat_steps,
        "bar_beats": bar_beats,
        "skel_tok": skel_tok,
        "skel_attr": skel_attr,
        "pnote_b": pnote_b,
        "pattr_b": pattr_b,
        "role_b": role_b,
        "epc_b": epc_b,
        "seq_b": seq_b,
        "active_b": active_b,
        "feats_b": feats_b,
        "subject_b": subj_b,
    }


def skeleton_to_grid(skel_tok: np.ndarray, skel_attr: np.ndarray,
                     starts: np.ndarray, ends: np.ndarray,
                     n_steps: int) -> np.ndarray:
    """Expand a beat-level skeleton to a playable (n_steps, nv) 16th grid
    (for auditing, listening, or diagnosing Stage 2 by ear!)."""
    nv = skel_tok.shape[1]
    rest, hold = STOI["REST"], STOI["HOLD"]
    g = np.full((n_steps, nv), rest, dtype=np.int16)
    for b in range(len(starts)):
        s0, s1 = int(starts[b]), int(ends[b])
        for v in range(nv):
            t = int(skel_tok[b, v])
            a = int(skel_attr[b, v])
            if not (NOTE0 <= t < NOTE0 + N_NOTES):
                continue
            mode = (a - 1) // 2 if a >= 1 else 0
            if mode == 1 and s0 > 0 and g[s0 - 1, v] != rest:
                # HELD across beat: tie if pitch matches, else attack cleanly
                # Find currently sounding pitch
                prev = g[:s0, v]
                hits = np.flatnonzero((prev >= NOTE0) & (prev < NOTE0 + N_NOTES))
                if len(hits) and int(prev[hits[-1]]) == t:
                    g[s0:s1, v] = hold
                else:
                    g[s0, v] = t
                    g[s0 + 1:s1, v] = hold
            elif mode == 2 and s1 - s0 >= 2:
                # OFF_BEAT: brief rest then enter
                g[s0, v] = rest
                g[s0 + 1, v] = t
                g[s0 + 2:s1, v] = hold
            else:
                g[s0, v] = t
                g[s0 + 1:s1, v] = hold
    return g
