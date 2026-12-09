"""Develop short subject fragments across the episodes of a planned fugue."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import numpy as np

from .encode import MIDI_LO, NOTE0, STEPS_PER_Q, STOI
from .labels import QUALS, QUAL_NAMES
from .plan import MAJOR, MINOR, _from_degree, _to_degree


@dataclass(frozen=True)
class Motif:
    """A diatonic melodic/rhythmic cell: notes are (onset_steps, dur_steps, rel_deg)."""
    key: str
    family: str
    label: str
    notes: tuple[tuple[int, int, int], ...]
    gen: int = 0

    @property
    def span(self) -> int:
        if not self.notes:
            return 0
        return self.notes[-1][0] + self.notes[-1][1]


def _scale(minor: bool):
    return MINOR if minor else MAJOR


def _character(motif: Motif) -> tuple:
    """Prefer a singable cell with an identifying turn, leap, or rhythmic accent."""
    intervals = [b[2] - a[2] for a, b in zip(motif.notes, motif.notes[1:])]
    turns = any(a * b < 0 for a, b in zip(intervals, intervals[1:]))
    leap = any(abs(i) > 1 for i in intervals)
    rhythm = len({d for _, d, _ in motif.notes}) > 1
    return (len(motif.notes) >= 3, int(turns) + leap + rhythm, len(motif.notes))


def extract_subject_elements(subject, tonic: int, mode: str, beat_steps: int) -> list[Motif]:
    """Extract core subject elements (head, tail, and optional inner cell) in diatonic degrees."""
    sc = _scale(mode == "minor")
    q = lambda x: max(1, int(Fraction(x) * STEPS_PER_Q))
    if len(subject) < 2:
        return []
    o0 = subject[0][0]
    raw = [(int(Fraction(o - o0) * STEPS_PER_Q), q(d), _to_degree(m, tonic, sc)[0])
           for o, d, m in subject]
    # Use a proper fragment wherever possible. In a long subject the most
    # recognizable interior figure need not start at the literal midpoint.
    limit = min(4, max(2, len(raw) - 1))
    best = {}
    fallback = {}
    for i in range(len(raw) - 1):
        for length in range(2, min(limit, len(raw) - i) + 1):
            seg = raw[i:i + length]
            first, _, degree = seg[0]
            notes = tuple((t - first, d, pitch - degree) for t, d, pitch in seg)
            span = notes[-1][0] + notes[-1][1]
            family = "head" if i == 0 else "tail" if i + length == len(raw) else "mid"
            label = {"head": "subject head", "tail": "subject tail", "mid": "subject inner figure"}[family]
            cell = Motif(family, family, label, notes)
            pool = best
            if span > 2 * beat_steps:
                # For broad subjects, introduce the cell in proportional diminution.
                divisor = 2
                while (span + divisor - 1) // divisor > 2 * beat_steps:
                    divisor *= 2
                notes = tuple((o // divisor, max(1, (o + d) // divisor - o // divisor), pitch)
                              for o, d, pitch in notes)
                if any(o + d > nxt[0] for (o, d, _), nxt in zip(notes, notes[1:])):
                    continue
                cell = Motif(family, family, f"{label} in diminution", notes)
                pool = fallback
            elif len({pitch for _, _, pitch in notes}) == 1:
                pool = fallback
            score = _character(cell)
            if family not in pool or score > _character(pool[family]):
                pool[family] = cell
    best = best or fallback
    motifs = []
    for cell in sorted(best.values(), key=_character, reverse=True):
        if all(other.notes != cell.notes for other in motifs):
            motifs.append(cell)
    return motifs


def vary_motif(m: Motif, op: str, beat_steps: int) -> Motif | None:
    """Derive a musical variation of a motif (supports variation-of-a-variation!)."""
    notes = m.notes
    if len(notes) < 2:
        return None
    # Never apply the same operator twice (e.g. invert+invert cancels out; expand+expand over-stretches)
    if f":{op}" in m.key:
        return None

    if op == "invert":
        new_n = tuple((o, d, -deg) for o, d, deg in notes)
        lbl = f"{m.label} inverted"
    elif op == "truncate":
        if len(notes) <= 2:
            return None
        cut = max(2, (len(notes) * 2) // 3)
        new_n = notes[:cut]
        if len({x[2] for x in new_n}) < 2:
            return None
        lbl = f"{m.label} fragmented"
    elif op == "diminish":
        # Tighten durations by half (down to 16th) for brisk sequential drive
        if m.span < beat_steps or all(d <= 1 for _, d, _ in notes):
            return None
        new_n = tuple((o // 2, max(1, (o + d) // 2 - o // 2), deg) for o, d, deg in notes)
        if any(o + d > nxt[0] for (o, d, _), nxt in zip(new_n, new_n[1:])):
            return None
        lbl = f"{m.label} diminished"
    elif op == "augment":
        # Stretch short 16ths slightly if result still fits inside 2 beats
        if m.span > beat_steps:
            return None
        new_n = tuple((2 * o, 2 * d, deg) for o, d, deg in notes)
        lbl = f"{m.label} broadened"
    elif op == "expand":
        # Widen the peak/trough excursion by 1 diatonic step for expressive lift
        max_abs = max(abs(deg) for _, _, deg in notes)
        if max_abs < 1 or max_abs >= 6:
            return None
        out = []
        changed = False
        for o, d, deg in notes:
            if abs(deg) == max_abs:
                out.append((o, d, deg + (1 if deg > 0 else -1)))
                changed = True
            else:
                out.append((o, d, deg))
        if not changed:
            return None
        new_n = tuple(out)
        lbl = f"{m.label} expanded"
    elif op == "tail_step":
        # Append a brief closing step moving in the motif's closing direction
        if m.span + 2 > 2 * beat_steps:
            return None
        last_o, last_d, last_deg = notes[-1]
        prev_deg = notes[-2][2]
        step_dir = 1 if last_deg >= prev_deg else -1
        add_d = max(1, min(2, last_d))
        new_n = notes + ((last_o + last_d, add_d, last_deg + step_dir),)
        lbl = f"{m.label} extended"
    else:
        return None

    if new_n == notes:
        return None
    return Motif(
        key=f"{m.key}:{op}",
        family=m.family,
        label=lbl,
        notes=new_n,
        gen=m.gen + 1,
    )


def build_initial_pool(subject, tonic: int, mode: str, beat_steps: int) -> list[Motif]:
    """Build base elements plus first-generation variations."""
    bases = extract_subject_elements(subject, tonic, mode, beat_steps)
    pool = list(bases)
    seen = {m.notes for m in pool}
    for b in bases:
        for op in ("invert", "truncate", "diminish", "expand", "tail_step"):
            v = vary_motif(b, op, beat_steps)
            if v is not None and v.notes not in seen:
                pool.append(v)
                seen.add(v.notes)
    return pool


def _variations(parent, beat, rng):
    for op in rng.permutation(["invert", "truncate", "diminish", "augment", "expand", "tail_step"]):
        child = vary_motif(parent, op, beat)
        if child is not None:
            yield child


def _chord_pcs_at(chord_arr: np.ndarray, t: int, tonic: int) -> set[int] | None:
    if t < 0 or t >= len(chord_arr):
        return None
    code = int(chord_arr[t])
    if code < 2:
        return None
    qi, rr = divmod(code - 2, 12)
    if qi >= len(QUAL_NAMES):
        return None
    return {(tonic + rr + iv) % 12 for iv in QUALS[QUAL_NAMES[qi]]}


def _realise_motif_pitches(motif: Motif, anchor_deg: int, kpc: int, kmin: bool) -> list[int]:
    sc = _scale(kmin)
    return [_from_degree(anchor_deg + deg, 0, kpc, sc) for _, _, deg in motif.notes]


def _fit_anchor_degree(motif: Motif, start_t: int, voice: int, centre: int,
                       p: dict, key_rel: list, tonic: int, beat_steps: int,
                       n: int, nv: int, *, pin: bool = False,
                       first_pitch: int | None = None) -> tuple[int, list[int], float] | None:
    """Find the diatonic anchor degree in voice's register that best fits Stage 1.5 chords
    and avoids crossings & harsh beat clashes against already-pinned notes."""
    kd, kmin = key_rel[min(n - 1, start_t)]
    kpc = (tonic + kd) % 12
    sc = _scale(kmin)
    # Candidate anchor degrees within +/- 10 semitones of voice's register centre
    centre_deg, _ = _to_degree(centre, kpc, sc)
    best = None
    chord_arr = p["chord"]
    pnote = p["pnote"]

    for d_off in range(-6, 7):
        anc = centre_deg + d_off
        pitches = _realise_motif_pitches(motif, anc, kpc, kmin)
        if first_pitch is not None and pitches[0] != first_pitch:
            continue
        if min(pitches) < 38 or max(pitches) > 84:
            continue
        # Register comfort penalty (prefer staying close to voice's natural centre)
        reg_pen = 0.08 * abs(float(np.mean(pitches)) - centre)
        score = -reg_pen
        beat_total = 0
        beat_hits = 0
        conflict = False
        for (o, dur, _), m in zip(motif.notes, pitches):
            s0 = start_t + o
            if s0 >= n:
                conflict = True
                break
            cpcs = _chord_pcs_at(chord_arr, s0, tonic)
            is_strong = (s0 % beat_steps == 0) or (dur >= max(2, beat_steps // 2))
            if cpcs is not None:
                in_c = (m % 12) in cpcs
                if pin and voice == nv - 1 and s0 % beat_steps == 0 and not in_c:
                    conflict = True
                    break
                if is_strong:
                    beat_total += 1
                    if in_c:
                        beat_hits += 1
                        score += 2.2
                    else:
                        score -= 2.0
                else:
                    score += 0.5 if in_c else -0.3
            # Check crossing and harsh clashes against already-pinned notes in other voices
            for ss in range(s0, min(n, s0 + dur)):
                for w in range(nv):
                    if w == voice:
                        continue
                    pn = int(pnote[ss, w])
                    if pn <= 0:
                        continue
                    # Resolve sounding pitch of pinned voice w
                    if pn >= 2:
                        wm = MIDI_LO + pn - 2
                    else:
                        # HOLD: look back to onset
                        prev_p = pnote[:ss, w]
                        hits = np.flatnonzero(prev_p >= 2)
                        wm = MIDI_LO + int(prev_p[hits[-1]]) - 2 if len(hits) else -1
                    if wm < 0:
                        continue
                    if (w < voice and m > wm) or (w > voice and m < wm) or m == wm:
                        conflict = True
                        break
                    ic = abs(m - wm) % 12
                    if ss == s0 and ic in (1, 11):
                        conflict = True
                        break
                    if ss % beat_steps == 0 and ic in (1, 2, 6, 10, 11):
                        score -= 2.5
                    # Reject parallel 5ths/8ves against already-pinned voice w
                    if ss == s0 and o > 0:
                        prev_m_self = None
                        for (oo, dd, _), pp_ in zip(motif.notes, pitches):
                            if start_t + oo <= ss - 1 < start_t + oo + dd:
                                prev_m_self = pp_
                                break
                        pn_prev = int(pnote[ss - 1, w])
                        if pn_prev >= 2:
                            wm_prev = MIDI_LO + pn_prev - 2
                        elif pn_prev == 1:
                            ppw = pnote[:ss - 1, w]
                            hw = np.flatnonzero(ppw >= 2)
                            wm_prev = MIDI_LO + int(ppw[hw[-1]]) - 2 if len(hw) else -1
                        else:
                            wm_prev = -1
                        if prev_m_self is not None and wm_prev >= 0 and (m != prev_m_self) and (wm != wm_prev):
                            ic0 = abs(prev_m_self - wm_prev) % 12
                            if ic in (0, 7) and ic0 == ic:
                                conflict = True
                                break
                if conflict:
                    break
            if conflict:
                break
        if conflict:
            continue
        # Require strong harmonic alignment (>= 65% of strong/long motif notes in planned chord)
        if beat_total > 0 and (beat_hits / beat_total) < 0.65:
            continue
        if best is None or score > best[2]:
            best = (anc, pitches, score)
    return best


def _write_pinned_motif(p: dict, voice: int, start_t: int, motif: Motif, pitches: list[int], n: int):
    for (o, dur, _), m in zip(motif.notes, pitches):
        s0 = start_t + o
        if s0 >= n:
            break
        s1 = min(n, s0 + dur)
        p["pnote"][s0, voice] = 2 + m - MIDI_LO
        if s1 > s0 + 1:
            p["pnote"][s0 + 1:s1, voice] = 1
        p["grid"][s0, voice] = NOTE0 + m - MIDI_LO
        if s1 > s0 + 1:
            p["grid"][s0 + 1:s1, voice] = STOI["HOLD"]


def _add_soft_hints(hints: list[dict], voice: int, start_t: int, motif: Motif,
                    pitches: list[int], n: int, weight: float = 2.6):
    for (o, dur, _), m in zip(motif.notes, pitches):
        s0 = start_t + o
        if s0 < n:
            hints.append({
                "step": int(s0), "dur": int(dur), "voice": int(voice),
                "midi": int(m), "weight": float(weight),
            })


def plan_varied_episode_motives(p: dict, form: dict, subject, key_rel: list,
                                centres: list[int], rng: np.random.Generator) -> list[dict]:
    """Carry the last stated figure into the next episode, one change at a time."""
    tonic, nv, n = form["tonic"], form["nv"], form["n_steps"]
    bar, beat = form["bar"], form["beat"]
    pool = build_initial_pool(subject, tonic, form["mode"], beat)
    roots = [cell for cell in pool if cell.gen == 0]
    hints, log, sequences = [], [], []
    p.update(motif_hints=hints, motif_log=log, poly_sequences=sequences)
    if not roots or nv < 2:
        return hints

    last = None
    last_voice = None
    family_uses = dict.fromkeys((m.family for m in roots), 0)
    heard = set()

    def fit(cell, start, voice, first_pitch=None):
        end = start + cell.span
        if p.get("silent") is not None and p["silent"][start:end, voice].any():
            return None
        if (p["pnote"][start:end, voice] != 0).any() or (p["active"][start:end, voice] != 2).any():
            return None
        return _fit_anchor_degree(cell, start, voice, centres[voice], p, key_rel,
                                  tonic, beat, n, nv, pin=True, first_pitch=first_pitch)

    def locate(candidates, start, stop, voices):
        # Try another register or beat against the local chord before abandoning a figure.
        for cell in candidates:
            for t in range(start, stop - cell.span + 1, beat):
                for voice in voices:
                    fitted = fit(cell, t, voice)
                    if fitted is not None:
                        return cell, t, voice, fitted[1]
        return None

    def state(placement, statements):
        cell, start, voice, pitches = placement
        _write_pinned_motif(p, voice, start, cell, pitches, n)
        for (o, d, _), (next_o, _, _) in zip(cell.notes, cell.notes[1:]):
            if next_o > o + d:
                if p.get("silent") is None:
                    p["silent"] = np.zeros((n, nv), dtype=bool)
                p["silent"][start + o + d:start + next_o, voice] = True
        statements.append({"motif": cell.key, "start": int(start), "voice": int(voice)})
        heard.add(cell.notes)

    def children(parent):
        options = list(_variations(parent, beat, rng))
        return sorted(options, key=lambda c: (c.notes in heard, len(c.notes) < 3))

    episodes = sorted((s for s in form["sections"] if s["type"] == "episode"), key=lambda s: s["start"])
    for sec in episodes:
        a, b = sec["start"], sec["end"]
        # Leave the approach to the next entry free for the cadence.
        end = b - (bar if b - a >= 3 * bar else bar // 2)
        if end <= a:
            continue
        voices = [int(v) for v in rng.permutation(nv) if np.any(p["active"][a:end, v] == 2)]
        voices.sort(key=lambda v: v == last_voice)
        # Follow an introduced cell through two generations, then introduce
        # another part of the subject. Usage breaks ties between source families.
        candidates = sorted(roots, key=lambda c: family_uses[c.family])
        if last is not None and last.gen < 2:
            candidates = children(last) + candidates
        kind = sec.get("sequence")
        unit = bar if kind in ("fifths", "rising56") or not kind else 2 * beat
        first = locate(candidates, a, min(a + unit, end), voices)
        if first is None:
            alternatives = [cell for cell in pool if cell.gen and cell not in candidates]
            first = locate(alternatives, a, end, voices)
        if first is None:
            continue

        cell, start, lead, pitches = first
        placements = []
        state(first, placements)
        family_uses[cell.family] += 1
        last, last_voice = cell, lead
        seq_count = 1
        deg_step = {"fifths": -1, "rising56": 1, "falling63": -2, "rising_steps": 2}.get(kind)
        if deg_step is not None:
            # Place the figure at successive pitch levels only as long as the
            # transposition fits the new harmony. Other voices can move freely.
            kd, minor = key_rel[start]
            kpc = (tonic + kd) % 12
            scale = _scale(minor)
            degree, _ = _to_degree(pitches[0], kpc, scale)
            for j in (1, 2):
                t = start + j * unit
                if t + cell.span > end:
                    break
                target = _from_degree(degree + j * deg_step, 0, kpc, scale)
                fitted = fit(cell, t, lead, first_pitch=target)
                if fitted is None:
                    break
                state((cell, t, lead, fitted[1]), placements)
                seq_count += 1

        if seq_count >= 2 and sec.get("locked_sequence") and start + cell.span <= a + unit:
            # The harmony planner locks its first three bars in this section.
            # Transpose accompanying voices only inside the confirmed sequence.
            seq_voices = [v for v in voices if (p["active"][a:a + seq_count * unit, v] == 2).all()]
            if seq_voices:
                sequences.append({"start": int(a), "unit": int(unit), "statements": seq_count,
                                  "deg_step": deg_step, "voices": seq_voices, "kind": kind,
                                  "liquidate_last": False})

        other_voices = [v for v in voices if v != lead]
        # A partner can answer the first statement while the leader takes a breath.
        echo_t = start + max(cell.span, unit // 2)
        if echo_t + cell.span <= min(start + unit, end):
            echo = locate([cell], echo_t, echo_t + cell.span, other_voices)
            if echo:
                _add_soft_hints(hints, echo[2], echo[1], cell, echo[3], n)

        # Break off the sequence with a changed ending, or let a partner
        # develop an isolated statement. Count only material written in the score.
        next_t = start + seq_count * unit
        if next_t < end:
            next_cells = children(cell) if cell.gen < 2 else []
            reply = locate(next_cells, next_t, min(next_t + bar, end), other_voices + [lead])
            if reply is None and seq_count == 1:
                reply = locate([cell], next_t, min(next_t + bar, end), other_voices)
            if reply:
                state(reply, placements)
                last, _, last_voice, _ = reply

        sec["motive"] = cell.label if last == cell else f"{cell.label} → {last.label}"
        sec["motive_voices"] = list(dict.fromkeys(st["voice"] for st in placements))
        if seq_count >= 2:
            sec.update(statements=seq_count, unit_beats=unit / beat,
                       seq_dir="up" if deg_step > 0 else "down")
        log.append({"start": int(start), "end": int(placements[-1]["start"] + last.span),
                    "kind": "poly_sequence" if seq_count >= 2 else "variation",
                    "seq_type": kind if seq_count >= 2 else None,
                    "motif": cell.key, "label": sec["motive"], "voices": sec["motive_voices"],
                    "statements": len(placements), "placements": placements})
    # A brief hint of the subject can anticipate an entry in a different voice.
    head = next((m for m in roots if m.family == "head"), None)
    for sec in episodes:
        if head is None or sec["end"] - sec["start"] < 2 * bar or rng.random() >= 0.15:
            continue
        end = sec["end"]
        entry = next((e for e in form["entries"] if end <= e["start"] < end + bar), None)
        start = ((end - bar // 2 - head.span) // beat) * beat
        if entry is None or start < sec["start"] + bar:
            continue
        voices = [int(v) for v in rng.permutation(nv) if v != entry["voice"]]
        echo = locate([head], start, start + head.span, voices)
        if echo:
            _add_soft_hints(hints, echo[2], start, head, echo[3], n)
            sec["false_entry"] = echo[2]
    return hints
