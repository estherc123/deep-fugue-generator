"""Stage 1 Motivic Variation, 3-4-Part Sequence, & History-Decay Planner.

Develops subject fragments (head, tail, middle cell) across episodes and
codettas with:
  - Musical variation operators (diatonic transposition, inversion, rhythmic
    diminution/augmentation, truncation, tail-extension, contour expansion)
    that can also be applied recursively to an existing variation
    ("variation of a variation").
  - Richer sequences (more frequent episodes with 3 or 4 sequential subparts
    moving either up or down, with optional cadential liquidation on the 4th).
  - Usage-frequency decay: once the fugue moves away from a variation theme,
    its selection weight decays with past appearances so over-used motifs fade
    out naturally while fresher motifs or child mutations take over.
  - Strict chord-tone & counterpoint vetting: every pinned motivic statement
    is anchored to maximize agreement with Stage 1.5's planned chords and
    checked for voice range, crossings, parallels, and harsh beat clashes;
    lighter echoes are emitted as soft `motif_hints` that bend naturally
    inside Stage 2 & Stage 3's contrapuntal rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import numpy as np

from .encode import MIDI_HI, MIDI_LO, NOTE0, STEPS_PER_Q, STOI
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


def extract_subject_elements(subject, tonic: int, mode: str, beat_steps: int) -> list[Motif]:
    """Extract core subject elements (head, tail, and optional inner cell) in diatonic degrees."""
    sc = _scale(mode == "minor")
    q = lambda x: max(1, int(Fraction(x) * STEPS_PER_Q))
    o0 = subject[0][0]
    raw = [(int(Fraction(o - o0) * STEPS_PER_Q), q(d), int(m)) for o, d, m in subject]
    if len(raw) < 3:
        return []

    def to_motif(seg, key, family, label) -> Motif | None:
        if len(seg) < 2:
            return None
        t0 = seg[0][0]
        d0 = _to_degree(seg[0][2], tonic, sc)[0]
        rel = tuple((o - t0, d, _to_degree(m, tonic, sc)[0] - d0) for o, d, m in seg)
        span = rel[-1][0] + rel[-1][1]
        if span < max(2, beat_steps // 2) or span > 2 * beat_steps + 2:
            return None
        # Require at least some melodic motion (not flat repeated notes)
        if len({r[2] for r in rel}) < 2:
            return None
        return Motif(key=key, family=family, label=label, notes=rel, gen=0)

    def take_span(seq, max_span):
        out = []
        for item in seq:
            out.append(item)
            sp = out[-1][0] + out[-1][1] - out[0][0]
            if (sp >= beat_steps and len(out) >= 3) or sp >= max_span:
                break
        return out

    motifs: list[Motif] = []
    head_seg = take_span(raw, 2 * beat_steps)
    m_head = to_motif(head_seg, "head", "head", "subject head")
    if m_head:
        motifs.append(m_head)

    # Tail: walk backwards from end of subject
    tail_rev = []
    end_t = raw[-1][0] + raw[-1][1]
    for item in reversed(raw):
        tail_rev.append(item)
        sp = end_t - tail_rev[-1][0]
        if (sp >= beat_steps and len(tail_rev) >= 3) or sp >= 2 * beat_steps:
            break
    tail_seg = list(reversed(tail_rev))
    m_tail = to_motif(tail_seg, "tail", "tail", "subject tail")
    if m_tail and (not m_head or m_tail.notes != m_head.notes):
        motifs.append(m_tail)

    # Middle cell (if subject is long enough)
    if len(raw) >= 7:
        mid_i = len(raw) // 3
        mid_seg = take_span(raw[mid_i:], 2 * beat_steps)
        m_mid = to_motif(mid_seg, "mid", "mid", "subject inner figure")
        if m_mid and all(m_mid.notes != x.notes for x in motifs):
            motifs.append(m_mid)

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
        if len(notes) <= 3:
            return None
        cut = max(3, (len(notes) * 2) // 3)
        new_n = notes[:cut]
        if len({x[2] for x in new_n}) < 2:
            return None
        lbl = f"{m.label} fragmented"
    elif op == "diminish":
        # Tighten durations by half (down to 16th) for brisk sequential drive
        if m.span < beat_steps or all(d <= 1 for _, d, _ in notes):
            return None
        cur = 0
        out = []
        for _, d, deg in notes:
            nd = max(1, d // 2)
            out.append((cur, nd, deg))
            cur += nd
        if cur < max(2, beat_steps // 2):
            return None
        new_n = tuple(out)
        lbl = f"{m.label} diminished"
    elif op == "augment":
        # Stretch short 16ths slightly if result still fits inside 2 beats
        if m.span > beat_steps:
            return None
        cur = 0
        out = []
        for _, d, deg in notes:
            nd = min(beat_steps, d * 2)
            out.append((cur, nd, deg))
            cur += nd
        if cur > 2 * beat_steps:
            return None
        new_n = tuple(out)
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
                       n: int, nv: int, *, pin: bool = False) -> tuple[int, list[int], float] | None:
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
                    if ss > s0 and ss - 1 >= 0:
                        prev_m_self = pitches[0]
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
                        if wm_prev >= 0 and (m != prev_m_self) and (wm != wm_prev):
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
    """Populate episodes & codettas with chord-fitted motivic variations, 3-4-part sequences
    (ascending or descending), usage-frequency decay, and variation-of-variation continuations.

    Returns soft `motif_hints` for Stage 2 & Stage 3 (lighter echoes / partner imitations).
    Primary sequence/variation statements that pass strict harmonic & counterpoint vetting
    are written directly into `p["pnote"]` / `p["grid"]`.
    """
    mode, tonic, nv, n = form["mode"], form["tonic"], form["nv"], form["n_steps"]
    bar, beat = form["bar"], form["beat"]
    pool = build_initial_pool(subject, tonic, mode, beat)
    if not pool or nv < 2:
        return []

    ents = form["entries"]
    first_in = {}
    for e in ents:
        first_in[e["voice"]] = min(first_in.get(e["voice"], n), e["start"])

    # Usage tracking for frequency decay & variation-of-a-variation evolution
    usage: dict[str, int] = {}
    fam_usage: dict[str, int] = {}
    last_motif: Motif | None = None
    last_pair: tuple[int, int] | None = None
    soft_hints: list[dict] = []
    motif_log: list[dict] = []
    poly_sequences: list[dict] = []

    def is_free(v: int, t: int, dur: int) -> bool:
        if t < 0 or t + dur > n:
            return False
        if (p["pnote"][t:t + dur, v] > 0).any():
            return False
        if (p["active"][t:t + dur, v] != 2).any():
            return False
        # Leave at least 1 sixteenth before a pinned entry in the same voice
        if t + dur < n and p["pnote"][t + dur, v] >= 2:
            # Fine as long as not overlapping
            pass
        return True

    def pick_next_motif(max_span: int, allow_evolve: bool = True) -> tuple[Motif, str]:
        """Choose either a child mutation of last_motif or a decay-weighted motif from pool."""
        nonlocal pool
        # Chance to evolve the previous variation theme into a child variation ("variation of a variation")!
        if allow_evolve and last_motif is not None and last_motif.gen < 2 and rng.random() < 0.42:
            ops = ["invert", "truncate", "diminish", "expand", "tail_step", "augment"]
            rng.shuffle(ops)
            for op in ops:
                child = vary_motif(last_motif, op, beat)
                if child is not None and child.span <= max_span and child.key not in usage:
                    pool.append(child)
                    return child, "evolved"

        cands = [m for m in pool if m.span <= max_span]
        if not cands:
            cands = list(pool)
        weights = []
        for m in cands:
            u_m = usage.get(m.key, 0)
            u_f = fam_usage.get(m.family, 0)
            # Frequency decay: less likely to reappear the more often it has appeared!
            w = 1.0 / ((1.0 + 0.75 * u_m + 0.35 * u_f) ** 1.55)
            # Slight boost for clean gen-0/1 themes early, richer gen-1/2 later
            if last_motif is not None and m.key == last_motif.key:
                w *= 0.22  # moved away -> cool down immediate verbatim repeat
            elif last_motif is not None and m.family == last_motif.family:
                w *= 0.65
            weights.append(max(1e-4, w))
        probs = np.array(weights, dtype=np.float64)
        probs /= probs.sum()
        chosen = cands[int(rng.choice(len(cands), p=probs))]
        return chosen, ("fresh" if usage.get(chosen.key, 0) == 0 else "recalled")

    episodes = sorted([x for x in form["sections"] if x["type"] == "episode"], key=lambda x: x["start"])
    for sec in episodes:
        a, b = sec["start"], sec["end"]
        ep_len = b - a
        # `rest_voice` only rests during the final 1 bar (or 2 bars if final episode);
        # do NOT exclude it (especially the soprano!) from an earlier 3-bar sequence!
        cad_reserve = bar if ep_len >= 3 * bar else (bar // 2)
        work_end = b - cad_reserve
        rest_start = max(a, b - (2 * bar if sec.get("final") else bar)) if sec.get("rest_voice") is not None else b
        act = [
            v for v in range(nv)
            if first_in.get(v, n) < a and (v != sec.get("rest_voice") or (sec.get("locked_sequence") and a + 3 * bar <= rest_start))
        ]
        if not act or ep_len < bar:
            continue

        # Pick leader & partner voices (rotate pairs, occasionally swap previous pair!)
        pairs = [(x, y) for x in act for y in act if x != y] or [(act[0], act[0])]
        swapped = False
        if last_pair is not None and last_pair[0] in act and last_pair[1] in act and rng.random() < 0.28:
            lead, foll = last_pair[1], last_pair[0]
            swapped = True
        else:
            fresh_pairs = [pr for pr in pairs if last_pair is None or set(pr) != set(last_pair)] or pairs
            lead, foll = fresh_pairs[int(rng.integers(len(fresh_pairs)))]

        kind = sec.get("sequence")
        work_len = work_end - a

        if kind and work_len >= 2 * beat:
            # ---- True Polyphonic Sequence: 3 or 4 statements across ALL active voices! ---- #
            # Match unit U and diatonic step deg_step 1-to-1 with Stage 1.5's harmonic chain:
            #   fifths       -> 1 bar,  -1 diatonic step/bar (two falling 5ths = net -1 step)
            #   rising56     -> 1 bar,  +1 diatonic step/bar (I->vi6, ii->vii6, iii->I6)
            #   falling63    -> 2 beats (or 1 beat), -2 (or -1) diatonic steps
            #   rising_steps -> 2 beats (or 1 beat), +2 (or +1) diatonic steps
            if kind == "fifths":
                U, deg_step = bar, -1
            elif kind == "rising56":
                U, deg_step = bar, 1
            elif kind == "falling63":
                if work_len // (2 * beat) >= 3:
                    U, deg_step = 2 * beat, -2
                else:
                    U, deg_step = beat, -1
            else:  # rising_steps
                if work_len // (2 * beat) >= 3:
                    U, deg_step = 2 * beat, 2
                else:
                    U, deg_step = beat, 1

            max_k = work_len // U
            if max_k < 2 and kind in ("fifths", "rising56"):
                # Short episode (e.g. 2-3 bars): fall back to half-bar / 1-beat steps so 3 statements fit!
                U = max(beat, bar // 2)
                deg_step = 1 if kind == "rising56" else -1
                max_k = work_len // U

            if sec.get("locked_sequence"):
                # Match Stage 1.5's locked 3-bar sequential chord chain exactly!
                k_stm = min(3, max(2, max_k))
            elif max_k >= 4:
                k_stm = 4 if rng.random() < 0.60 else 3
            elif max_k >= 3:
                k_stm = 3
            else:
                k_stm = max(2, max_k)

            # Put the lead variation prominently in the SOPRANO (~70%) so the listener hears it clearly!
            if act[0] in act and rng.random() < 0.72:
                lead = act[0]
                foll = act[1] if len(act) >= 2 else act[0]
            motif, origin = pick_next_motif(max_span=min(U, 2 * beat))
            # On locked_sequence episodes, guide Statement 0 with SOFT hints (not hard pinned notes!)
            # so Stage 2 & 3 generate Statement 0 100% onto Stage 1.5's sequential chord tones,
            # ensuring Statements 1 & 2 transpose cleanly with ~90%+ chord adherence!
            wrote_lead0 = False
            if is_free(lead, a, motif.span):
                fit0 = _fit_anchor_degree(motif, a, lead, centres[lead], p, key_rel, tonic, beat, n, nv,
                                              pin=not (sec.get("locked_sequence") or sec.get("codetta")))
                if fit0 is not None:
                    if sec.get("locked_sequence") or sec.get("codetta"):
                        _add_soft_hints(soft_hints, lead, a, motif, fit0[1], n, weight=2.8)
                    else:
                        _write_pinned_motif(p, lead, a, motif, fit0[1], n)
                    wrote_lead0 = True
            imitate = wrote_lead0 and (lead != foll) and (motif.span <= max(beat, U // 2))
            if imitate:
                t_f = a + U // 2
                if t_f + motif.span <= a + U and is_free(foll, t_f, motif.span):
                    fit_f = _fit_anchor_degree(motif, t_f, foll, centres[foll], p, key_rel, tonic, beat, n, nv)
                    if fit_f is not None:
                        _add_soft_hints(soft_hints, foll, t_f, motif, fit_f[1], n, weight=3.0 if sec.get("locked_sequence") else 4.0)

            if k_stm >= 2 and act:
                liq_last = False if sec.get("locked_sequence") else bool(k_stm >= 4 and rng.random() < 0.45)
                poly_sequences.append({
                    "start": int(a),
                    "unit": int(U),
                    "statements": int(k_stm),
                    "deg_step": int(deg_step),
                    "voices": [int(v) for v in act],
                    "kind": kind,
                    "liquidate_last": liq_last,
                })
                usage[motif.key] = usage.get(motif.key, 0) + k_stm
                fam_usage[motif.family] = fam_usage.get(motif.family, 0) + 1
                sec["motive"] = motif.label + (" (voices swapped)" if swapped else "") + f" [{origin}]"
                sec["motive_voices"] = [lead, foll] if imitate else [lead]
                sec["statements"] = int(k_stm)
                sec["unit_beats"] = U / beat
                sec["sequenced_voices"] = len(act)
                sec["seq_dir"] = "up" if deg_step > 0 else "down"
                last_motif = motif
                last_pair = (lead, foll)
                motif_log.append({
                    "start": int(a), "end": int(a + k_stm * U), "kind": "poly_sequence",
                    "seq_type": kind, "dir": sec["seq_dir"], "deg_step": int(deg_step),
                    "motif": motif.key, "label": sec["motive"],
                    "statements": int(k_stm), "voices": [int(v) for v in act],
                })
        else:
            # ---- Non-sequence episode / bridge: varied repetition + possible variation-of-variation ---- #
            motif, origin = pick_next_motif(max_span=min(bar, 2 * beat))
            # Occasionally mutate mid-episode so the variation theme itself evolves and gets slightly repeated!
            child_m = None
            if motif.gen < 2 and ep_len >= 2 * bar and rng.random() < 0.55:
                for op in rng.permutation(["invert", "truncate", "expand", "tail_step", "diminish"]):
                    cand_c = vary_motif(motif, str(op), beat)
                    if cand_c is not None and cand_c.span <= min(bar, 2 * beat):
                        child_m = cand_c
                        break

            slots = []
            step_u = bar if ep_len >= 3 * bar else max(beat, bar // 2)
            t_cur = a
            idx_slot = 0
            while t_cur + motif.span <= work_end and idx_slot < 4:
                v_use = lead if idx_slot % 2 == 0 else foll
                use_child = (child_m is not None and idx_slot >= 2)
                m_slot = child_m if use_child else motif
                if is_free(v_use, t_cur, m_slot.span):
                    fit = _fit_anchor_degree(m_slot, t_cur, v_use, centres[v_use], p, key_rel, tonic, beat, n, nv,
                                                 pin=idx_slot == 0)
                    if fit is not None:
                        if idx_slot == 0:
                            _write_pinned_motif(p, v_use, t_cur, m_slot, fit[1], n)
                        else:
                            # Strong soft guidance for partner echo & evolved child variation!
                            _add_soft_hints(soft_hints, v_use, t_cur, m_slot, fit[1], n, weight=4.0 if idx_slot == 1 else 3.2)
                        slots.append((v_use, m_slot.key))
                t_cur += step_u
                idx_slot += 1

            if slots:
                usage[motif.key] = usage.get(motif.key, 0) + sum(1 for _, mk in slots if mk == motif.key)
                fam_usage[motif.family] = fam_usage.get(motif.family, 0) + 1
                lbl = motif.label + f" [{origin}]"
                if child_m is not None and any(mk == child_m.key for _, mk in slots):
                    usage[child_m.key] = usage.get(child_m.key, 0) + sum(1 for _, mk in slots if mk == child_m.key)
                    lbl += f" -> {child_m.label}"
                    last_motif = child_m
                else:
                    last_motif = motif
                sec["motive"] = lbl
                sec["motive_voices"] = sorted({v_ for v_, _ in slots})
                last_pair = (lead, foll)
                motif_log.append({
                    "start": int(a), "end": int(b), "kind": "variation",
                    "motif": motif.key, "label": lbl,
                    "statements": len(slots), "voices": sec["motive_voices"],
                })

        # Optional false entry (head or inverted head) late in the last bar before an entry!
        nxt = next((e for e in ents if e["start"] >= b and e["start"] - b < bar), None)
        head_m = next((m for m in pool if m.key == "head"), None)
        if head_m and nxt is not None and ep_len >= 2 * bar and rng.random() < 0.15:
            fe_m = vary_motif(head_m, "invert", beat) if rng.random() < 0.35 else head_m
            if fe_m is None:
                fe_m = head_m
            t_fe = b - bar // 2 - fe_m.span
            t_fe -= t_fe % beat
            cands_v = [v for v in range(nv) if v != nxt["voice"] and is_free(v, t_fe, fe_m.span)]
            if t_fe >= a + bar and cands_v:
                v_fe = cands_v[int(rng.integers(len(cands_v)))]
                fit_fe = _fit_anchor_degree(fe_m, t_fe, v_fe, centres[v_fe], p, key_rel, tonic, beat, n, nv)
                if fit_fe is not None:
                    _add_soft_hints(soft_hints, v_fe, t_fe, fe_m, fit_fe[1], n, weight=3.0)
                    sec["false_entry"] = v_fe

    p["motif_hints"] = soft_hints
    p["motif_log"] = motif_log
    p["poly_sequences"] = poly_sequences
    return soft_hints
