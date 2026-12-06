"""Extract a unified phrase-level Bach chord progression dataset from all
1,466 curated Bach movements in `manifests/bach_complete_manifest.jsonl`.

Uses expert human Roman-numeral / DCML annotations directly for the 613
expert-annotated movements (DCML English/French Suites & Solo Violin/Cello,
When-in-Rome Chorales / WTC / Crucifixus / Chaconne, Little Organ Book), and
falls back cleanly to `labels.py` for the remaining 853 score-only movements
(Concertos, Partitas, Goldberg, Orchestral Suites, Cantatas, Organ, etc.).

Usage:
    PYTHONPATH=src .venv/bin/python -m fugue_data.generator.bach_phrase_dataset
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .encode import STEPS_PER_Q
from .labels import (
    MAJOR_SCALE,
    MINOR_SCALE,
    QUAL_NAMES,
    QUALS,
    _local_tonic,
    cadences,
    chords,
    harmonic_unit,
)

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "manifests" / "bach_complete_manifest.jsonl"
OUT_DIR = ROOT / "data" / "bach_phrases"

# --------------------------------------------------------------------------- #
# Unified 433-state chord vocabulary (superset of harmony.py's 217 states)    #
# 0 = NONE; 1..432 = (r_rel in 0..11, qual in 0..8, inv in 0..3)              #
# --------------------------------------------------------------------------- #
N_QUALS = len(QUAL_NAMES)
N_INVS = 4
N_STATES = 1 + 12 * N_QUALS * N_INVS  # 433

QUAL_TO_IDX = {q: i for i, q in enumerate(QUAL_NAMES)}

DCML_TO_QUAL = {
    "M": "maj",
    "m": "min",
    "o": "dim",
    "+": "aug",
    "Mm7": "dom7",
    "mm7": "min7",
    "%7": "hdim7",
    "o7": "dim7",
    "MM7": "maj7",
    "mM7": "min7",
    "+7": "aug",
    "+M7": "aug",
}

CAD_TO_ID = {"none": 0, "PAC": 1, "IAC": 2, "HC": 3, "DC": 4}
ID_TO_CAD = {v: k for k, v in CAD_TO_ID.items()}

GENRE_MAP = {
    "chorale": 1,
    "fugue": 2,
    "canon": 2,
    "prelude": 3,
    "keyboard_suite": 4,
    "keyboard_other": 4,
    "organ": 5,
    "concerto": 6,
    "orchestral_suite": 6,
    "solo_strings_wind": 7,
    "chamber_sonata": 7,
    "cantata_chorus": 8,
    "cantata_aria": 8,
    "cantata_recitative": 8,
    "mass_passion_oratorio": 8,
    "motet": 8,
    "other": 0,
}
GENRE_NAMES = {
    0: "any",
    1: "chorale",
    2: "fugue",
    3: "prelude",
    4: "keyboard",
    5: "organ",
    6: "concerto_orch",
    7: "chamber_solo",
    8: "vocal",
}

# Always keep our 4 standard held-out Bach fugue subjects in validation!
FORCE_VAL_BWVS = {"BWV847", "BWV870", "BWV543", "BWV886"}

# Diatonic triads/7ths in major & minor (for automatic harmonic richness bucketing)
_DIATONIC_MAJ = {
    (0, "maj"), (0, "maj7"), (2, "min"), (2, "min7"), (4, "min"), (4, "min7"),
    (5, "maj"), (5, "maj7"), (7, "maj"), (7, "dom7"), (9, "min"), (9, "min7"),
    (11, "dim"), (11, "hdim7"),
}
_DIATONIC_MIN = {
    (0, "min"), (0, "min7"), (2, "dim"), (2, "hdim7"), (3, "maj"), (3, "maj7"),
    (5, "min"), (5, "min7"), (7, "maj"), (7, "dom7"), (7, "min"),
    (8, "maj"), (8, "maj7"), (10, "maj"), (10, "dom7"), (11, "dim"), (11, "dim7"),
}


def state_to_id(r_rel: int | None, qual: str | None, inv: int = 0) -> int:
    if r_rel is None or qual is None or qual not in QUAL_TO_IDX:
        return 0
    qi = QUAL_TO_IDX[qual]
    tones = QUALS[qual]
    inv_c = max(0, min(int(inv), len(tones) - 1, N_INVS - 1))
    return 1 + ((int(r_rel) % 12) * N_QUALS + qi) * N_INVS + inv_c


def id_to_state(idx: int) -> tuple[int, str, int] | None:
    if idx <= 0 or idx >= N_STATES:
        return None
    x = idx - 1
    inv = x % N_INVS
    x //= N_INVS
    qi = x % N_QUALS
    r_rel = x // N_QUALS
    q = QUAL_NAMES[qi]
    inv = min(inv, len(QUALS[q]) - 1)
    return (r_rel, q, inv)


def infer_inv(root_pc: int, qual: str, bass_pc: int | None) -> int:
    if bass_pc is None:
        return 0
    iv = (bass_pc - root_pc) % 12
    tones = QUALS[qual]
    for k, t in enumerate(tones):
        if iv == t % 12:
            return k
    return 0


def remap_state_key(cid: int, old_tonic: int, new_tonic: int) -> int:
    st = id_to_state(cid)
    if st is None:
        return 0
    r, q, inv = st
    abs_r = (old_tonic + r) % 12
    return state_to_id((abs_r - new_tonic) % 12, q, inv)


def _match_qual_from_pcs(root_pc: int, pcs: set[int]) -> str:
    """Match a set of pitch classes relative to `root_pc` to the closest QUAL_NAMES entry."""
    ivs = {(p - root_pc) % 12 for p in pcs}
    best_q, best_s = "maj", -99.0
    for q, tones in QUALS.items():
        ts = set(tones)
        hit = len(ivs & ts)
        miss = len(ts - ivs)
        extra = len(ivs - ts)
        s = 2.0 * hit - 1.5 * miss - 0.8 * extra
        if s > best_s:
            best_s, best_q = s, q
    return best_q


# --------------------------------------------------------------------------- #
# Score loading (fast DCML TSV + music21 concert-pitch fallback)              #
# --------------------------------------------------------------------------- #
def _parse_timesig_str(ts_str: str | None) -> tuple[int, int]:
    if not ts_str:
        return (4, 4)
    try:
        a, b = str(ts_str).strip().split("/")
        num, den = int(a), int(b)
        if 1 <= num <= 24 and den in (1, 2, 4, 8, 16):
            return (num, den)
    except Exception:
        pass
    return (4, 4)


def _load_dcml_notes(notes_path: Path, row: dict) -> tuple[list[list[tuple[int, int, int]]], int, tuple[int, int]]:
    by_voice: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    ts_str = (row.get("time_signatures") or ["4/4"])[0]
    max_e = 0
    with notes_path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            qb = r.get("quarterbeats", "")
            dqb = r.get("duration_qb", "")
            mp = r.get("midi", "")
            if not qb or not dqb or not mp:
                continue
            try:
                s = int(round(float(Fraction(qb)) * STEPS_PER_Q))
                d = max(1, int(round(float(Fraction(dqb)) * STEPS_PER_Q)))
                m = int(round(float(mp)))
            except Exception:
                continue
            if not (21 <= m <= 108) or s < 0:
                continue
            vk = (r.get("staff", "1"), r.get("voice", "1"))
            by_voice.setdefault(vk, []).append((s, s + d, m))
            if s + d > max_e:
                max_e = s + d
    voices = []
    for ev in by_voice.values():
        ev.sort()
        voices.append(ev)
    voices.sort(key=lambda ev: -float(np.mean([m for _, _, m in ev])) if ev else 0.0)
    meter = _parse_timesig_str(ts_str)
    return voices, max_e, meter


def _load_music21_notes(score_ref: str | Path, row: dict) -> tuple[list[list[tuple[int, int, int]]], int, tuple[int, int], float]:
    import music21

    sref = str(score_ref)
    if sref.startswith("music21:"):
        sc = music21.corpus.parse(sref[len("music21:"):])
    else:
        sc = music21.converter.parse(sref)
    # Concert pitch normalization for transposing orchestral/cantata scores
    try:
        sc = sc.toSoundingPitch()
    except Exception:
        pass

    ts_list = list(sc.recurse().getElementsByClass(music21.meter.TimeSignature))
    if ts_list:
        meter = (int(ts_list[0].numerator), int(ts_list[0].denominator))
    else:
        meter = _parse_timesig_str((row.get("time_signatures") or ["4/4"])[0])

    # Detect pickup / first measure offset shift (useful for aligning RomanText)
    first_m_off = 0.0
    try:
        parts0 = list(sc.parts)
        if parts0:
            ms0 = list(parts0[0].getElementsByClass(music21.stream.Measure))
            if ms0 and ms0[0].number == 0:
                first_m_off = float(ms0[0].duration.quarterLength)
    except Exception:
        pass

    parts = list(sc.parts) if sc.parts else [sc]
    voices: list[list[tuple[int, int, int]]] = []
    max_e = 0
    for part in parts:
        ev: list[tuple[int, int, int]] = []
        for el in part.flatten().notes:
            ql = float(el.quarterLength)
            if ql <= 0:
                continue
            s = int(round(float(el.offset) * STEPS_PER_Q))
            e = max(s + 1, int(round((float(el.offset) + ql) * STEPS_PER_Q)))
            if s < 0:
                continue
            if hasattr(el, "pitches"):
                for p in el.pitches:
                    m = int(p.midi)
                    if 21 <= m <= 108:
                        ev.append((s, e, m))
            else:
                m = int(el.pitch.midi)
                if 21 <= m <= 108:
                    ev.append((s, e, m))
            if e > max_e:
                max_e = e
        if ev:
            ev.sort()
            voices.append(ev)
    voices.sort(key=lambda ev: -float(np.mean([m for _, _, m in ev])) if ev else 0.0)
    return voices, max_e, meter, first_m_off


# --------------------------------------------------------------------------- #
# Expert harmony extraction (DCML TSV & RomanText)                            #
# --------------------------------------------------------------------------- #
def _extract_dcml_expert(harm_path: Path, n_steps: int, unit: int) -> tuple[list[dict], list[tuple[int, str]]] | None:
    """Return per-unit chord dicts and [(unit_idx, cad_type), ...] from DCML harmonies.tsv."""
    hs = []
    with harm_path.open() as fh:
        for h in csv.DictReader(fh, delimiter="\t"):
            qb = h.get("quarterbeats", "")
            ct = h.get("chord_type", "")
            rt = h.get("root", "")
            if not qb or ct not in DCML_TO_QUAL or rt in ("", None):
                continue
            try:
                st = int(round(float(Fraction(qb)) * STEPS_PER_Q))
                lt, lmin = _local_tonic(h["globalkey"], h["localkey"])
                r_rel = (7 * int(float(rt))) % 12
                bn = h.get("bass_note", "")
                b_rel = (7 * int(float(bn))) % 12 if bn not in ("", None) else r_rel
                q = DCML_TO_QUAL[ct]
                inv = infer_inv(r_rel, q, b_rel)
                cad_raw = (h.get("cadence") or "").strip().upper()
                cad_t = None
                if "PAC" in cad_raw:
                    cad_t = "PAC"
                elif "IAC" in cad_raw:
                    cad_t = "IAC"
                elif "HC" in cad_raw:
                    cad_t = "HC"
                elif "DC" in cad_raw or "EC" in cad_raw:
                    cad_t = "DC"
                p_end = "}" in (h.get("phraseend") or "")
                hs.append((st, lt, int(bool(lmin)), r_rel, q, inv, cad_t, p_end))
            except Exception:
                continue
    if len(hs) < 4:
        return None
    hs.sort(key=lambda x: x[0])

    n_units = max(1, (n_steps + unit - 1) // unit)
    out_ch = []
    cad_marks: list[tuple[int, str]] = []
    k = 0
    for u in range(n_units):
        t = u * unit
        while k + 1 < len(hs) and hs[k + 1][0] <= t:
            k += 1
        st, lt, lmin, r_rel, q, inv, cad_t, p_end = hs[k]
        if st > t + unit:
            out_ch.append({"cid": 0, "key": (lt, lmin), "r_rel": None, "qual": None, "inv": 0})
        else:
            out_ch.append({
                "cid": state_to_id(r_rel, q, inv),
                "key": (lt, lmin),
                "r_rel": r_rel,
                "qual": q,
                "inv": inv,
            })
        # Check if any harmony event inside [t, t+unit) marks a cadence/phrase end
        for j in range(k, len(hs)):
            if hs[j][0] >= t + unit:
                break
            if hs[j][0] >= t:
                if hs[j][6] is not None:
                    cad_marks.append((u, hs[j][6]))
                elif hs[j][7]:
                    cad_marks.append((u, "none"))
    return out_ch, cad_marks


def _extract_rntxt_expert(rntxt_path: Path, n_steps: int, unit: int) -> tuple[list[dict], list[tuple[int, str]]] | None:
    """Parse RomanText (.txt / .rntxt) via music21 into per-unit chord dicts + phrase/cadence marks."""
    import music21

    try:
        sc = music21.converter.parse(str(rntxt_path), format="romanText")
    except Exception:
        return None

    events = []
    phrase_breaks: set[int] = set()
    # Collect explicit phrase/double-bar marks from measures if present
    try:
        for m in sc.recurse().getElementsByClass(music21.stream.Measure):
            rb = getattr(m, "rightBarline", None)
            if rb is not None and getattr(rb, "type", "") in ("double", "final", "regular-double"):
                off_end = float(m.offset) + float(m.duration.quarterLength)
                u_end = max(0, int(round(off_end * STEPS_PER_Q)) // unit - 1)
                phrase_breaks.add(u_end)
    except Exception:
        pass

    for rn in sc.flatten().getElementsByClass(music21.roman.RomanNumeral):
        try:
            st = int(round(float(rn.offset) * STEPS_PER_Q))
            k_obj = rn.key
            lt = int(k_obj.tonic.pitchClass)
            lmin = 1 if k_obj.mode == "minor" else 0
            abs_r = int(rn.root().pitchClass)
            abs_b = int(rn.bass().pitchClass)
            pcs = {int(p.pitchClass) for p in rn.pitches}
            q = _match_qual_from_pcs(abs_r, pcs)
            r_rel = (abs_r - lt) % 12
            inv = infer_inv(abs_r, q, abs_b)
            # Check text/lyric or figure for cadence hints
            events.append((st, lt, lmin, r_rel, q, inv))
        except Exception:
            continue

    if len(events) < 4:
        return None
    events.sort(key=lambda x: x[0])

    # Align total duration cleanly (if score has slightly longer/shorter tail)
    max_ev_step = events[-1][0] + unit
    eff_steps = max(unit * 4, min(n_steps, max_ev_step + 4 * unit)) if n_steps > 0 else max_ev_step
    n_units = max(1, (eff_steps + unit - 1) // unit)

    out_ch = []
    k = 0
    for u in range(n_units):
        t = u * unit
        while k + 1 < len(events) and events[k + 1][0] <= t:
            k += 1
        st, lt, lmin, r_rel, q, inv = events[k]
        if st > t + unit:
            out_ch.append({"cid": 0, "key": (lt, lmin), "r_rel": None, "qual": None, "inv": 0})
        else:
            out_ch.append({
                "cid": state_to_id(r_rel, q, inv),
                "key": (lt, lmin),
                "r_rel": r_rel,
                "qual": q,
                "inv": inv,
            })

    # Detect cadences cleanly on expert chord stream + explicit phrase_breaks
    cad_marks: list[tuple[int, str]] = []
    for u in range(1, n_units):
        c = out_ch[u]
        if c["r_rel"] is None:
            continue
        p = out_ch[u - 1]
        is_break = (u in phrase_breaks) or (u == n_units - 1)
        if c["r_rel"] == 0 and c["qual"] in ("maj", "min") and c["inv"] == 0:
            if p["r_rel"] == 7 and p["qual"] in ("maj", "dom7"):
                if is_break or (u + 1 < n_units and out_ch[u + 1]["r_rel"] != 0):
                    cad_marks.append((u, "PAC" if is_break else "IAC"))
                    continue
        if c["r_rel"] == 7 and c["qual"] == "maj" and c["inv"] == 0 and p["r_rel"] != 7:
            if is_break:
                cad_marks.append((u, "HC"))
                continue
        if c["r_rel"] in (8, 9) and c["qual"] in ("maj", "min") and c["inv"] == 0:
            if p["r_rel"] == 7 and p["qual"] in ("maj", "dom7") and is_break:
                cad_marks.append((u, "DC"))
                continue
        if is_break:
            cad_marks.append((u, "none"))
    return out_ch, cad_marks


# --------------------------------------------------------------------------- #
# Voice-line extraction per harmonic unit (for pinned melody conditioning)    #
# --------------------------------------------------------------------------- #
def _voice_pcs_per_unit(
    voices: list[list[tuple[int, int, int]]],
    n_units: int,
    unit: int,
    keys: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract onset pitch-class & weak-subdivision bitmask (relative to local key)
    for the top voice (index 0) and a lower contrasting voice (bass or inner)."""
    top_on = np.full(n_units, -1, dtype=np.int8)
    top_wk = np.zeros(n_units, dtype=np.uint16)
    alt_on = np.full(n_units, -1, dtype=np.int8)
    alt_wk = np.zeros(n_units, dtype=np.uint16)

    if not voices:
        return top_on, top_wk, alt_on, alt_wk

    def fill_voice(ev, on_arr, wk_arr):
        for s, e, m in ev:
            u = s // unit
            if u < 0 or u >= n_units:
                continue
            kt = keys[u][0]
            pc_rel = (m - kt) % 12
            if s % unit == 0:
                if on_arr[u] < 0:
                    on_arr[u] = pc_rel
            else:
                wk_arr[u] |= (1 << pc_rel)
            # Also mark sustained note across next unit boundary as onset if empty
            u_end = min(n_units - 1, (e - 1) // unit)
            for u2 in range(u + 1, u_end + 1):
                if on_arr[u2] < 0:
                    on_arr[u2] = (m - keys[u2][0]) % 12

    fill_voice(voices[0], top_on, top_wk)
    if len(voices) >= 2:
        # Pick an inner voice if >=3 voices (e.g. alto/tenor), else bass
        alt_idx = 1 if len(voices) >= 3 else len(voices) - 1
        fill_voice(voices[alt_idx], alt_on, alt_wk)
    return top_on, top_wk, alt_on, alt_wk


# --------------------------------------------------------------------------- #
# Phrase slicing & harmonic richness scoring                                  #
# --------------------------------------------------------------------------- #
def _compute_richness_score(cids: list[int], keys: list[tuple[int, int]]) -> float:
    """Continuous harmonic richness score (non-diatonic + 7ths + modulations)."""
    n = 0
    non_diat = 0
    sev = 0
    key_changes = 0
    for u, cid in enumerate(cids):
        st = id_to_state(cid)
        if st is None:
            continue
        r, q, _ = st
        n += 1
        diat = _DIATONIC_MIN if keys[u][1] else _DIATONIC_MAJ
        if (r, q) not in diat:
            non_diat += 1
        if q in ("dom7", "min7", "hdim7", "dim7", "maj7"):
            sev += 1
        if u > 0 and keys[u] != keys[u - 1]:
            key_changes += 1
    if n == 0:
        return 0.5
    return float((non_diat / n) * 2.5 + (sev / n) * 0.8 + (0.35 if key_changes > 0 else 0.0))


def _extract_movement_context(ch_seq: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-unit movement-level features before phrase slicing:
      - next_key_abs[u]: next distinct local tonic pc (0..11) within 16 units, else current tonic
      - next_minor[u]:   mode (0/1) of that upcoming key
      - dist_to_mod[u]:  units until next key change (1..15), or 16 if none within 16 units
      - pedal_pc_rel[u]: -1 if no pedal, else (pedal_bass_pc - local_tonic) % 12 when bass holds >=4 units
    """
    n_u = len(ch_seq)
    next_k = np.zeros(n_u, dtype=np.int8)
    next_m = np.zeros(n_u, dtype=np.int8)
    dist_m = np.full(n_u, 16, dtype=np.int8)

    # Forward scan for upcoming key changes (sees across phrase boundaries!)
    cur_nk, cur_nm, cur_d = ch_seq[-1]["key"][0], ch_seq[-1]["key"][1], 16
    for u in range(n_u - 1, -1, -1):
        kt, km = ch_seq[u]["key"]
        if u + 1 < n_u and ch_seq[u + 1]["key"] != (kt, km):
            cur_nk, cur_nm, cur_d = ch_seq[u + 1]["key"][0], ch_seq[u + 1]["key"][1], 1
        elif cur_d < 16:
            cur_d = min(16, cur_d + 1)
        if cur_d < 16:
            next_k[u] = cur_nk
            next_m[u] = cur_nm
            dist_m[u] = cur_d
        else:
            next_k[u] = kt
            next_m[u] = km
            dist_m[u] = 16

    # Pedal bass detection: same absolute bass pitch class for >= 4 consecutive units with >= 2 chords
    bass_abs = np.full(n_u, -1, dtype=np.int8)
    for u, c in enumerate(ch_seq):
        if c["r_rel"] is not None and c["qual"] is not None:
            kt = c["key"][0]
            root = (kt + c["r_rel"]) % 12
            tones = QUALS[c["qual"]]
            bass_abs[u] = (root + tones[min(c["inv"], len(tones) - 1)]) % 12

    pedal_rel = np.full(n_u, -1, dtype=np.int8)
    u = 0
    while u < n_u:
        b0 = int(bass_abs[u])
        if b0 < 0:
            u += 1
            continue
        v = u + 1
        while v < n_u and int(bass_abs[v]) == b0:
            v += 1
        if v - u >= 4:
            uniq_ch = len({ch_seq[k]["cid"] for k in range(u, v) if ch_seq[k]["cid"] > 0})
            if uniq_ch >= 2:
                for k in range(u, v):
                    pedal_rel[k] = (b0 - ch_seq[k]["key"][0]) % 12
        u = v

    return next_k, next_m, dist_m, pedal_rel


def _slice_phrases(
    ch_seq: list[dict],
    cad_marks: list[tuple[int, str]],
    per_bar: int,
    top_on: np.ndarray,
    top_wk: np.ndarray,
    alt_on: np.ndarray,
    alt_wk: np.ndarray,
    meta: dict,
    min_len: int = 6,
    max_len: int = 44,
    ctx_len: int = 4,
) -> list[dict]:
    n_u = len(ch_seq)
    if n_u < min_len:
        return []

    next_k_abs, next_m_all, dist_mod_all, pedal_rel_all = _extract_movement_context(ch_seq)

    # Consolidate cadence marks by unit (prefer PAC > IAC > HC > DC > none)
    cad_rank = {"PAC": 0, "IAC": 1, "HC": 2, "DC": 3, "none": 4}
    cad_at: dict[int, str] = {}
    for u, ct in cad_marks:
        if 0 <= u < n_u:
            if u not in cad_at or cad_rank[ct] < cad_rank[cad_at[u]]:
                cad_at[u] = ct

    # Build cut points (inclusive end unit of each phrase)
    cuts: list[tuple[int, str]] = []
    cur_start = 0
    for u in sorted(cad_at):
        if u - cur_start + 1 >= min_len:
            cuts.append((u, cad_at[u]))
            cur_start = u + 1
    if cur_start < n_u:
        if n_u - cur_start >= min_len:
            cuts.append((n_u - 1, cad_at.get(n_u - 1, "none")))
        elif cuts:
            # Merge tiny trailing tail into last phrase if within max_len
            prev_u, prev_ct = cuts[-1]
            if (n_u - 1) - (cuts[-2][0] + 1 if len(cuts) >= 2 else 0) + 1 <= max_len:
                cuts[-1] = (n_u - 1, cad_at.get(n_u - 1, prev_ct))

    # Split any overly long span (> max_len) cleanly at bar boundaries
    final_spans: list[tuple[int, int, str]] = []
    s = 0
    for e_inc, ct in cuts:
        e = e_inc + 1
        while e - s > max_len:
            # Pick a clean bar boundary near s + 28..32
            target = s + min(32, max(16, (e - s) // 2))
            if per_bar > 1:
                target = max(s + min_len, (target // per_bar) * per_bar)
            if target >= e - min_len:
                break
            final_spans.append((s, target, "none"))
            s = target
        if e - s >= min_len:
            final_spans.append((s, e, ct))
        s = e

    phrases = []
    for s, e, ct in final_spans:
        L = e - s
        if L < min_len or L > max_len:
            continue
        seg = ch_seq[s:e]
        cids = [x["cid"] for x in seg]
        # Skip degenerate all-NONE or >40% NONE phrases
        if sum(c == 0 for c in cids) > 0.4 * L:
            continue
        keys = [x["key"] for x in seg]
        t0 = keys[0][0]
        key_rel = np.array([(kt - t0) % 12 for kt, _ in keys], dtype=np.int8)
        minor = np.array([int(km) for _, km in keys], dtype=np.int8)
        beat_pos = np.array([(u % max(1, per_bar)) for u in range(s, e)], dtype=np.int8)
        if s > 0 and ch_seq[s - 1]["cid"] > 0:
            prev_c = remap_state_key(ch_seq[s - 1]["cid"], ch_seq[s - 1]["key"][0], t0)
        else:
            prev_c = 0

        # Explicit preceding 4-beat trajectory (pos = -4..-1) for smooth phrase-to-phrase continuation!
        c_start = max(0, s - ctx_len)
        p_len = s - c_start
        prev_chords = np.zeros(ctx_len, dtype=np.int16)
        prev_key_rel = np.zeros(ctx_len, dtype=np.int8)
        prev_minor = np.zeros(ctx_len, dtype=np.int8)
        prev_beat_pos = np.zeros(ctx_len, dtype=np.int8)
        if p_len > 0:
            off = ctx_len - p_len  # right-align so index ctx_len-1 is ALWAYS immediately before unit 0!
            for j, u_p in enumerate(range(c_start, s)):
                prev_chords[off + j] = int(ch_seq[u_p]["cid"])
                prev_key_rel[off + j] = (ch_seq[u_p]["key"][0] - t0) % 12
                prev_minor[off + j] = int(ch_seq[u_p]["key"][1])
                prev_beat_pos[off + j] = u_p % max(1, per_bar)

        next_key_rel = np.array([(int(next_k_abs[u]) - keys[u - s][0]) % 12 for u in range(s, e)], dtype=np.int8)
        next_minor_seg = next_m_all[s:e].copy()
        dist_mod_seg = dist_mod_all[s:e].copy()
        pedal_seg = pedal_rel_all[s:e].copy()

        rich_raw = _compute_richness_score(cids, keys)
        phrases.append({
            "chord_ids": np.array(cids, dtype=np.int16),
            "key_rel": key_rel,
            "minor": minor,
            "beat_pos": beat_pos,
            "per_bar": int(min(15, max(1, per_bar))),
            "top_on": top_on[s:e].copy(),
            "top_wk": top_wk[s:e].copy(),
            "alt_on": alt_on[s:e].copy(),
            "alt_wk": alt_wk[s:e].copy(),
            "prev_chord": int(prev_c),
            "prev_chords": prev_chords,
            "prev_key_rel": prev_key_rel,
            "prev_minor": prev_minor,
            "prev_beat_pos": prev_beat_pos,
            "prev_len": int(p_len),
            "next_key_rel": next_key_rel,
            "next_minor": next_minor_seg,
            "dist_to_mod": dist_mod_seg,
            "pedal_pc": pedal_seg,
            "end_key_rel": int(key_rel[-1]),
            "end_minor": int(minor[-1]),
            "cadence_id": int(CAD_TO_ID.get(ct, 0)),
            "genre_id": int(meta["genre_id"]),
            "rich_raw": rich_raw,
            "richness": 1,
            "is_expert": bool(meta["is_expert"]),
            "bwv": meta["bwv"],
            "split": meta["split"],
        })
    return phrases


def _bwv_split(bwv: str | None, movement_id: str) -> str:
    b = (bwv or "").upper().replace(" ", "")
    if b in FORCE_VAL_BWVS:
        return "val"
    key = b if b else movement_id
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 100
    return "val" if h < 10 else "train"


def _process_one(row: dict) -> tuple[list[dict], dict]:
    """Worker: extract all harmonic phrases from one manifest movement."""
    rel = row["rel_path"]
    score_path = ROOT / rel
    fmt = row["format"]
    bwv = row.get("bwv") or ""
    mov_id = row.get("movement_id") or rel
    genre_id = GENRE_MAP.get(row.get("genre", "other"), 0)
    split = _bwv_split(bwv, mov_id)
    info = {"rel_path": rel, "status": "ok", "used_expert": False, "n_phrases": 0, "error": None}

    try:
        if fmt == "dcml_tsv":
            voices, n_steps, meter = _load_dcml_notes(score_path, row)
        else:
            ref = rel if rel.startswith("music21:") else score_path
            voices, n_steps, meter, _ = _load_music21_notes(ref, row)

        if n_steps < STEPS_PER_Q * 4 or not voices:
            info["status"] = "skip_short"
            return [], info

        unit = harmonic_unit(meter)
        bar_steps = max(unit, int(Fraction(4 * meter[0], meter[1]) * STEPS_PER_Q))
        per_bar = max(1, bar_steps // unit)

        ch_seq = None
        cad_marks = []
        used_expert = False

        exp_rel = row.get("expert_harmony_path")
        if row.get("has_expert_harmony") and exp_rel:
            exp_path = ROOT / exp_rel
            if exp_path.exists():
                if exp_path.suffix == ".tsv":
                    res = _extract_dcml_expert(exp_path, n_steps, unit)
                    if res is not None:
                        ch_seq, cad_marks = res
                        used_expert = True
                elif exp_path.suffix in (".txt", ".rntxt"):
                    res = _extract_rntxt_expert(exp_path, n_steps, unit)
                    if res is not None:
                        ch_seq, cad_marks = res
                        used_expert = True

        if ch_seq is None:
            # Score-only fallback using our proven labels.py chord + cadence detectors
            raw_ch = chords(voices, n_steps, unit, bar_steps)
            if not raw_ch:
                info["status"] = "skip_nochords"
                return [], info
            t0 = raw_ch[0]["key"][0]
            raw_cads = cadences(raw_ch, voices, unit, bar_steps, meter, t0)
            ch_seq = []
            for c in raw_ch:
                kt, km = c["key"]
                if c["root"] is None or c["qual"] is None:
                    ch_seq.append({"cid": 0, "key": (int(kt), int(km)), "r_rel": None, "qual": None, "inv": 0})
                else:
                    r_rel = (int(c["root"]) - int(kt)) % 12
                    inv = infer_inv(int(c["root"]), c["qual"], c["bass"])
                    ch_seq.append({
                        "cid": state_to_id(r_rel, c["qual"], inv),
                        "key": (int(kt), int(km)),
                        "r_rel": r_rel,
                        "qual": c["qual"],
                        "inv": inv,
                    })
            cad_marks = [(int(c["step"] // unit), c["type"]) for c in raw_cads]
            # Also detect strong-beat deceptive cadences V(7) -> vi/VI
            for u in range(1, len(ch_seq)):
                if (u * unit) % bar_steps == 0:
                    c_u, p_u = ch_seq[u], ch_seq[u - 1]
                    if (p_u["r_rel"] == 7 and p_u["qual"] in ("maj", "dom7")
                            and c_u["r_rel"] in (8, 9) and c_u["qual"] in ("maj", "min") and c_u["inv"] == 0):
                        cad_marks.append((u, "DC"))

        n_u = len(ch_seq)
        keys = [x["key"] for x in ch_seq]
        top_on, top_wk, alt_on, alt_wk = _voice_pcs_per_unit(voices, n_u, unit, keys)
        meta = {
            "genre_id": genre_id,
            "is_expert": used_expert,
            "bwv": bwv,
            "split": split,
        }
        phrases = _slice_phrases(ch_seq, cad_marks, per_bar, top_on, top_wk, alt_on, alt_wk, meta)
        info["used_expert"] = used_expert
        info["n_phrases"] = len(phrases)
        return phrases, info
    except Exception as exc:
        info["status"] = "error"
        info["error"] = f"{type(exc).__name__}: {exc}"
        return [], info


def build_dataset(manifest_path: Path = MANIFEST, out_dir: Path = OUT_DIR, workers: int = 16, limit: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]

    all_phrases: list[dict] = []
    status_cnt = Counter()
    expert_movs = 0
    errors = []

    print(f"Extracting Bach harmonic phrases from {len(rows)} movements ({workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, r) for r in rows]
        for idx, fut in enumerate(as_completed(futs), 1):
            phrases, info = fut.result()
            status_cnt[info["status"]] += 1
            if info["used_expert"]:
                expert_movs += 1
            if info["error"]:
                errors.append((info["rel_path"], info["error"]))
            all_phrases.extend(phrases)
            if idx % 200 == 0 or idx == len(rows):
                print(f"  [{idx:4d}/{len(rows)}] phrases={len(all_phrases):6d}  expert_movs={expert_movs}  errors={len(errors)}", flush=True)

    # Calibrate richness into balanced tertiles (33% diatonic / 33% standard / 33% chromatic)
    if all_phrases:
        scores = np.array([p["rich_raw"] for p in all_phrases], dtype=np.float64)
        q33, q67 = float(np.quantile(scores, 1 / 3)), float(np.quantile(scores, 2 / 3))
        for p in all_phrases:
            r = p.pop("rich_raw")
            p["richness"] = 0 if r <= q33 else (1 if r <= q67 else 2)

    # Sort deterministically for reproducibility
    all_phrases.sort(key=lambda p: (p["split"], p["bwv"], p["genre_id"], len(p["chord_ids"]), int(p["chord_ids"][0])))

    n_train = sum(1 for p in all_phrases if p["split"] == "train")
    n_val = sum(1 for p in all_phrases if p["split"] == "val")
    n_exp = sum(1 for p in all_phrases if p["is_expert"])
    total_units = sum(len(p["chord_ids"]) for p in all_phrases)

    stats = {
        "n_movements": len(rows),
        "status_counts": dict(status_cnt),
        "expert_movements_parsed": expert_movs,
        "n_phrases_total": len(all_phrases),
        "n_phrases_train": n_train,
        "n_phrases_val": n_val,
        "n_phrases_expert": n_exp,
        "total_harmonic_units": total_units,
        "mean_phrase_len": round(total_units / max(1, len(all_phrases)), 2),
        "by_genre": dict(Counter(GENRE_NAMES[p["genre_id"]] for p in all_phrases)),
        "by_cadence": dict(Counter(ID_TO_CAD[p["cadence_id"]] for p in all_phrases)),
        "by_richness": dict(Counter(p["richness"] for p in all_phrases)),
        "n_errors": len(errors),
        "sample_errors": errors[:10],
    }

    torch.save({"phrases": all_phrases, "stats": stats, "n_states": N_STATES}, out_dir / "phrases.pt")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print("\nSaved dataset:", out_dir / "phrases.pt")
    print(json.dumps(stats, indent=2))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    build_dataset(workers=args.workers, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
