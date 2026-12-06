"""Verify, normalize, link expert harmonies, deduplicate, and build the Complete Bach Corpus manifests.

Usage:
    PYTHONPATH=src python -m fugue_data.baroque.bach_curate [--jobs 16]

Outputs (never modifies any existing raw/canonical/label/model files):
- manifests/bach_complete_manifest.jsonl
- manifests/bach_complete_rejected.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import warnings
from collections import Counter, defaultdict
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
BAROQUE_RAW = ROOT / "data" / "raw" / "baroque"
BACH_RAW = ROOT / "data" / "raw" / "bach_complete"
MANIFEST_OUT = ROOT / "manifests" / "bach_complete_manifest.jsonl"
REJECTED_OUT = ROOT / "manifests" / "bach_complete_rejected.jsonl"

# Source priority order (lower = higher priority during deduplication)
SOURCE_PRIORITY: dict[str, int] = {
    "dcml-bach_en_fr_suites": 10,
    "dcml-bach_solo": 11,
    "little-organ-analyses": 12,
    "humdrum-wtc": 20,
    "art-of-fugue": 21,
    "musical-offering": 22,
    "inventions": 23,
    "musedata-brandenburg": 24,
    "kernscores-organ": 25,
    "chorales-370": 26,
    "ddmal-chorales": 27,
    "bcfb": 28,
    "hauptstimme": 30,
    "dcml-bach_chorales": 31,
    "chorale-corpus": 32,
    "bach-violin-dataset": 33,
    "music21-bach": 34,
    "pdmx-bach": 35,
    "mutopia-bach": 40,
}

# Non-authentic modern/novelty arrangement patterns to filter from community uploads
BAD_TITLE_RE = re.compile(
    r"\b(jazz|rock|metal|bluegrass|ragtime|remix|mashup|8-?bit|lo-?fi|tango|bossa|"
    r"swing|ukulele|banjo|marimba|xylophone|vibraphone|accordion|harmonica|ocarina|"
    r"kazoo|saxophone|sax\s+quartet|alto\s+sax|tenor\s+sax|baritone\s+sax|"
    r"brass\s+band|brass\s+quintet|brassquintett|woodwind\s+quintet|wind\s+quintet|"
    r"marching|concert\s+band|wind\s+band|drum\s*set|"
    r"electric\s+guitar|bass\s+guitar|trombone|tuba|euphonium|clarinet|"
    r"easy\s+piano|simplified|for\s+beginners|medley|rag\s+time|synth|"
    r"recorder\s+trio|flute\s+and\s+guitar|guitar\s+duet|solo\s+guitar|for\s+guitar|"
    r"trio\s+of\s+cellos|for\s+cello\s+and\s+piano|"
    r"transposed|sax\b|gounod|ave\s+maria)\b",
    re.I,
)

# GM programs clearly non-Baroque (electric/distortion guitars, bass guitars, saxophones,
# synth leads/pads/FX, ethnic/banjo, percussion, sound effects)
NON_BAROQUE_GM_STRICT = (
    set(range(26, 40))   # electric/jazz/distorted guitars & electric/synth basses
    | set(range(64, 68)) # saxophones
    | set(range(80, 128))# synths, ethnic (banjo=105), percussive, SFX
)
GUITAR_GM = {24, 25}     # nylon/steel acoustic guitar (allowed only for Lute BWV 995-1000, 1006a)
LUTE_BWVS = {"BWV995", "BWV996", "BWV997", "BWV998", "BWV999", "BWV1000", "BWV1006a"}

SINGLE_PART_MIDI_RE = re.compile(
    r"(^|[-_])(continuo|corno\w*|fagotto|oboe\w*|viola\w*|violino?\d*\w*|"
    r"cello\w*|solo_violin\w*|part-[a-z0-9]+|jlh-\d+|bassoon\w*|flute\w*|"
    r"trumpet\w*|horn\w*|timpani\w*|harpsichord_part)(-\d+)?\.mid$",
    re.I,
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_bwv(raw: str | None) -> tuple[str | None, str | None]:
    """Return (normalized_bwv, extracted_mvt_if_any), e.g. 'BWV 86/6' -> ('BWV86', '06')."""
    if not raw:
        return None, None
    s = raw.strip()
    # Handle BWV Anh. 114 / BWVAnh114
    m = re.search(r"bwv\.?\s*anh\.?\s*([0-9]+[a-z]?)", s, re.I)
    if m:
        num = m.group(1)
        num = re.sub(r"^0+(?=\d)", "", num)
        return f"BWVAnh{num}", None
    m = re.search(r"bwv\.?\s*0*([1-9][0-9]{0,3})([a-z])?(?:[./_-](\d+[a-z]?))?", s, re.I)
    if not m:
        return None, None
    num = m.group(1)
    suf = (m.group(2) or "").lower()
    mvt = m.group(3)
    if mvt and mvt.isdigit():
        mvt = f"{int(mvt):02d}"
    return f"BWV{num}{suf}", mvt


def bwv_number(bwv: str | None) -> int | None:
    if not bwv or bwv.startswith("BWVAnh"):
        return None
    m = re.match(r"^BWV(\d+)", bwv)
    return int(m.group(1)) if m else None


def classify_genre(
    bwv: str | None,
    title: str,
    source_name: str,
    movement_id: str,
    n_parts: int = 0,
) -> str:
    """Classify into one of the 17 canonical genres."""
    t = f"{title} {movement_id}".lower()
    n = bwv_number(bwv)

    # Source-specific deterministic rules first
    if source_name in ("chorales-370", "ddmal-chorales", "bcfb", "dcml-bach_chorales", "chorale-corpus"):
        return "chorale"
    if source_name == "music21-bach":
        return "chorale"
    if source_name in ("little-organ-analyses", "kernscores-organ"):
        return "organ"
    if source_name == "dcml-bach_en_fr_suites":
        return "keyboard_suite"
    if source_name in ("dcml-bach_solo", "bach-violin-dataset"):
        return "solo_strings_wind"
    if source_name == "inventions":
        return "keyboard_other"
    if source_name == "musedata-brandenburg":
        return "concerto"
    if source_name == "humdrum-wtc":
        return "prelude" if ("prelude" in t or re.search(r"wtc[12]p", movement_id.lower())) else "fugue"
    if source_name == "art-of-fugue":
        return "canon" if "canon" in t else "fugue"
    if source_name == "musical-offering":
        if "trio" in t:
            return "chamber_sonata"
        if "canon" in t:
            return "canon"
        return "fugue"

    # BWV-range + title rules
    if bwv and bwv.startswith("BWVAnh"):
        if any(k in t for k in ("minuet", "menuet", "march", "marsch", "polonaise", "musette", "chorale")):
            return "keyboard_other"
        return "keyboard_other"

    if n is not None:
        # Cantatas (BWV 1-224)
        if 1 <= n <= 224:
            if n == 11:  # Ascension Oratorio
                return "chorale" if "choral" in t else "mass_passion_oratorio"
            if re.search(r"\bchoral(e)?\b", t) and not any(k in t for k in ("chorus", "coro", "prelude")):
                return "chorale"
            if re.search(r"\brecit", t):
                return "cantata_recitative"
            if re.search(r"\b(aria|arioso|duet|duetto|terzett|solo)\b", t):
                return "cantata_aria"
            if re.search(r"\b(chorus|chor|coro|sinfonia|ouverture|sonata|fuga|fugue|intro|opening)\b", t):
                return "cantata_chorus"
            # Heuristic fallback for cantata movements
            return "cantata_aria" if n_parts <= 3 else "cantata_chorus"
        # Motets (BWV 225-231)
        if 225 <= n <= 231:
            return "motet"
        # Mass, Magnificat, Passions, Oratorios (BWV 232-249)
        if 232 <= n <= 249:
            if source_name != "hauptstimme" and re.search(r"\bchoral(e)?\b", t) and not any(k in t for k in ("chorus", "mass", "passion", "oratorio", "part ")):
                return "chorale"
            return "mass_passion_oratorio"
        # Four-part Chorales (BWV 250-438)
        if 250 <= n <= 438:
            return "chorale"
        # Sacred Songs / Anna Magdalena (BWV 439-524)
        if 439 <= n <= 507:
            return "other"
        if 508 <= n <= 524:
            return "keyboard_other"
        # Organ works (BWV 525-771)
        if 525 <= n <= 771:
            return "organ"
        # Inventions, Sinfonias, Four Duets (BWV 772-805)
        if 772 <= n <= 805:
            return "keyboard_other"
        # Keyboard Suites & Partitas & French Overture (BWV 806-845)
        if 806 <= n <= 845:
            return "keyboard_suite"
        # Well-Tempered Clavier (BWV 846-893)
        if 846 <= n <= 893:
            if "fug" in t:
                return "fugue"
            if "prel" in t or "präl" in t:
                return "prelude"
            return "prelude"
        # Standalone Keyboard Preludes & Fugues (BWV 894-909)
        if 894 <= n <= 909:
            if "fug" in t:
                return "fugue"
            if "prel" in t or "präl" in t:
                return "prelude"
            return "keyboard_other"
        # Toccatas (BWV 910-916), Fantasias (917-923)
        if 910 <= n <= 923:
            if "prel" in t:
                return "prelude"
            return "keyboard_other"
        # Little Preludes (BWV 924-943)
        if 924 <= n <= 943:
            return "prelude"
        # Standalone Keyboard Fugues & Fughettas (BWV 944-962)
        if 944 <= n <= 962:
            return "fugue"
        # Keyboard Sonatas, Italian Concerto, Concertos, Goldberg, etc. (BWV 963-994)
        if 963 <= n <= 994:
            return "keyboard_other"
        # Lute & Solo Strings/Wind (BWV 995-1013)
        if 995 <= n <= 1013:
            if n == 999:
                return "prelude"
            return "solo_strings_wind"
        # Chamber Sonatas (BWV 1014-1039)
        if 1014 <= n <= 1039:
            return "chamber_sonata"
        # Concertos (BWV 1041-1065)
        if 1041 <= n <= 1065:
            return "concerto"
        # Orchestral Suites (BWV 1066-1071)
        if 1066 <= n <= 1071:
            return "orchestral_suite"
        # Canons (BWV 1072-1078, 1086-1087)
        if (1072 <= n <= 1078) or n in (1086, 1087):
            return "canon"
        # Musical Offering (BWV 1079)
        if n == 1079:
            if "canon" in t:
                return "canon"
            if "trio" in t or "sonata" in t:
                return "chamber_sonata"
            return "fugue"
        # Art of Fugue (BWV 1080)
        if n == 1080:
            return "canon" if "canon" in t else "fugue"

    # Title-only fallback if BWV missing
    if "chorale" in t or "choral" in t:
        return "chorale"
    if "canon" in t:
        return "canon"
    if "fugue" in t or "fuga" in t or "ricercar" in t:
        return "fugue"
    if "prelude" in t or "präludium" in t:
        return "prelude"
    if "concerto" in t or "brandenburg" in t:
        return "concerto"
    if "cantata" in t:
        return "cantata_chorus"
    if "organ" in t:
        return "organ"
    if any(k in t for k in ("partita", "english suite", "french suite", "allemande", "courante", "sarabande", "gigue")):
        return "keyboard_suite"
    return "other"


# --------------------------------------------------------------------------- #
# Expert Harmony Annotation Index
# --------------------------------------------------------------------------- #
def build_expert_harmony_index() -> dict[str, Any]:
    """Index all expert Roman-numeral / DCML harmony files for automatic linking."""
    idx: dict[str, Any] = {
        "chorale_riem": {},      # int riemenschneider -> rel_path
        "chorale_bwv": {},       # normalized bwv (or bwv.mvt) -> rel_path
        "riem_to_bwv": {},       # int riemenschneider -> normalized bwv
        "wtc1_prelude": {},      # int 1..24 -> rel_path
        "wtc1_fugue": {},        # int 1..24 -> rel_path
        "wtc2_fugue": {},        # int 1..24 -> rel_path
        "orgelbuchlein": {},     # BWV599..BWV644 -> rel_path
        "special": {},           # (bwv, mvt_key) -> rel_path
    }
    wir = BACH_RAW / "when-in-rome" / "Corpus"

    # 1. When-in-Rome Chorales (371)
    ch_dir = wir / "Early_Choral" / "Bach,_Johann_Sebastian" / "Chorales"
    if ch_dir.exists():
        for sub in sorted(ch_dir.iterdir()):
            if not sub.is_dir():
                continue
            an = sub / "analysis.txt"
            if not an.exists():
                continue
            rel = str(an.relative_to(ROOT))
            if sub.name.isdigit():
                idx["chorale_riem"][int(sub.name)] = rel
            rj = sub / "remote.json"
            if rj.exists():
                try:
                    rm = json.loads(rj.read_text(errors="replace"))
                    bwv_raw = str(rm.get("BWV") or "")
                    b, m = normalize_bwv("BWV" + bwv_raw if bwv_raw and not bwv_raw.upper().startswith("BWV") else bwv_raw)
                    if b:
                        key = f"{b}.{m}" if m else b
                        idx["chorale_bwv"].setdefault(key, rel)
                        idx["chorale_bwv"].setdefault(b, rel)
                        if sub.name.isdigit():
                            idx["riem_to_bwv"][int(sub.name)] = b
                except Exception:  # noqa: BLE001
                    pass

    # 2. When-in-Rome WTC I
    wtc1_dir = wir / "Keyboard_Other" / "Bach,_Johann_Sebastian" / "The_Well-Tempered_Clavier_I"
    if wtc1_dir.exists():
        for sub in sorted(wtc1_dir.iterdir()):
            an = sub / "analysis.txt"
            if not an.exists():
                continue
            rel = str(an.relative_to(ROOT))
            if sub.name.isdigit():
                idx["wtc1_prelude"][int(sub.name)] = rel
            elif sub.name.endswith("_fugue") and sub.name[:2].isdigit():
                idx["wtc1_fugue"][int(sub.name[:2])] = rel

    # 3. When-in-Rome WTC II
    wtc2_dir = wir / "Keyboard_Other" / "Bach,_Johann_Sebastian" / "The_Well-Tempered_Clavier_II"
    if wtc2_dir.exists():
        for sub in sorted(wtc2_dir.iterdir()):
            an = sub / "analysis.txt"
            if not an.exists():
                continue
            rel = str(an.relative_to(ROOT))
            if sub.name.endswith("_fugue") and sub.name[:2].isdigit():
                idx["wtc2_fugue"][int(sub.name[:2])] = rel

    # 4. Special When-in-Rome analyses
    cruc = wir / "Variations_and_Grounds" / "Bach,_Johann_Sebastian" / "B_Minor_mass,_BWV232" / "Crucifixus" / "analysis.txt"
    if cruc.exists():
        idx["special"][("BWV232", "16")] = str(cruc.relative_to(ROOT))
        idx["special"][("BWV232", "crucifixus")] = str(cruc.relative_to(ROOT))
    chac = wir / "Variations_and_Grounds" / "Bach,_Johann_Sebastian" / "Partita_No2,_BWV1004" / "5_Chaconne" / "analysis.txt"
    if chac.exists():
        idx["special"][("BWV1004", "05")] = str(chac.relative_to(ROOT))
        idx["special"][("BWV1004", "chaconne")] = str(chac.relative_to(ROOT))

    # 5. Little Organ Analyses (Orgelbüchlein BWV 599-644)
    lo_dir = BACH_RAW / "little-organ-analyses" / "little-organ-book-rntxt"
    if lo_dir.exists():
        for p in sorted(lo_dir.glob("*.rntxt")):
            b, _ = normalize_bwv(p.stem)
            if b:
                # Prefer v2r1 over v2
                if b not in idx["orgelbuchlein"] or "v2r1" in p.name:
                    idx["orgelbuchlein"][b] = str(p.relative_to(ROOT))

    return idx


def lookup_expert_harmony(
    cand: dict,
    harm_idx: dict[str, Any],
) -> str | None:
    if cand.get("expert_harmony_path"):
        return cand["expert_harmony_path"]
    src = cand["source_name"]
    bwv = cand.get("bwv")
    mvt = (cand.get("movement_id") or "").lower()

    if src == "humdrum-wtc":
        m = re.match(r"wtc([12])([pf])(\d{2})", mvt)
        if m:
            book, kind, num = int(m.group(1)), m.group(2), int(m.group(3))
            if book == 1 and kind == "p":
                return harm_idx["wtc1_prelude"].get(num)
            if book == 1 and kind == "f":
                return harm_idx["wtc1_fugue"].get(num)
            if book == 2 and kind == "f":
                return harm_idx["wtc2_fugue"].get(num)

    if src == "little-organ-analyses" and bwv:
        return harm_idx["orgelbuchlein"].get(bwv)

    if src in ("chorales-370", "ddmal-chorales", "chorale-corpus", "dcml-bach_chorales", "bcfb", "music21-bach"):
        riem = cand.get("riemenschneider")
        if riem and riem in harm_idx["chorale_riem"]:
            return harm_idx["chorale_riem"][riem]
        if bwv:
            if mvt and mvt.isdigit():
                hit = harm_idx["chorale_bwv"].get(f"{bwv}.{int(mvt):02d}")
                if hit:
                    return hit
            if bwv in harm_idx["chorale_bwv"]:
                return harm_idx["chorale_bwv"][bwv]

    if bwv == "BWV232" and (mvt == "16" or "crucifix" in (cand.get("title") or "").lower() or "crucifix" in mvt):
        return harm_idx["special"].get(("BWV232", "16"))
    if bwv == "BWV1004" and ("chacon" in (cand.get("title") or "").lower() or "ciaccon" in (cand.get("title") or "").lower() or mvt == "05"):
        return harm_idx["special"].get(("BWV1004", "05"))
    return None


# --------------------------------------------------------------------------- #
# Candidate Enumeration
# --------------------------------------------------------------------------- #
def _kern_headers(path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("!!!"):
            for tag in ("COM", "OTL", "OTL@@DE", "OTL@EN", "OTL1", "OTL2", "OPR", "SCT", "PC#"):
                if line.startswith(f"!!!{tag}:") and tag not in meta:
                    meta[tag] = line.split(":", 1)[1].strip()
        elif "kern_key" not in meta:
            m = re.search(r"(?:^|\t)\*([A-Ga-g][#-]?):", line)
            if m:
                k = m.group(1)
                mode = "minor" if k[0].islower() else "major"
                meta["kern_key"] = f"{k[0].upper()}{k[1:]} {mode}"
    return meta


def enumerate_candidates() -> tuple[list[dict], list[dict]]:
    """Return (candidates_to_verify, pre_rejected_records)."""
    cands: list[dict] = []
    pre_rejected: list[dict] = []

    def add_dcml(src_name: str, base_dir: Path, lic: str, has_harm: bool) -> None:
        md_map: dict[str, dict] = {}
        md_path = base_dir / "metadata.tsv"
        if md_path.exists():
            with md_path.open(encoding="utf-8", errors="replace") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    md_map[r["piece"]] = r
        for p in sorted((base_dir / "notes").glob("*.notes.tsv")):
            stem = p.name.replace(".notes.tsv", "")
            md = md_map.get(stem, {})
            title = " ".join(x for x in (md.get("workTitle"), md.get("movementTitle")) if x).strip() or stem
            bwv, mvt_b = normalize_bwv(stem)
            if not bwv:
                bwv, mvt_b = normalize_bwv(title)
            riem = None
            if src_name == "dcml-bach_chorales":
                m_r = re.match(r"^(\d{3})\b", stem)
                if m_r:
                    riem = int(m_r.group(1))
                mvt = f"chorale_{riem:03d}" if riem else stem
            else:
                m_mvt = re.sub(r"^BWV\d+[a-z]?[_-]?", "", stem, flags=re.I)
                mvt = m_mvt or mvt_b or stem
            hpath = base_dir / "harmonies" / f"{stem}.harmonies.tsv"
            cands.append({
                "source_name": src_name,
                "path": str(p),
                "rel_path": str(p.relative_to(ROOT)),
                "format": "dcml_tsv",
                "bwv": bwv,
                "movement_id": mvt,
                "title": title,
                "license": lic,
                "riemenschneider": riem,
                "expert_harmony_path": str(hpath.relative_to(ROOT)) if (has_harm and hpath.exists()) else None,
                "dcml_meta": md,
            })

    # 1. Existing DCML Bach (with expert harmonies)
    add_dcml("dcml-bach_en_fr_suites", BAROQUE_RAW / "dcml-bach_en_fr_suites", "CC BY-NC-SA 4.0", True)
    add_dcml("dcml-bach_solo", BAROQUE_RAW / "dcml-bach_solo", "CC BY-NC-SA 4.0", True)

    # 2. Little Organ Analyses (Orgelbüchlein MusicXML + RomanText)
    lo_dir = BACH_RAW / "little-organ-analyses"
    for p in sorted((lo_dir / "little-organ-book-mxl").glob("*.musicxml")):
        bwv, _ = normalize_bwv(p.stem)
        cands.append({
            "source_name": "little-organ-analyses",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "musicxml",
            "bwv": bwv,
            "movement_id": "01",
            "title": f"Orgelbüchlein {bwv or p.stem}",
            "license": "CC BY-NC 3.0",
        })

    # 3. Humdrum WTC (all 48 Preludes + 48 Fugues)
    wtc_dir = BACH_RAW / "humdrum-wtc" / "kern"
    for p in sorted(wtc_dir.glob("*.krn")):
        hdr = _kern_headers(p)
        m = re.match(r"wtc([12])([pf])(\d{2})", p.stem.lower())
        bwv = None
        if m:
            book, kind, num = int(m.group(1)), m.group(2), int(m.group(3))
            bwv = f"BWV{(845 if book == 1 else 869) + num}"
            kind_lbl = "Prelude" if kind == "p" else "Fugue"
            title = hdr.get("OTL") or f"WTC Book {book} {kind_lbl} No. {num} ({bwv})"
        else:
            bwv, _ = normalize_bwv(hdr.get("SCT"))
            title = hdr.get("OTL") or p.stem
        cands.append({
            "source_name": "humdrum-wtc",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": p.stem.lower(),
            "title": title,
            "license": "Public domain musical text (CCARH/KernScores academic corpus)",
        })

    # 4. Existing Art of Fugue, Musical Offering, Inventions, Organ Fugues, Chorales-370
    for p in sorted((BAROQUE_RAW / "art-of-fugue" / "kern").glob("*.krn")):
        hdr = _kern_headers(p)
        title = hdr.get("OTL1") or hdr.get("OTL2") or hdr.get("OTL") or p.stem
        if title.startswith("@{"):
            title = hdr.get("OTL2") or hdr.get("OTL1") or p.stem
        cands.append({
            "source_name": "art-of-fugue",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": "BWV1080",
            "movement_id": p.stem,
            "title": title,
            "license": "Public domain musical text",
        })

    for p in sorted((BAROQUE_RAW / "musical-offering" / "kern").glob("*.krn")):
        hdr = _kern_headers(p)
        cands.append({
            "source_name": "musical-offering",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": "BWV1079",
            "movement_id": p.stem,
            "title": hdr.get("OTL") or p.stem,
            "license": "Public domain musical text",
        })

    for p in sorted((BAROQUE_RAW / "inventions" / "kern").glob("*.krn")):
        hdr = _kern_headers(p)
        m = re.match(r"(inven|sinfo)(\d{2})", p.stem.lower())
        bwv = None
        if m:
            num = int(m.group(2))
            bwv = f"BWV{(771 if m.group(1) == 'inven' else 786) + num}"
        cands.append({
            "source_name": "inventions",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": p.stem,
            "title": hdr.get("OTL") or p.stem,
            "license": "Public domain musical text",
        })

    for p in sorted((BACH_RAW / "musedata-brandenburg" / "kern").glob("*.krn")):
        hdr = _kern_headers(p)
        m = re.match(r"bwv(\d+)([a-z])", p.stem.lower())
        bwv = f"BWV{m.group(1)}" if m else None
        mvt = f"{ord(m.group(2)) - ord('a') + 1:02d}" if m else p.stem
        cands.append({
            "source_name": "musedata-brandenburg",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": mvt,
            "title": hdr.get("OTL") or f"Brandenburg Concerto {bwv} mvt {mvt}",
            "license": "CCARH MuseData (academic research only; no redistribution)",
        })

    for p in sorted((BAROQUE_RAW / "kernscores-organ" / "kernfiles").glob("bwv*.krn")):
        hdr = _kern_headers(p)
        bwv, _ = normalize_bwv(p.stem)
        cands.append({
            "source_name": "kernscores-organ",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": "fugue" if "fuga" in (hdr.get("OTL") or "").lower() else p.stem,
            "title": f"{bwv} {hdr.get('OTL') or ''}".strip(),
            "license": "Public domain musical text",
        })

    for p in sorted((BAROQUE_RAW / "chorales-370" / "kern").glob("*.krn")):
        hdr = _kern_headers(p)
        bwv, mvt_b = normalize_bwv(hdr.get("SCT"))
        if not bwv:
            bwv, mvt_b = normalize_bwv(hdr.get("OPR"))
        m_r = re.search(r"chor(\d+)", p.stem)
        riem = int(m_r.group(1)) if m_r else (int(hdr["PC#"]) if hdr.get("PC#", "").isdigit() else None)
        title = hdr.get("OTL@@DE") or hdr.get("OTL") or p.stem
        cands.append({
            "source_name": "chorales-370",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": mvt_b or (f"riem_{riem:03d}" if riem else p.stem),
            "title": title,
            "license": "CCARH / C. S. Sapp (2009)",
            "riemenschneider": riem,
        })

    for p in sorted((BACH_RAW / "ddmal-chorales" / "kernData").glob("Chorales_Bach_*.krn")):
        hdr = _kern_headers(p)
        bwv, mvt_b = normalize_bwv(hdr.get("SCT"))
        if not bwv:
            bwv, mvt_b = normalize_bwv(hdr.get("OPR"))
        m_r = re.search(r"(\d+)$", p.stem)
        riem = int(m_r.group(1)) if m_r else None
        title = hdr.get("OTL@@DE") or hdr.get("OTL") or p.stem
        cands.append({
            "source_name": "ddmal-chorales",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": mvt_b or (f"riem_{riem:03d}" if riem else p.stem),
            "title": title,
            "license": "GPL-3.0",
            "riemenschneider": riem,
        })

    for p in sorted((BACH_RAW / "bcfb" / "FB_source" / "translated_kern").glob("*.krn")):
        bwv, mvt_b = normalize_bwv(p.stem.replace("_", " "))
        cands.append({
            "source_name": "bcfb",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "kern",
            "bwv": bwv,
            "movement_id": mvt_b or p.stem,
            "title": p.stem,
            "license": "CC BY 4.0",
        })

    # 5. Hauptstimme full-score .mxl (exclude *_melody.mxl)
    hs_root = BACH_RAW / "hauptstimme" / "data" / "Bach,_Johann_Sebastian"
    for p in sorted(hs_root.rglob("*.mxl")):
        if p.name.endswith("_melody.mxl"):
            continue
        bwv, _ = normalize_bwv(p.stem.replace(".", " "))
        mvt_dir = p.parent.name
        cands.append({
            "source_name": "hauptstimme",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "mxl",
            "bwv": bwv,
            "movement_id": mvt_dir,
            "title": f"{p.parent.parent.name.replace('_', ' ')} No. {mvt_dir}",
            "license": "MIT",
        })

    # 6. DCML Bach Chorales (CC0-1.0)
    add_dcml("dcml-bach_chorales", BACH_RAW / "dcml-bach_chorales", "CC0-1.0", False)

    # 7. Chorale-Corpus (.mxl + metadata.json)
    cc_root = BACH_RAW / "chorale-corpus" / "Bach,_Johann_Sebastian" / "Chorales"
    for p in sorted(cc_root.glob("*/short_score.mxl")):
        riem = int(p.parent.name) if p.parent.name.isdigit() else None
        md_p = p.parent / "metadata.json"
        bwv, mvt_b, title = None, None, f"Chorale {p.parent.name}"
        if md_p.exists():
            try:
                md = json.loads(md_p.read_text(errors="replace"))
                bwv_raw = str(md.get("BWV") or md.get("bwv") or "")
                bwv, mvt_b = normalize_bwv("BWV" + bwv_raw if bwv_raw and not bwv_raw.upper().startswith("BWV") else bwv_raw)
                title = md.get("title") or md.get("Title") or title
            except Exception:  # noqa: BLE001
                pass
        cands.append({
            "source_name": "chorale-corpus",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "mxl",
            "bwv": bwv,
            "movement_id": mvt_b or (f"riem_{riem:03d}" if riem else p.parent.name),
            "title": title,
            "license": "CC0-1.0 / Public Domain",
            "riemenschneider": riem,
        })

    # 8. Bach Violin Dataset (.mxl) — skip combined whole-sonata files (bwv1001.mxl etc.)
    bv_root = BACH_RAW / "bach-violin-dataset"
    for p in sorted(bv_root.rglob("*.mxl")):
        if re.fullmatch(r"bwv\d+", p.stem, re.I):
            pre_rejected.append({
                "source_name": "bach-violin-dataset",
                "rel_path": str(p.relative_to(ROOT)),
                "bwv": normalize_bwv(p.stem)[0],
                "title": p.stem,
                "reason": "combined_multi_movement_duplicate",
            })
            continue
        bwv, _ = normalize_bwv(p.parent.name + " " + p.stem)
        cands.append({
            "source_name": "bach-violin-dataset",
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "format": "mxl",
            "bwv": bwv,
            "movement_id": p.stem,
            "title": p.stem,
            "license": "Public Domain",
        })

    # 9. Bundled music21.corpus Bach scores (.mxl / .xml / .krn)
    import music21
    for mp in sorted(music21.corpus.getComposer("bach")):
        mp = Path(mp)
        if mp.suffix.lower() not in (".mxl", ".xml", ".krn"):
            continue
        bwv, mvt_b = normalize_bwv(mp.stem)
        cands.append({
            "source_name": "music21-bach",
            "path": str(mp),
            "rel_path": f"music21:bach/{mp.name}",
            "format": mp.suffix.lower().lstrip("."),
            "bwv": bwv,
            "movement_id": mvt_b or mp.stem,
            "title": mp.stem,
            "license": "Public Domain / CCARH (bundled with music21)",
        })

    # 10. PDMX Bach MusicXML (.mxl)
    pdmx_dir = BACH_RAW / "pdmx-bach"
    meta_file = pdmx_dir / "bach_metadata.jsonl"
    if meta_file.exists():
        for line in meta_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            p = pdmx_dir / r["mxl_rel"]
            if not p.exists():
                continue
            title = (r.get("title") or r.get("song_name") or p.stem).strip()
            sub = (r.get("subtitle") or "").strip()
            full_t = f"{title} {sub}".strip()
            bwv, mvt_b = normalize_bwv(full_t)
            if not bwv:
                bwv, mvt_b = normalize_bwv(r.get("song_name"))
            # Check non-authentic arrangement & BWV verification filters
            bad_reason = None
            if not bwv:
                bad_reason = "unverified_no_bwv_pdmx"
            elif BAD_TITLE_RE.search(f"{full_t} {r.get('tags') or ''}"):
                bad_reason = "non_authentic_arrangement_title"
            else:
                tr_str = (r.get("tracks") or "").strip()
                if tr_str and tr_str != "N/A":
                    try:
                        progs = {int(x) for x in tr_str.split("-") if x.isdigit()}
                        if progs & NON_BAROQUE_GM_STRICT:
                            bad_reason = f"non_authentic_arrangement_gm:{sorted(progs & NON_BAROQUE_GM_STRICT)}"
                        elif (progs & GUITAR_GM) and bwv not in LUTE_BWVS:
                            bad_reason = "non_authentic_arrangement_guitar"
                    except ValueError:
                        pass
            if bad_reason:
                pre_rejected.append({
                    "source_name": "pdmx-bach",
                    "rel_path": str(p.relative_to(ROOT)),
                    "bwv": bwv,
                    "title": title,
                    "reason": bad_reason,
                })
                continue
            # Sort key: prefer higher rating and deduplicated/best_path rows first
            cands.append({
                "source_name": "pdmx-bach",
                "path": str(p),
                "rel_path": str(p.relative_to(ROOT)),
                "format": "mxl",
                "bwv": bwv,
                "movement_id": mvt_b or p.stem[:12],
                "title": full_t[:140],
                "license": r.get("license") or "CC0-1.0 / Public Domain",
                "pdmx_rank": (
                    0 if r.get("subset:deduplicated") == "True" else 1,
                    0 if r.get("is_best_path") == "True" else 1,
                    -float(r.get("rating") or 0.0),
                ),
            })

    # 11. MutopiaProject Bach quantized MIDIs
    mut_dir = BACH_RAW / "mutopia-bach"
    mut_idx_p = mut_dir / "mutopia_index.json"
    if mut_idx_p.exists():
        for rec in json.loads(mut_idx_p.read_text(encoding="utf-8", errors="replace")):
            bwv, _ = normalize_bwv(rec.get("bwv"))
            for_inst = (rec.get("for") or "").strip()
            title = (rec.get("title") or rec.get("piece") or "").strip()
            piece_name = (rec.get("piece") or "").strip()
            lic = rec.get("licence") or "Public Domain / CC"
            midis = rec.get("midis") or []
            # Check if folder has explicit full-score MIDIs (score.mid / score-1.mid / *-score.mid)
            has_score_mid = any(
                re.search(r"(^|[-_/])score(-\d+)?\.mid$", m, re.I) for m in midis
            )
            # Check authentic instrumentation filter
            bad_inst = bool(
                BAD_TITLE_RE.search(f"{title} {piece_name} {for_inst}")
                or (re.search(r"\bguitar\b", for_inst, re.I) and bwv not in LUTE_BWVS)
                or ("part-violin-solo" in piece_name.lower())
                or (bwv == "BWV582" and "quartet" in for_inst.lower())
            )
            for mrel in sorted(set(midis)):
                p = mut_dir / mrel
                if not p.exists():
                    continue
                if bad_inst:
                    pre_rejected.append({
                        "source_name": "mutopia-bach",
                        "rel_path": str(p.relative_to(ROOT)),
                        "bwv": bwv,
                        "title": title,
                        "reason": f"non_authentic_arrangement:{for_inst or piece_name}",
                    })
                    continue
                if has_score_mid and not re.search(r"(^|[-_/])score(-\d+)?\.mid$", p.name, re.I):
                    pre_rejected.append({
                        "source_name": "mutopia-bach",
                        "rel_path": str(p.relative_to(ROOT)),
                        "bwv": bwv,
                        "title": title,
                        "reason": "single_part_extract",
                    })
                    continue
                if SINGLE_PART_MIDI_RE.search(p.name):
                    pre_rejected.append({
                        "source_name": "mutopia-bach",
                        "rel_path": str(p.relative_to(ROOT)),
                        "bwv": bwv,
                        "title": title,
                        "reason": "single_part_extract",
                    })
                    continue
                cands.append({
                    "source_name": "mutopia-bach",
                    "path": str(p),
                    "rel_path": str(p.relative_to(ROOT)),
                    "format": "midi",
                    "bwv": bwv,
                    "movement_id": f"{piece_name}_{p.stem}" if p.stem != piece_name else p.stem,
                    "title": f"{title} ({p.stem})" if len(midis) > 1 else title,
                    "license": lic,
                })

    return cands, pre_rejected


# --------------------------------------------------------------------------- #
# Parsing, Verification & Polyphonic Content Hashing (Worker Function)
# --------------------------------------------------------------------------- #
def _quantize_12(q: float) -> int:
    return int(round(q * 12.0))


def _polyphonic_content_hash(events: list[tuple[float, int]]) -> str | None:
    """Order-invariant polyphonic slice hash over the first 48 distinct onset slices.

    Each slice records (delta_12th_beat, top_pitch_class, bass_pitch_class, voice_count_bucket).
    Preserves exact vertical orientation so mirror fugues (rectus vs inversus) NEVER collide,
    while catching cross-format duplicates (kern vs mxl vs dcml vs midi).
    """
    if not events:
        return None
    by_onset: dict[int, set[int]] = defaultdict(set)
    for onset_q, midi in events:
        by_onset[_quantize_12(onset_q)].add(midi)
    onsets = sorted(by_onset.keys())
    if len(onsets) < 8:
        return None
    t0 = onsets[0]
    slices = []
    for t in onsets[:48]:
        ps = sorted(by_onset[t])
        slices.append((t - t0, ps[-1] % 12, ps[0] % 12))
    return hashlib.sha1(repr(slices).encode()).hexdigest()[:20]


def _midi_quantization_check(path: Path) -> tuple[bool, float, int]:
    """Inspect raw MIDI tick onsets BEFORE music21 auto-quantization.

    Returns (is_quantized, off_grid_ratio, raw_note_count).
    Rejects rubato MIDIs with >15% of onsets >0.03 beats off the standard 16th/triplet/32nd grid.
    """
    import music21

    mf = music21.midi.MidiFile()
    mf.open(str(path))
    mf.read()
    mf.close()
    tpq = mf.ticksPerQuarterNote or 480
    if tpq <= 0:
        return False, 1.0, 0
    onsets: list[float] = []
    for tr in mf.tracks:
        t = 0
        for ev in tr.events:
            if ev.isDeltaTime():
                t += ev.time
            elif ev.type == music21.midi.ChannelVoiceMessages.NOTE_ON and ev.velocity and ev.velocity > 0:
                onsets.append(t / tpq)
    if not onsets:
        return False, 1.0, 0
    off = 0
    for b in onsets:
        d16 = abs(b * 4.0 - round(b * 4.0)) / 4.0
        d16t = abs(b * 6.0 - round(b * 6.0)) / 6.0
        d32 = abs(b * 8.0 - round(b * 8.0)) / 8.0
        if min(d16, d16t, d32) > 0.03:
            off += 1
    ratio = off / len(onsets)
    return ratio <= 0.15, ratio, len(onsets)


def _format_key(ks_or_key) -> str:
    if ks_or_key is None:
        return "unknown"
    name = getattr(ks_or_key, "name", None)
    if name:
        return str(name)
    try:
        return str(ks_or_key.asKey().name)
    except Exception:  # noqa: BLE001
        return "unknown"


def _verify_dcml(cand: dict) -> dict:
    path = Path(cand["path"])
    md = cand.get("dcml_meta") or {}
    events: list[tuple[float, int]] = []
    staves: set[tuple[int, int]] = set()
    measures: set[str] = set()
    with path.open(encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            qb = r.get("quarterbeats")
            midi_s = r.get("midi")
            if not qb or not midi_s:
                continue
            try:
                onset = float(Fraction(qb)) if "/" in qb else float(qb)
                midi = int(float(midi_s))
            except ValueError:
                continue
            events.append((onset, midi))
            staves.add((int(r.get("staff") or 1), int(r.get("voice") or 1)))
            if r.get("mc"):
                measures.add(r["mc"])
    # Verify companion harmonies TSV if present
    hrel = cand.get("expert_harmony_path")
    if hrel:
        hp = ROOT / hrel
        if not hp.exists() or hp.stat().st_size == 0:
            return {"ok": False, "reason": "missing_or_empty_harmony_tsv"}
        with hp.open(encoding="utf-8", errors="replace") as fh:
            hrows = sum(1 for _ in csv.DictReader(fh, delimiter="\t"))
        if hrows < 2:
            return {"ok": False, "reason": "empty_harmony_tsv"}

    n_notes = len(events)
    n_measures = int(md.get("last_mn") or 0) or len(measures)
    if n_measures < 4:
        return {"ok": False, "reason": f"too_few_measures:{n_measures}"}
    if n_notes < 16:
        return {"ok": False, "reason": f"too_few_notes:{n_notes}"}

    ts_raw = md.get("TimeSig") or ""
    ts_list = sorted(set(re.findall(r"\d+/\d+", ts_raw))) or ["4/4"]
    ak = (md.get("annotated_key") or "").strip()
    if ak:
        mode = "minor" if ak[0].islower() else "major"
        tonic = ak[0].upper() + ak[1:].replace("b", "-")
        initial_key = f"{tonic} {mode}"
    else:
        ks_m = re.search(r"-?\d+", md.get("KeySig") or "0")
        fifths = int(ks_m.group(0)) if ks_m else 0
        import music21
        initial_key = music21.key.KeySignature(fifths).asKey().name

    return {
        "ok": True,
        "n_parts": len(staves) or 1,
        "n_measures": n_measures,
        "n_notes": n_notes,
        "time_signatures": ts_list,
        "initial_key": initial_key,
        "is_quantized": True,
        "content_hash": _polyphonic_content_hash(events),
        "sha256": file_sha256(path),
    }


def _verify_music21(cand: dict) -> dict:
    import music21

    warnings.filterwarnings("ignore")
    path = Path(cand["path"])
    fmt = cand["format"]

    is_quantized = True
    if fmt == "midi":
        try:
            q_ok, off_ratio, raw_notes = _midi_quantization_check(path)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"parse_failed_midi_raw:{type(exc).__name__}:{str(exc)[:120]}"}
        if raw_notes < 16:
            return {"ok": False, "reason": f"too_few_notes:{raw_notes}"}
        if not q_ok:
            return {"ok": False, "reason": f"unquantized_rubato_midi:off_grid={off_ratio:.3f}"}

    try:
        score = music21.converter.parse(str(path), forceSource=True)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"parse_failed:{type(exc).__name__}:{str(exc)[:140]}"}

    if isinstance(score, music21.stream.Opus):
        # Some files wrap multiple scores in an Opus; pick first non-empty score
        scores = list(score.scores)
        if not scores:
            return {"ok": False, "reason": "empty_opus"}
        score = scores[0]

    # Concert pitch normalization for transposing scores
    try:
        parts_list = list(score.parts) if hasattr(score, "parts") else [score]
        needs_transpose = False
        for pt in parts_list:
            inst = pt.getInstrument(returnDefault=False)
            if inst is not None and getattr(inst, "transposition", None) is not None:
                needs_transpose = True
                break
        if needs_transpose and hasattr(score, "toSoundingPitch"):
            score = score.toSoundingPitch(inPlace=False)
            parts_list = list(score.parts) if hasattr(score, "parts") else [score]
    except Exception:  # noqa: BLE001
        parts_list = list(score.parts) if hasattr(score, "parts") else [score]

    n_parts = len(parts_list)
    if n_parts < 1:
        return {"ok": False, "reason": "no_parts"}

    # Measure count (handle Humdrum spine-splits and MIDI streams cleanly)
    n_measures = 0
    for pt in parts_list:
        ms = len(pt.getElementsByClass("Measure"))
        if ms > n_measures:
            n_measures = ms
    if fmt == "kern":
        # Humdrum spine splits (*^) can collapse music21 Measure objects into 1 container
        bar_nums = set()
        bar_lines = 0
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("=") and not line.startswith("=="):
                bar_lines += 1
                m_bn = re.match(r"^=(\d+)", line)
                if m_bn:
                    bar_nums.add(int(m_bn.group(1)))
        kern_bars = max(len(bar_nums), bar_lines)
        if kern_bars > n_measures:
            n_measures = kern_bars
    if n_measures < 4:
        # Fallback for MIDI or unmeasured streams: estimate from total quarterLength & TS
        try:
            ql = float(score.highestTime)
            ts0 = score.recurse().getElementsByClass("TimeSignature").first()
            bar_q = float(ts0.barDuration.quarterLength) if ts0 else 4.0
            est = int(round(ql / max(bar_q, 0.5)))
            if est > n_measures:
                n_measures = est
        except Exception:  # noqa: BLE001
            pass

    if n_measures < 4:
        return {"ok": False, "reason": f"too_few_measures:{n_measures}"}

    # Collect sounding note events (and tie-start / untied attacks for content hash)
    events: list[tuple[float, int]] = []
    total_notes = 0
    for pt in parts_list:
        flat = pt.flatten()
        for el in flat.notes:
            onset = float(el.offset)
            if el.isNote:
                total_notes += 1
                if el.tie is None or el.tie.type == "start":
                    events.append((onset, int(el.pitch.midi)))
            elif el.isChord:
                for p in el.pitches:
                    total_notes += 1
                    if el.tie is None or el.tie.type == "start":
                        events.append((onset, int(p.midi)))

    if total_notes < 16:
        return {"ok": False, "reason": f"too_few_notes:{total_notes}"}

    # Time signatures
    ts_seen: list[str] = []
    for ts in score.recurse().getElementsByClass("TimeSignature"):
        rs = ts.ratioString
        if rs not in ts_seen:
            ts_seen.append(rs)
    if not ts_seen:
        ts_seen = ["4/4"]

    # Initial key: prefer explicit Key -> Humdrum tandem *key: -> fast KeySignature/analyze
    initial_key = "unknown"
    if fmt == "kern":
        kh = _kern_headers(path).get("kern_key")
        if kh:
            initial_key = kh
    if initial_key == "unknown":
        k_el = score.recurse().getElementsByClass("Key").first()
        if k_el is not None:
            initial_key = _format_key(k_el)
        else:
            ks_el = score.recurse().getElementsByClass("KeySignature").first()
            try:
                # Analyze first 12 measures for fast accurate major/minor disambiguation
                excerpt = score.measures(0, 12) if n_measures > 12 else score
                initial_key = _format_key(excerpt.analyze("key"))
            except Exception:  # noqa: BLE001
                initial_key = _format_key(ks_el) if ks_el is not None else "unknown"

    # Also grab metadata title if cand title is generic
    meta_title = None
    if getattr(score, "metadata", None) is not None:
        meta_title = score.metadata.title or score.metadata.movementName

    return {
        "ok": True,
        "n_parts": n_parts,
        "n_measures": n_measures,
        "n_notes": total_notes,
        "time_signatures": ts_seen,
        "initial_key": initial_key,
        "is_quantized": is_quantized,
        "content_hash": _polyphonic_content_hash(events),
        "sha256": file_sha256(path),
        "meta_title": meta_title,
    }


def verify_one(cand: dict) -> tuple[dict, dict]:
    try:
        if cand["format"] == "dcml_tsv":
            res = _verify_dcml(cand)
        else:
            res = _verify_music21(cand)
    except Exception as exc:  # noqa: BLE001
        res = {"ok": False, "reason": f"unexpected_error:{type(exc).__name__}:{str(exc)[:140]}"}
    # Drop bulky dcml_meta before returning across multiprocessing pipe
    slim = {k: v for k, v in cand.items() if k != "dcml_meta"}
    return slim, res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify & deduplicate the Complete J.S. Bach Symbolic Corpus.")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 8))
    args = ap.parse_args(argv)

    harm_idx = build_expert_harmony_index()
    cands, pre_rejected = enumerate_candidates()
    print(f"Enumerated {len(cands)} candidate scores ({len(pre_rejected)} pre-filtered arrangements/part-extracts)")

    # Link expert harmonies & fill missing chorale BWVs from Riemenschneider map
    for c in cands:
        if not c.get("bwv") and c.get("riemenschneider") in harm_idx["riem_to_bwv"]:
            c["bwv"] = harm_idx["riem_to_bwv"][c["riemenschneider"]]
        hp = lookup_expert_harmony(c, harm_idx)
        if hp:
            c["expert_harmony_path"] = hp

    # Sort strictly by priority tier (keeping expert-harmony candidates first within same source!)
    def sort_key(c: dict):
        base_prio = SOURCE_PRIORITY.get(c["source_name"], 50)
        harm_bonus = 0 if c.get("expert_harmony_path") else 1
        pdmx_rank = c.get("pdmx_rank", (0, 0, 0.0))
        return (base_prio, harm_bonus, pdmx_rank, c["rel_path"])

    cands.sort(key=sort_key)

    print(f"Running verification across {args.jobs} worker processes...")
    with Pool(args.jobs) as pool:
        results = pool.map(verify_one, cands, chunksize=8)

    # Complete works already 100% covered by a single curated primary source
    COMPLETE_WORK_PRIMARY: dict[str, set[str]] = {
        **{f"BWV{n}": {"dcml-bach_en_fr_suites"} for n in range(806, 818)},
        **{f"BWV{n}": {"dcml-bach_solo"} for n in (1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013)},
        **{f"BWV{n}": {"little-organ-analyses"} for n in range(599, 645)},
        **{f"BWV{n}": {"humdrum-wtc"} for n in range(846, 894)},
        **{f"BWV{n}": {"inventions"} for n in range(772, 802)},
        **{f"BWV{n}": {"musedata-brandenburg"} for n in range(1046, 1052)},
        "BWV232": {"hauptstimme"},
    }

    # Deduplication: content_hash + (normalized bwv, movement_keys) + complete-work guard
    kept: list[dict] = []
    rejected: list[dict] = list(pre_rejected)
    seen_hash: dict[str, int] = {}         # content_hash -> index in kept
    seen_keys: dict[tuple[str, str], int] = {}  # dedup_key -> index in kept
    primary_by_bwv: dict[str, int] = {}    # bwv -> first kept index from primary source

    def _dedup_keys(c: dict, bwv: str | None, genre: str, title: str) -> list[tuple[str, str]]:
        keys: list[tuple[str, str]] = []
        mvt = (c.get("movement_id") or "").lower().strip()
        src = c["source_name"]
        n = bwv_number(bwv)

        # 1. Chorales: dedup by Riemenschneider AND (BWV, mvt_num)
        if genre == "chorale":
            if c.get("riemenschneider"):
                keys.append(("chorale_riem", f"{c['riemenschneider']:03d}"))
            if bwv:
                if n is not None and 250 <= n <= 438:
                    keys.append((bwv, "chorale"))
                else:
                    m_num = re.match(r"^0*(\d+)", mvt)
                    if m_num:
                        keys.append((bwv, f"chorale_mvt_{int(m_num.group(1)):02d}"))
            return keys

        if not bwv:
            return keys

        # 2. Solo violin partial works BWV 1004, 1005, 1006: normalize movement number (1..7)
        if bwv in ("BWV1004", "BWV1005", "BWV1006"):
            m_m = (
                re.search(r"(?:^|[_-])0*([1-7])(?:[_-]|$)", mvt)
                or re.search(r"mov0*([1-7])", mvt)
                or re.search(r"[_-]0*([1-7])$", mvt)
            )
            if m_m:
                keys.append((bwv, f"solo_mvt_{int(m_m.group(1)):02d}"))
            elif "chacon" in title.lower() or "ciaccon" in title.lower():
                keys.append((bwv, "solo_mvt_05"))
            return keys

        # 3. Goldberg Variations BWV 988: normalize aria / var_01..var_30
        if bwv == "BWV988":
            tl = f"{mvt} {title}".lower()
            m_v = re.search(r"(?:var(?:iation)?\.?\s*|v)0*([1-9]|[12]\d|30)\b", tl)
            if m_v:
                keys.append((bwv, f"var_{int(m_v.group(1)):02d}"))
            elif "aria" in tl:
                keys.append((bwv, "aria"))
            return keys

        # 4. Art of Fugue BWV 1080
        if bwv == "BWV1080":
            if src == "art-of-fugue":
                keys.append((bwv, mvt))
            elif "xvii" in f"{mvt} {title}".lower():
                side = "inversus" if "invers" in f"{mvt} {title}".lower() else "rectus"
                keys.append((bwv, f"contrapunctus_17_{side}"))
            else:
                keys.append((bwv, "covered_by_art_of_fugue"))
            return keys

        # 5. Single-movement organ chorale preludes (BWV 645-771) and standalone fugues/preludes
        if n is not None and (645 <= n <= 771 or 924 <= n <= 962):
            keys.append((bwv, "single"))
        elif n == 582:
            keys.append((bwv, "passacaglia"))
        elif src == "kernscores-organ":
            keys.append((bwv, "organ_fugue"))
        return keys

    for cand, res in results:
        if not res.get("ok"):
            rejected.append({
                "source_name": cand["source_name"],
                "rel_path": cand["rel_path"],
                "bwv": cand.get("bwv"),
                "title": cand.get("title"),
                "reason": res.get("reason", "unknown_failure"),
            })
            continue

        title = cand.get("title") or res.get("meta_title") or Path(cand["rel_path"]).stem
        bwv = cand.get("bwv")
        if not bwv and res.get("meta_title"):
            bwv, _ = normalize_bwv(res["meta_title"])
        genre = classify_genre(bwv, title, cand["source_name"], cand.get("movement_id") or "", res["n_parts"])
        chash = res.get("content_hash")
        dkeys = _dedup_keys(cand, bwv, genre, title)

        dup_idx = None
        dup_reason = None

        # Complete-work guard: if BWV is 100% covered by a higher-tier curated source, reject lower-tier copies
        if bwv and bwv in COMPLETE_WORK_PRIMARY and cand["source_name"] not in COMPLETE_WORK_PRIMARY[bwv]:
            if bwv in primary_by_bwv:
                dup_idx = primary_by_bwv[bwv]
                dup_reason = "duplicate_bwv_movement"
        if dup_idx is None and bwv == "BWV1080" and cand["source_name"] != "art-of-fugue":
            if "xvii" not in f"{cand.get('movement_id','')} {title}".lower() and bwv in primary_by_bwv:
                dup_idx = primary_by_bwv[bwv]
                dup_reason = "duplicate_bwv_movement"

        if dup_idx is None and chash and chash in seen_hash:
            dup_idx = seen_hash[chash]
            dup_reason = "duplicate_content_hash"
        if dup_idx is None:
            for dk in dkeys:
                if dk in seen_keys:
                    dup_idx = seen_keys[dk]
                    dup_reason = "duplicate_bwv_movement"
                    break

        if dup_idx is not None:
            # Preserve expert harmony link on the kept primary if primary lacked one
            primary = kept[dup_idx]
            if not primary["has_expert_harmony"] and cand.get("expert_harmony_path") and dup_reason != "duplicate_complete_work":
                if not (bwv in COMPLETE_WORK_PRIMARY and cand["source_name"] not in COMPLETE_WORK_PRIMARY[bwv]):
                    primary["has_expert_harmony"] = True
                    primary["expert_harmony_path"] = cand["expert_harmony_path"]
            rejected.append({
                "source_name": cand["source_name"],
                "rel_path": cand["rel_path"],
                "bwv": bwv,
                "title": title,
                "reason": dup_reason,
                "dup_of": primary["rel_path"],
            })
            continue

        row = {
            "bwv": bwv,
            "movement_id": cand.get("movement_id") or "01",
            "title": title,
            "genre": genre,
            "source_name": cand["source_name"],
            "rel_path": cand["rel_path"],
            "format": cand["format"],
            "has_expert_harmony": bool(cand.get("expert_harmony_path")),
            "expert_harmony_path": cand.get("expert_harmony_path"),
            "n_parts": res["n_parts"],
            "n_measures": res["n_measures"],
            "n_notes": res["n_notes"],
            "time_signatures": res["time_signatures"],
            "initial_key": res["initial_key"],
            "is_quantized": res["is_quantized"],
            "sha256": res["sha256"],
            "license": cand.get("license"),
            "content_hash": chash,
        }
        idx_new = len(kept)
        kept.append(row)
        if chash:
            seen_hash[chash] = idx_new
        for dk in dkeys:
            seen_keys[dk] = idx_new
        if bwv and bwv not in primary_by_bwv:
            primary_by_bwv[bwv] = idx_new

    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in kept), encoding="utf-8")
    REJECTED_OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rejected), encoding="utf-8")

    # Summary printout
    print(f"\n=== CURATION COMPLETE ===")
    print(f"Manifest kept:  {len(kept)}")
    print(f"Rejected total: {len(rejected)}")
    print(f"Unique BWVs:    {len({r['bwv'] for r in kept if r['bwv']})}")
    print(f"Total measures: {sum(r['n_measures'] for r in kept):,}")
    print(f"Expert harmony: {sum(1 for r in kept if r['has_expert_harmony'])}")
    print("\nBy source:")
    for src, cnt in Counter(r["source_name"] for r in kept).most_common():
        eh = sum(1 for r in kept if r["source_name"] == src and r["has_expert_harmony"])
        print(f"  {src:24s}: {cnt:4d} (expert_harmony={eh})")
    print("\nBy genre:")
    for g in sorted({r["genre"] for r in kept}):
        gs = [r for r in kept if r["genre"] == g]
        ub = len({r["bwv"] for r in gs if r["bwv"]})
        ms = sum(r["n_measures"] for r in gs)
        eh = sum(1 for r in gs if r["has_expert_harmony"])
        print(f"  {g:24s}: bwvs={ub:3d} mvts={len(gs):4d} measures={ms:7d} expert_harmony={eh:4d}")
    print("\nTop rejection reasons:")
    for rsn, cnt in Counter(r["reason"].split(":")[0] for r in rejected).most_common(12):
        print(f"  {rsn:34s}: {cnt:4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
