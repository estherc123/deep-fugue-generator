"""Pinned, reproducible source registry and CLI downloader for the Complete J.S. Bach Symbolic Corpus.

Follows the conventions of `fugue_data.baroque.sources`, separating:
- `EXISTING_BACH_SOURCES`: Bach repositories already present under `data/raw/baroque/`
  (NEVER modified or deleted by this module).
- `NEW_BACH_SOURCES`: Newly added public repositories and open archives cloned/downloaded
  under `data/raw/bach_complete/<name>/`.

Usage:
    PYTHONPATH=src python -m fugue_data.baroque.bach_sources [--only NAME ...] [--skip-archives]

Raw files are not redistributed (data/ is git-ignored); every git source is pinned to an
exact commit SHA and every archive records its persistent URL/DOI and per-file sha256 in
`manifests/bach_complete_manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import re
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BAROQUE_RAW = ROOT / "data" / "raw" / "baroque"
BACH_RAW = ROOT / "data" / "raw" / "bach_complete"
UA = {"User-Agent": "bach-corpus-curator (academic research)"}

# --------------------------------------------------------------------------- #
# Existing local Bach sources (read-only under data/raw/baroque/)
# --------------------------------------------------------------------------- #
EXISTING_BACH_SOURCES: list[dict] = [
    {
        "name": "art-of-fugue",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/craigsapp/art-of-the-fugue.git",
        "commit": "c970eb9e723a81832dc049986a05a1c7421dba1e",
        "format": "kern",
        "glob": "kern/*.krn",
        "license": "Public domain musical text (no explicit encoding license stated)",
        "note": "BWV 1080 Art of Fugue: 20 **kern files (Contrapunctus 1-11, 4 canons, "
                "mirror fugues XII & XIII rectus/inversus, unfinished Contrapunctus XIV/XIX).",
    },
    {
        "name": "musical-offering",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/craigsapp/bach-musical-offering.git",
        "commit": "2487a50d62be23d0bfc2ce48406f28c0550622bd",
        "format": "kern",
        "glob": "kern/*.krn",
        "license": "Public domain musical text (no explicit encoding license stated)",
        "note": "BWV 1079 Musical Offering: 6 **kern files (Ricercar a 3, Ricercar a 6, "
                "Trio Sonata 4 mvts; the 10 canons are absent from this repo).",
    },
    {
        "name": "inventions",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/humdrum-tools/inventions.git",
        "commit": "93183f6fdb9ab7aa1fa601e3aa200b40763469cf",
        "format": "kern",
        "glob": "kern/*.krn",
        "license": "Public domain musical text (no explicit encoding license stated)",
        "note": "BWV 772-801: 15 Two-Part Inventions + 15 Three-Part Sinfonias.",
    },
    {
        "name": "chorales-370",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/craigsapp/bach-370-chorales.git",
        "commit": "a95574f9e93b4d72a96cd390a059df4f8471ddb6",
        "format": "kern",
        "glob": "kern/*.krn",
        "license": "CCARH / C. S. Sapp (2009), see LICENSE.txt (academic research)",
        "note": "370 four-part Bach chorales in Humdrum **kern.",
    },
    {
        "name": "kernscores-organ",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/pvankranenburg/kernscores.git",
        "commit": "6a2e8409adc6629a79be670213b638a816537e1c",
        "format": "kern",
        "glob": "kernfiles/bwv*.krn",
        "license": "Public domain musical text (no explicit encoding license stated)",
        "note": "J.S. Bach organ fugue subset only (BWV 533-567, 733; non-Bach excluded).",
    },
    {
        "name": "dcml-bach_en_fr_suites",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/DCMLab/bach_en_fr_suites.git",
        "commit": "9cd6d362ed8246ed8edfc425944862ed88ddf1a5",
        "format": "dcml_tsv",
        "glob": "notes/*.notes.tsv",
        "license": "CC BY-NC-SA 4.0",
        "has_expert_harmony": True,
        "note": "English Suites BWV 806-811 & French Suites BWV 812-817 (89 mvts) with expert DCML harmonies.",
    },
    {
        "name": "dcml-bach_solo",
        "kind": "git",
        "root": "baroque",
        "repo": "https://github.com/DCMLab/bach_solo.git",
        "commit": "dce67f753ced46b43dbfb16779fe3a19233893da",
        "format": "dcml_tsv",
        "glob": "notes/*.notes.tsv",
        "license": "CC BY-NC-SA 4.0",
        "has_expert_harmony": True,
        "note": "Solo Violin BWV 1001-1006, Cello Suites BWV 1007-1012, Flute Partita BWV 1013 (68 mvts) with expert DCML harmonies.",
    },
]

# --------------------------------------------------------------------------- #
# Newly added Bach sources (stored under data/raw/bach_complete/<name>/)
# --------------------------------------------------------------------------- #
NEW_BACH_SOURCES: list[dict] = [
    {
        "name": "humdrum-wtc",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/humdrum-tools/bach-wtc.git",
        "commit": "0b4f4d84b90b254615e7ac09730ec473c9611cb6",
        "format": "kern",
        "glob": "kern/*.krn",
        "license": "Public domain musical text (CCARH/KernScores academic corpus)",
        "note": "Complete Well-Tempered Clavier Books I & II (BWV 846-893): all 48 Preludes + 48 Fugues.",
    },
    {
        "name": "when-in-rome",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/MarkGotham/When-in-Rome.git",
        "commit": "1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35",
        "sparse_paths": [
            "Corpus/Early_Choral/Bach,_Johann_Sebastian",
            "Corpus/Keyboard_Other/Bach,_Johann_Sebastian",
            "Corpus/Variations_and_Grounds/Bach,_Johann_Sebastian",
        ],
        "format": "rntxt_annotations",
        "license": "CC BY-SA 4.0",
        "has_expert_harmony": True,
        "note": "Expert RomanText harmonic analyses for 371 Chorales, 24 WTC I Preludes, "
                "2 WTC I Fugues, 5 WTC II Fugues, BWV 232 Crucifixus, BWV 1004 Chaconne.",
    },
    {
        "name": "little-organ-analyses",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/yui-u/little-organ-analyses.git",
        "commit": "8d63e62ec1aabb69ce63a25efc8f9ae792f9df34",
        "format": "musicxml",
        "glob": "little-organ-book-mxl/*.musicxml",
        "license": "CC BY-NC 3.0",
        "has_expert_harmony": True,
        "note": "Complete Orgelbüchlein (BWV 599-644, 45 organ chorale preludes) in MusicXML "
                "paired with expert RomanText harmonic analyses.",
    },
    {
        "name": "dcml-bach_chorales",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/DCMLab/bach_chorales.git",
        "commit": "b8169ca06d9e183c59f317cce3b3b1e369f70d78",
        "format": "dcml_tsv",
        "glob": "notes/*.notes.tsv",
        "license": "CC0-1.0",
        "note": "361 Bach chorales in DCML MuseScore/TSV format (note/measure tables; no harmonies TSV in repo).",
    },
    {
        "name": "ddmal-chorales",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/DDMAL/Flexible_harmonic_chorale_annotations.git",
        "commit": "87efd245d5ede4054af07bc8ab5b98929dd2500b",
        "format": "kern",
        "glob": "kernData/Chorales_Bach_*.krn",
        "license": "GPL-3.0",
        "note": "371 Bach chorales in Humdrum **kern (Bach subset only; Praetorius excluded).",
    },
    {
        "name": "bcfb",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/juyaolongpaul/Bach_chorale_FB.git",
        "commit": "431c5c019aeea198c0128a05dd1d2a7364c2d786",
        "format": "kern",
        "glob": "**/*.krn",
        "license": "CC BY 4.0",
        "note": "Bach Chorales Figured Bass (BCFB) dataset (NBA critical edition, MusicXML/**kern/MEI).",
    },
    {
        "name": "chorale-corpus",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/MarkGotham/Chorale-Corpus.git",
        "commit": "50fd22c7c69f6b70c5baa609758b640ad95982e1",
        "sparse_paths": ["Bach,_Johann_Sebastian"],
        "format": "mxl",
        "glob": "Bach,_Johann_Sebastian/Chorales/*/short_score.mxl",
        "license": "CC0-1.0 / Public Domain",
        "note": "371 Bach chorales in compressed MusicXML (.mxl) with BWV/Riemenschneider JSON metadata.",
    },
    {
        "name": "hauptstimme",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/MarkGotham/Hauptstimme.git",
        "commit": "9309b15c44b8e1e8c5ebce5b88173a16f72dd243",
        "sparse_paths": ["data/Bach,_Johann_Sebastian"],
        "format": "mxl",
        "glob": "data/Bach,_Johann_Sebastian/**/*.mxl",
        "license": "MIT",
        "note": "Full-score .mxl encodings of Mass in B minor (BWV 232, 24 mvts) and "
                "Brandenburg Concertos Nos. 3 & 4 (BWV 1048, 1049); excludes *_melody.mxl extracts.",
    },
    {
        "name": "musedata-brandenburg",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/musedata/humdrum-bach-brandenburg.git",
        "commit": "ec7aa22c9f2748351a9fc2e3015a62a89f157d87",
        "format": "kern",
        "glob": "kern/*.krn",
        "license": "CCARH MuseData (academic research only; no redistribution)",
        "note": "Complete Brandenburg Concertos Nos. 1-6 (BWV 1046-1051, 21 movements) in Humdrum **kern.",
    },
    {
        "name": "bach-violin-dataset",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://github.com/salu133445/bach-violin-dataset.git",
        "commit": "36d687439af24112722e9f0832dfe2157280883c",
        "format": "mxl",
        "glob": "**/*.mxl",
        "license": "Public Domain (reference scores); MIT (code)",
        "note": "Reference MusicXML scores for Solo Violin Sonatas & Partitas (BWV 1001-1006).",
    },
    {
        "name": "algomus-data",
        "kind": "git",
        "root": "bach_complete",
        "repo": "https://gitlab.com/algomus.fr/algomus-data.git",
        "commit": "a1801b5b42a4f8d99783e1e52b3dc2e7407cd5ef",
        "format": "annotations",
        "license": "ODbL 1.0 / DbCL 1.0",
        "note": "Algomus structural/fugal analysis annotations (.dez) for WTC I fugues.",
    },
    {
        "name": "mutopia-bach",
        "kind": "http_archive",
        "root": "bach_complete",
        "url": "https://www.mutopiaproject.org/ftp/BachJS/",
        "commit": "snapshot-2026-12-05",
        "format": "midi",
        "glob": "BWV*/*/*.mid",
        "license": "Per-file RDF (Public Domain / CC BY 3.0 / CC BY-SA 2.5-4.0)",
        "note": "Score-engraved LilyPond-compiled quantized MIDIs + RDF metadata across 263 BWVs "
                "(Partitas BWV 825-830, Goldberg BWV 988, Italian Concerto BWV 971, Chromatic Fantasia BWV 903, "
                "Schübler/Great 18/Clavier-Übung III/Passacaglia organ works, Violin & Harpsichord Concertos, "
                "Art of Fugue Contrapunctus XVII 2-clav., Little Preludes, Anna Magdalena).",
    },
    {
        "name": "pdmx-bach",
        "kind": "zenodo_archive",
        "root": "bach_complete",
        "url": "https://zenodo.org/records/15571083",
        "doi": "10.5281/zenodo.15571083",
        "commit": "zenodo-15571083",
        "format": "mxl",
        "glob": "mxl/**/*.mxl",
        "license": "Per-file verified CC0-1.0 or Public Domain (license_conflict=False)",
        "note": "J.S. Bach MusicXML (.mxl) subset (~1,442 scores) extracted from PDMX (Long et al., 2024): "
                "fills Cantatas (BWV 1-215), Passions/Mass/Oratorio/Magnificat (BWV 232, 243-248), Motets, "
                "all 14 Harpsichord Concertos (BWV 1052-1065), all 4 Orchestral Suites (BWV 1066-1069), "
                "Chamber Sonatas, Organ Trio Sonatas & Concertos, French Overture, Toccatas.",
    },
]

ALL_BACH_SOURCES = EXISTING_BACH_SOURCES + NEW_BACH_SOURCES


# --------------------------------------------------------------------------- #
# Reproducible checkout / acquisition helpers
# --------------------------------------------------------------------------- #
def checkout_git_source(src: dict, dest_root: Path = BACH_RAW) -> Path:
    """Clone or update a git source at its exact pinned commit (sparse if configured)."""
    d = dest_root / src["name"]
    if (d / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(d), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if head == src["commit"]:
            return d
        subprocess.run(
            ["git", "-C", str(d), "fetch", "-q", "--depth", "1", "origin", src["commit"]],
            check=True,
        )
        subprocess.run(["git", "-C", str(d), "checkout", "-q", src["commit"]], check=True)
        return d

    dest_root.mkdir(parents=True, exist_ok=True)
    sparse = src.get("sparse_paths")
    if sparse:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "-q", src["repo"], str(d)],
            check=True,
        )
        subprocess.run(["git", "-C", str(d), "sparse-checkout", "init", "--cone"], check=True)
        subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", *sparse], check=True)
        head = subprocess.run(
            ["git", "-C", str(d), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if head != src["commit"]:
            subprocess.run(
                ["git", "-C", str(d), "fetch", "-q", "--depth", "1", "origin", src["commit"]],
                check=True,
            )
        subprocess.run(["git", "-C", str(d), "checkout", "-q", src["commit"]], check=True)
    else:
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "remote", "add", "origin", src["repo"]], check=True)
        subprocess.run(
            ["git", "-C", str(d), "fetch", "-q", "--depth", "1", "origin", src["commit"]],
            check=True,
        )
        subprocess.run(["git", "-C", str(d), "checkout", "-q", src["commit"]], check=True)
    return d


def _fetch_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_mutopia_bach(dest_root: Path = BACH_RAW, workers: int = 8) -> Path:
    """Download quantized LilyPond-engraved MIDIs and RDF metadata from MutopiaProject/BachJS."""
    base_url = "https://www.mutopiaproject.org/ftp/BachJS/"
    out = dest_root / "mutopia-bach"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "mutopia_index.json").exists() and any(out.glob("BWV*/*/*.mid")):
        return out

    def links(url: str) -> list[str]:
        html = _fetch_bytes(url).decode("utf-8", errors="replace")
        return [
            l for l in re.findall(r'href="([^"]+)"', html)
            if not l.startswith("?") and not l.startswith("/") and l != "../"
        ]

    bwv_dirs = sorted({l for l in links(base_url) if l.endswith("/") and l.startswith("BWV")})

    def fetch_bwv(bwv_slash: str) -> list[dict]:
        bwv = bwv_slash.rstrip("/")
        bwv_url = base_url + bwv_slash
        recs: list[dict] = []
        try:
            pdirs = [l for l in links(bwv_url) if l.endswith("/")]
        except Exception as exc:  # noqa: BLE001
            return [{"bwv": bwv, "error": str(exc)}]
        for p_slash in pdirs:
            pname = p_slash.rstrip("/")
            p_url = bwv_url + p_slash
            try:
                flinks = links(p_url)
            except Exception as exc:  # noqa: BLE001
                recs.append({"bwv": bwv, "piece": pname, "error": str(exc)})
                continue
            pdir = out / bwv / pname
            pdir.mkdir(parents=True, exist_ok=True)
            meta: dict = {"bwv": bwv, "piece": pname, "url": p_url, "midis": []}
            rdfs = [l for l in flinks if l.endswith(".rdf")]
            if rdfs:
                rdf_path = pdir / rdfs[0]
                if not rdf_path.exists():
                    try:
                        rdf_path.write_bytes(_fetch_bytes(p_url + rdfs[0]))
                    except Exception:  # noqa: BLE001
                        pass
                if rdf_path.exists():
                    txt = rdf_path.read_text(errors="replace")
                    for tag in ("title", "opus", "for", "licence", "mutopiaid", "style", "source"):
                        m = re.search(rf"<mp:{tag}>(.*?)</mp:{tag}>", txt, re.S)
                        if m:
                            meta[tag] = re.sub(r"\s+", " ", m.group(1)).strip()
            for ml in [l for l in flinks if l.endswith(".mid") or l.endswith("-mids.zip")]:
                try:
                    if ml.endswith(".mid"):
                        dst = pdir / ml
                        if not dst.exists():
                            dst.write_bytes(_fetch_bytes(p_url + ml))
                        meta["midis"].append(str(dst.relative_to(out)))
                    else:
                        zdata = _fetch_bytes(p_url + ml)
                        with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                            for zi in zf.infolist():
                                if zi.filename.lower().endswith(".mid") and not zi.is_dir():
                                    dst = pdir / Path(zi.filename).name
                                    if not dst.exists():
                                        dst.write_bytes(zf.read(zi))
                                    meta["midis"].append(str(dst.relative_to(out)))
                except Exception as exc:  # noqa: BLE001
                    meta.setdefault("errors", []).append(f"{ml}: {exc}")
            recs.append(meta)
        return recs

    all_recs: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for batch in ex.map(fetch_bwv, bwv_dirs):
            all_recs.extend(batch)
    (out / "mutopia_index.json").write_text(json.dumps(all_recs, indent=2) + "\n")
    return out


def download_pdmx_bach(dest_root: Path = BACH_RAW) -> Path:
    """Stream-extract verified CC0/Public-Domain J.S. Bach .mxl files from PDMX (Zenodo 15571083)."""
    out = dest_root / "pdmx-bach"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "bach_metadata.jsonl").exists() and (out / "mxl").exists():
        return out

    csv_path = out / "PDMX.csv"
    if not csv_path.exists():
        subprocess.run(
            ["curl", "-sSL", "--fail", "-o", str(csv_path),
             "https://zenodo.org/records/15571083/files/PDMX.csv?download=1"],
            check=True,
        )
    members: list[str] = []
    meta_rows: list[dict] = []
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if r.get("license_conflict") == "True":
                continue
            mxl = (r.get("mxl") or "").strip()
            if not mxl or mxl == "N/A":
                continue
            comp = (r.get("composer_name") or "").lower()
            artist = (r.get("artist_name") or "").lower()
            title = (r.get("title") or "").lower()
            song = (r.get("song_name") or "").lower()
            sub = (r.get("subtitle") or "").lower()
            all_txt = f"{comp} {artist} {title} {song} {sub}"
            if re.search(
                r"\b(c\.?\s*p\.?\s*e\.?|carl\s+philipp|j\.?\s*c\.?\s*bach|johann\s+christian|"
                r"w\.?\s*f\.?\s*bach|wilhelm\s+friedemann|p\.?\s*d\.?\s*q|offenbach|"
                r"christoph\s+bach|bacharach|bachmann|bachman|skid\s+row|bach\s+gounod|gounod)\b",
                all_txt,
            ):
                continue
            is_jsb = bool(
                re.search(
                    r"\b(j\.?\s*s\.?\s*bach|johann\s+sebastian\s+bach|bach,?\s*j\.?\s*s\.?|"
                    r"bach,?\s*johann\s+sebastian|joh\.?\s*seb\.?\s*bach|js\s+bach|j\.s\.bach)\b",
                    comp + " " + artist,
                )
                or comp.strip() in ("bach", "jsb")
                or artist.strip() in ("bach", "johann sebastian bach", "j. s. bach", "j.s. bach")
                or re.search(r"\bbwv\.?\s*\d", all_txt)
            )
            if not is_jsb:
                continue
            member = mxl.lstrip("./")
            members.append(member)
            meta_rows.append({
                "mxl_rel": member,
                "title": r.get("title") or "",
                "song_name": r.get("song_name") or "",
                "subtitle": r.get("subtitle") or "",
                "composer_name": r.get("composer_name") or "",
                "artist_name": r.get("artist_name") or "",
                "license": r.get("license") or "",
                "license_url": r.get("license_url") or "",
                "tracks": r.get("tracks") or "",
                "n_tracks": r.get("n_tracks") or "",
                "song_length.bars": r.get("song_length.bars") or "",
                "n_notes": r.get("n_notes") or "",
                "rating": r.get("rating") or "",
                "is_best_path": r.get("is_best_path") or "",
                "is_best_arrangement": r.get("is_best_arrangement") or "",
                "subset:deduplicated": r.get("subset:deduplicated") or "",
                "tags": r.get("tags") or "",
            })
    members_file = out / "bach_mxl_members.txt"
    members_file.write_text("\n".join(members) + "\n")
    (out / "bach_metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in meta_rows))

    p1 = subprocess.Popen(
        ["curl", "-sSL", "--fail", "https://zenodo.org/records/15571083/files/mxl.tar.gz?download=1"],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(
        ["tar", "-xzf", "-", "-C", str(out), "-T", str(members_file)],
        stdin=p1.stdout,
    )
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"PDMX stream extraction failed: curl={rc1}, tar={rc2}")
    csv_path.unlink(missing_ok=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download/verify pinned Complete Bach Symbolic Corpus sources.")
    ap.add_argument("--only", nargs="*", help="Subset of source names to fetch.")
    ap.add_argument("--skip-archives", action="store_true", help="Skip HTTP/Zenodo archives (mutopia-bach, pdmx-bach).")
    ap.add_argument("--list", action="store_true", help="Print registered sources and exit.")
    args = ap.parse_args(argv)

    if args.list:
        for s in ALL_BACH_SOURCES:
            print(f"{s['name']:24s} | {s['root']:13s} | {s['format']:17s} | {s['commit'][:16]:16s} | {s['license']}")
        return 0

    selected = set(args.only) if args.only else None
    for src in NEW_BACH_SOURCES:
        if selected is not None and src["name"] not in selected:
            continue
        if src["kind"] == "git":
            d = checkout_git_source(src)
            print(f"[ok] {src['name']} -> {d} @ {src['commit'][:12]}")
        elif not args.skip_archives:
            if src["name"] == "mutopia-bach":
                d = download_mutopia_bach()
                print(f"[ok] {src['name']} -> {d}")
            elif src["name"] == "pdmx-bach":
                d = download_pdmx_bach()
                print(f"[ok] {src['name']} -> {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
