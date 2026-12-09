"""Add generator samples to the listening site, as a second page.

Reuses the corruption page's layout: Bach on top, a generated version below,
the generated region (everything after the prompt) shaded, and the blind test
asking which one is Bach.

    PYTHONPATH=src python -m fugue_data.generator.samples_site \
        v1=data/review/generator_samples_v1 v2=data/review/generator_samples_v2

Each set is every piece directory under the given folder. Notes the plan wrote
in (subject entries) get the white outline.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..review.corruption_site import _TEMPLATE
from ..review.export_audio import QUARTER_SECONDS
from .encode import NOTE0, STEPS_PER_Q, load_corpus
from .sample import grid_to_score


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _publish_excerpt(source, target, begin, end, quarter_seconds=QUARTER_SECONDS):
    with wave.open(str(source), "rb") as wav:
        rate = wav.getframerate()
        first, last = (round(q * quarter_seconds * rate) for q in (begin, end))
        if last > wav.getnframes():
            raise ValueError(f"Excerpt exceeds recording: {source}")
        wav.setpos(first)
        with wave.open(str(target), "wb") as clip:
            clip.setparams(wav.getparams())
            clip.writeframes(wav.readframes(last - first))


def _compact(score: dict) -> list[list]:
    return [[[float(Fraction(n["onset_q"])), float(Fraction(n["duration_q"])), n["midi"]]
             for n in v["notes"]] for v in score["voices"]]


def _desc(label: str, pid: str, meta: dict, plan_txt: str | None = None) -> str:
    if meta.get("mode_hier") == "stage1_2_3":
        form = (plan_txt or "").strip().replace("\n", "; ")
        return (f"{label}. Hierarchical 3-stage pipeline from the subject of {pid} alone "
                f"(Bach's own fugue is on top; held out from training). Stage 1 macro form: {form}. "
                f"Stage 2 (beat-level skeleton transformer, Bass->Soprano->Inner, full-piece context) "
                f"generated the contrapuntal skeleton; Stage 3 (anticipatory-interleaved 16th-note "
                f"diminution transformer) elaborated [SKEL bar k]+[SKEL bar k+1] into 16th notes "
                f"without spin/VL-12/sustain/complement logit patches.")
    if meta.get("mode_hier") == "oracle":
        return (f"{label}. Oracle skeleton test on held-out {pid}: Bach's own fugue is on top; "
                f"below, Stage 3 (anticipatory-interleaved 16th-note diminution transformer) "
                f"elaborates Bach's automatically extracted beat-level skeleton into 16th notes "
                f"using only hard counterpoint safety masks.")
    if meta.get("plan_source") == "planner" and not meta.get("subject_from") and pid.startswith("orig"):
        form = (plan_txt or "").strip().replace("\n", "; ")
        return (f"{label}. An original subject (not from any Bach piece). Top: the plan's "
                f"skeleton only (the entries and pedals it wrote in). Bottom: the finished fugue. "
                f"The form planner chose the form: {form}.")
    if meta.get("plan_source") == "decision planner":
        form = (plan_txt or "").split("\n\ndecisions:")[0].strip().replace("\n", "; ")
        return (f"{label}. Composed from the subject of {pid} alone (Bach's own fugue on it is on "
                f"top; it was held out of training). The decision planner (a fine-tuned LLM) chose "
                f"the form one element at a time while the music was being written, reading the key "
                f"areas so far, the current area and what the music actually sounded like: {form}. "
                f"Key areas change only where it decided; answers inside an area are tonicizations.")
    if meta.get("plan_source") == "planner":
        form = (plan_txt or "").strip().replace("\n", "; ")
        return (f"{label}. Composed from the subject of {pid} alone (Bach's own fugue on it is on "
                f"top; it was held out of training). The form planner chose the form: {form}. "
                f"Entries (tonal answer in the exposition) and pedal tones are written in "
                f"(outlined); a chord for every beat comes from the harmony planner; the model "
                f"writes the rest with forbidden voice-leading masked and {meta.get('bar_select')} "
                f"candidates per bar, keeping the one with the fewest rule breaks.")
    if meta.get("plan_source") == "template":
        return (f"{label}. Composed from the subject alone. Top: Bach's own fugue on this "
                f"subject ({pid}, held out from training). Bottom: the generator's "
                f"fugue: the subject is given, the form (entries, key path, sequences) "
                f"is planned from the training fugue {meta['template']}, entries are "
                f"written in (outlined), planned sequences restate the model's own "
                f"material, and the model writes the rest. Key bias {meta['key_bias']}, "
                f"parallels masked, temperature {meta['temperature']}.")
    plan = ("Bach's plan for this piece" if meta.get("plan_source") != "detected"
            else "the detected entry plan for this piece")
    entries = ("Subject entries are written in from the plan (outlined); the model "
               "writes every other note." if meta.get("force_entries")
               else "The model writes the entries itself.")
    chords = ("" if "chords" not in meta else
              " The model also follows Bach's chord per beat and which voices sound per bar (v5)."
              if meta["chords"] else " No chord plan (v5 with the chord layer switched off).")
    extras = (f" Key pull {meta.get('key_bias', 0)}"
              + (", planned sequences written in." if meta.get("force_sequences") else ".")
              if "key_bias" in meta else "")
    rules = ("Parallel fifths/octaves are masked during sampling."
             if meta.get("mask_parallels") else "No counterpoint rules enforced.")
    return (f"{label}. Prompted with Bach's first {meta['prompt_quarters']:g} quarters "
            f"(the opening subject entry), then generated under {plan}. {entries} "
            f"{rules}{chords}{extras} {pid} is a {meta['split']} piece: the model never trained on it. "
            f"Sampling: temperature {meta['temperature']}, top-p {meta['top_p']}.")


def _changed(gen_grid: np.ndarray, forced: np.ndarray | None) -> list[list[int]]:
    """Per voice, 1 for notes whose attack the plan forced."""
    out = []
    for v in range(gen_grid.shape[1]):
        flags = []
        for s in range(gen_grid.shape[0]):
            t = int(gen_grid[s, v])
            if NOTE0 <= t < NOTE0 + 88:
                flags.append(int(forced is not None and forced[s, v] == t))
        out.append(flags)
    return out


def build(sets: list[tuple[str, Path]], root: Path | None = None,
          site: Path | None = None, *, prepend: bool = False) -> Path:
    root = root or _repo_root()
    site = site or root / "data" / "review" / "corruption_site"
    corpus = {p["piece_id"]: p for p in load_corpus(root, baroque=True, detect_entries=False)}
    rng = random.Random(5)
    items = []
    (site / "audio").mkdir(parents=True, exist_ok=True)
    dirs = []
    for label, base in sets:
        folder = root / base
        pieces = [folder] if (folder / "meta.json").is_file() else sorted(folder.iterdir())
        dirs.extend((label, d) for d in pieces if (d / "meta.json").is_file())
    for label, d in dirs:
        pid = d.name
        meta = json.loads((d / "meta.json").read_text())
        listing = d / "listening.json"
        presentation = json.loads(listing.read_text()) if listing.is_file() else {}
        if pid not in corpus:
            import re
            pid = meta.get("subject_from") or re.sub(r"_s\d+$", "", pid)
        forced = np.load(d / "forced.npy") if (d / "forced.npy").exists() else None
        if pid in corpus:
            p = corpus[pid]
            ref_grid = p["grid"][:meta["n_steps"]]
            meter_tok = p["meter_tok"]
            corpus_name = p["corpus"]
        else:
            # an original subject: no Bach fugue to compare with, so the top
            # track is the plan's skeleton (entries and pedals the plan wrote in)
            from .encode import STOI
            ref_grid = np.where(forced >= 0, forced, STOI["REST"]).astype(np.int16)
            meter_tok = "METER_{}_{}".format(*meta["meter"])
            corpus_name = "fugue"
        bach = _compact(grid_to_score(ref_grid, pid))
        length_q = meta["n_steps"] / STEPS_PER_Q
        bar_q = float(Fraction(4 * int(meter_tok.split("_")[1]), int(meter_tok.split("_")[2])))
        for k in range(1, 100):
            f = d / f"generated_{k}.npy"
            if not f.exists():
                break
            key = f"gen_{label}_{d.name}_{k}".replace(" ", "_")
            sample = presentation.get(str(k), {})
            reference = sample.get("reference")
            recording = d / sample.get("audio", f"generated_{k}.wav")
            qsec = 60 / sample["bpm"] if "bpm" in sample else QUARTER_SECONDS
            reference_path = site / "audio" / f"{key}_original.wav"
            original_audio = d / "bach.wav"
            original_notes = bach
            g = np.load(f)
            subject_reference = reference and reference.get("type") == "subject"
            if subject_reference:
                prompt_q = meta["prompt_quarters"]
                original_notes = _compact(grid_to_score(g[:int(prompt_q * STEPS_PER_Q)], pid))
                _publish_excerpt(recording, reference_path, 0, prompt_q, qsec)
            elif reference:
                src = d / reference["folder"] / f"generated_{int(reference['version'])}"
                other_grid = np.load(src.with_suffix(".npy"))
                if other_grid.shape != (meta["n_steps"], meta["voices"]):
                    raise ValueError(f"Comparison grid differs in length or voices: {src}")
                original_notes = _compact(grid_to_score(other_grid, pid))
                original_audio = src.parent / reference.get("audio", src.with_suffix(".wav").name)
            elif pid not in corpus and not original_audio.exists():
                from ..review.export_audio import render_wav
                render_wav(grid_to_score(ref_grid, pid), original_audio)
            if not subject_reference:
                shutil.copy(original_audio, reference_path)
            shutil.copy(recording, site / "audio" / f"{key}_corrupted.wav")
            gen = _compact(grid_to_score(g, pid))
            items.append({
                "key": key, "op": label, "title": f"{label} — generated version {k}",
                "where": f"{label} · {d.name} · v{k}",
                "piece": pid, "split": meta.get("split", "composed"), "corpus": corpus_name,
                "meter": meter_tok.replace("METER_", "").replace("_", "/"),
                "bars": int(round(length_q / bar_q)), "barQ": bar_q, "startBar": 1,
                "lengthQ": length_q, "span": [meta["prompt_quarters"], length_q],
                "spanVoice": None,
                "desc": _desc(label, pid, meta, (d / "plan.txt").read_text()
                              if (d / "plan.txt").exists() else None),
                "pairId": key, "original": original_notes, "corrupted": gen,
                "changed": _changed(g, forced),
                "blindFlip": rng.random() < 0.5,
            })
            if reference:
                items[-1]["trackLabels"] = [reference["label"], sample["label"]]
            if subject_reference:
                items[-1]["referenceLengthQ"] = prompt_q
            if "bpm" in sample:
                items[-1]["quarterSeconds"] = qsec
            if "cue" in sample:
                begin, end = sample["cue"]
                if not 0 <= begin < end <= length_q:
                    raise ValueError(f"Invalid playback cue for {key}")
                for side in ("original", "corrupted"):
                    audio_dir = site / "audio"
                    _publish_excerpt(audio_dir / f"{key}_{side}.wav",
                                     audio_dir / f"{key}_{side}_cue.wav", begin, end, qsec)
                items[-1]["cue"] = [begin, end]
            for field in ("title", "desc"):
                if field in sample:
                    items[-1][field] = sample[field]
            if diagram := sample.get("diagram"):
                source = d / diagram["file"]
                asset = Path("diagrams") / f"{key}{source.suffix}"
                (site / asset.parent).mkdir(exist_ok=True)
                shutil.copyfile(source, site / asset)
                items[-1]["diagram"] = {"src": asset.as_posix(), "alt": diagram["alt"]}
    html = _TEMPLATE
    swaps = [
        ("<title>Corrupted Bach Pairs</title>", "<title>Generator Samples</title>"),
        ("<h1>Corrupted Bach pairs</h1>", "<h1>Generator samples</h1>"),
        ("Each pair is a real Bach window and a copy damaged by one operator. Both\n"
         "  sides pass the same hard counterpoint rules, so the damage is musical, not\n"
         "  rule-breaking.",
         "Play either recording or click its piano roll to seek. The track labels identify "
         "the versions. Outlined notes show attacks fixed by the plan."),
        ('"Corrupted"', '"Generated"'),
        ("corrupted span", "generated region"),
        ("note not in the original", "subject entry from the plan"),
        ('cb.', 'gen.'),
    ]
    for a, b in swaps:
        assert a in html, a
        html = html.replace(a, b)
    start = html.index("const OPS = [")
    end = html.index("];", start) + 2
    labels = dict.fromkeys(lab for lab, _ in sets)
    ops = [["all", "All"]] + [[lab, lab] for lab in labels]
    page = site / "generator.html"
    if prepend and page.exists():
        previous = page.read_text()
        def published(name):
            marker = f"const {name} = "
            return json.JSONDecoder().raw_decode(previous, previous.index(marker) + len(marker))[0]
        new_keys = {item["key"] for item in items}
        items.extend(item for item in published("DATA") if item["key"] not in new_keys)
        ops.extend(op for op in published("OPS") if op[0] != "all" and op[0] not in labels)
    html = html[:start] + f"const OPS = {json.dumps(ops)};" + html[end:]
    html = (html.replace("__DATA__", json.dumps(items, separators=(",", ":")))
            .replace("__QSEC__", str(QUARTER_SECONDS)))
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode="w", dir=site, delete=False) as tmp:
        tmp.write(html)
    staged = Path(tmp.name)
    staged.chmod(page.stat().st_mode & 0o777 if page.exists() else 0o644)
    staged.replace(page)
    return page


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="label=sample directory or folder of sample directories")
    ap.add_argument("--prepend", action="store_true", help="Add these samples before the existing catalog")
    args = ap.parse_args(argv)
    print(build([tuple(x.split("=", 1)) for x in args.sets], prepend=args.prepend))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
