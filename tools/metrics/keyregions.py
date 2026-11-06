"""Key-region pacing: how often the key changes and how long each key region lasts.

Usage: keyregions.py DIR... | bach
  DIR:  a compositions directory; measures the planned key (plan_key.npy) and the
        heard key (encode.local_keys on generated_*.npy, the same estimator that
        made the note model's training `key` feature).
  bach: the labelled corpus fugues; measures the heard key (local_keys, i.e. the
        training feature itself) and the analysts' key areas (labels `sections`).

Region lengths are in bars. A run shorter than a bar cannot occur for local_keys
(it is bar-wise); for the plan it can.
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "src")


def runs(key, bar):
    ch = [i for i in range(1, len(key)) if key[i] != key[i - 1]]
    return np.diff([0] + ch + [len(key)]) / bar


def summary(name, all_runs, bars_total):
    r = np.concatenate(all_runs) if all_runs else np.zeros(0)
    n_changes = len(r) - len(all_runs)
    print(f"  {name:34s} changes/10 bars {10 * n_changes / bars_total:4.2f}  "
          f"median region {np.median(r):4.1f} bars  mean {r.mean():4.1f}  "
          f"<=2 bars {np.mean(r <= 2.0):5.1%}  >=8 bars {np.mean(r >= 8.0):5.1%}")


def gen_dir(d):
    from fugue_data.generator.encode import local_keys
    from fugue_data.generator.keyareas import grid_areas
    plan_runs, heard_runs, area_runs, bars = [], [], [], 0
    for m in sorted(glob.glob(d + "/*/meta.json")):
        meta = json.load(open(m))
        meter = tuple(meta["meter"])
        bar = int(4 * meter[0] / meter[1] * 4)
        pk = np.load(m.replace("meta.json", "plan_key.npy"))
        pr = meta.get("prompt_steps", 0)
        for f in sorted(glob.glob(m.replace("meta.json", "generated_*.npy"))):
            g = np.load(f)
            plan_runs.append(runs(pk[pr:len(g)], bar))
            heard_runs.append(runs(local_keys(g, bar, meta["tonic"])[pr:], bar))
            ar = grid_areas(g, bar, meta["tonic"], meta.get("mode") == "minor")
            area_runs.append(runs(np.repeat(ar, bar)[pr:len(g)], bar))
            bars += (len(g) - pr) / bar
    print(d.rstrip("/").split("/")[-1], f"({len(heard_runs)} fugues, {bars:.0f} bars)")
    summary("planned key", plan_runs, bars)
    summary("heard key (local_keys)", heard_runs, bars)
    summary("heard key areas (keyareas)", area_runs, bars)


def bach():
    from pathlib import Path
    from fugue_data.generator.encode import load_corpus
    root = Path(".").resolve()
    labelled = {}
    for f in glob.glob("data/labels/*.json"):
        lab = json.load(open(f))
        if lab.get("sections"):
            labelled[lab["piece_id"]] = lab
    from fugue_data.generator.keyareas import piece_areas
    from fugue_data.generator.labels import notes_from_grid
    heard, areas, segs, bars, n = [], [], [], 0, 0
    for p in load_corpus(root, baroque=True, detect_entries=False):
        lab = labelled.get(p["piece_id"])
        if lab is None:
            continue
        bar = lab["bar_steps"]
        heard.append(runs(p["key"], bar))
        ar = piece_areas(notes_from_grid(p["grid"]), p["n_steps"], bar, p["tonic"], p["mode"] == "minor",
                         cadences=lab["cadences"])
        segs.append(runs(np.array(ar), 1))
        # analysts' key areas: a new area wherever a section's key_start differs
        # from the previous section's key_end, or a section changes key inside
        sec = lab["sections"]
        marks, prev = [0], sec[0]["key_start"]
        for s in sec:
            if s["key_start"] != prev:
                marks.append(s["start"])
            if s["key_end"] != s["key_start"]:
                marks.append((s["start"] + s["end"]) // 2)
            prev = s["key_end"]
        marks = sorted(set(marks)) + [lab["n_steps"]]
        areas.append(np.diff(marks) / bar)
        bars += lab["n_steps"] / bar
        n += 1
    print(f"Bach labelled fugues ({n} fugues, {bars:.0f} bars)")
    summary("heard key (local_keys = training)", heard, bars)
    summary("analysed key areas (sections)", areas, bars)
    summary("key areas (keyareas)", segs, bars)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        bach() if a == "bach" else gen_dir(a)
