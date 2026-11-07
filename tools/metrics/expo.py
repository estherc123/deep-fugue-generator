"""Exposition check: for each voice, how many bars it plays before its first
subject/answer entry, and whether the exposition stays in the home area.

Usage: expo.py DIR... | bach
"""
import glob, json, sys
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.encode import NOTE0


def early_notes(grid, firsts, bar):
    """bars with attacks in each voice before its first entry (voice 0..nv-1)"""
    out = []
    for v, st in firsts.items():
        seg = grid[:st, v]
        att = np.where((seg >= NOTE0) & (seg < NOTE0 + 88))[0]
        out.append(len(set(att // bar)))
    return out


def comp(d):
    rows = []
    for m in sorted(glob.glob(f"{d}/*/meta.json")):
        meta = json.load(open(m))
        form = meta.get("form") or {}
        ents = form.get("entries") or []
        bar = form.get("bar")
        if not ents or not bar:
            continue
        firsts = {}
        for e in sorted(ents, key=lambda e: e["start"]):
            firsts.setdefault(e["voice"], e["start"])
        g = np.load(m.replace("meta.json", "generated_1.npy"))
        nv = g.shape[1]
        early = early_notes(g, {v: firsts.get(v, len(g)) for v in range(nv) if v in firsts}, bar)
        # entries before all voices are in, and area changes during that time
        allin = max(firsts.values()) if len(firsts) == nv else None
        areas = form.get("areas") or []
        a_changes = sum(1 for s, _ in areas[1:] if allin is not None and s <= allin)
        expo = sorted(ents, key=lambda e: e["start"])[:nv]
        repeat = len({e["voice"] for e in expo}) < nv
        rows.append((m.split("/")[-2], sum(early), a_changes, repeat, sum(1 for e in expo if e["section"] == "exposition")))
    n = len(rows)
    print(f"{d}: {n} pieces; mean bars of free notes before a voice's first entry {np.mean([r[1] for r in rows]):.1f}; "
          f"area changes inside the exposition {np.mean([r[2] for r in rows]):.2f}; "
          f"a voice repeats before all have entered: {sum(r[3] for r in rows)}; "
          f"entries labelled exposition {np.mean([r[4] for r in rows]):.1f}")


def bach():
    from fugue_data.generator.decisions import load_trajectories
    from fugue_data.generator.encode import load_corpus
    rows = []
    for t in load_trajectories(("train", "validation", "test")):
        ds = t["decisions"]
        nv = t.get("nv") or None
        seen, areas_before, expo_kinds = [], 0, []
        for d in ds[2:]:
            if d["op"] == "AREA" and len(seen) < (t["nv"]):
                areas_before += 1
            if d["op"] == "ENTRY":
                if d["voice"] in seen and len(seen) < t["nv"]:
                    seen.append(-1)
                seen.append(d["voice"])
                expo_kinds.append(d["kind"])
            if len(set(seen) - {-1}) >= t["nv"]:
                break
        rows.append((areas_before, -1 in seen, tuple(expo_kinds[:t["nv"]])))
    from collections import Counter
    print(f"Bach {len(rows)}: AREA decisions inside exposition {np.mean([r[0] for r in rows]):.2f} "
          f"(pieces with any: {sum(r[0] > 0 for r in rows)}); voice repeats before all in: {sum(r[1] for r in rows)}")
    print(Counter(r[2] for r in rows).most_common(8))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        bach() if a == "bach" else comp(a)
