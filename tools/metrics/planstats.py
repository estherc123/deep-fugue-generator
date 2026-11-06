"""Form statistics of decision plans: Bach's trajectories vs a compositions set.

Usage: planstats.py bach | DIR...
  bach: labelled fugues, all splits (decisions.load_trajectories + replay)
  DIR:  compositions made by compose3 (meta.json form.decisions), or by
        compose2 (form sections; areas = entry-group keys)
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "src")


def stats_from_timeline(tl, n_bars):
    areas = tl.areas
    lens = []
    for i, a in enumerate(areas):
        end = areas[i + 1]["start"] if i + 1 < len(areas) else tl.t
        lens.append((end - a["start"]) / tl.bar)
    ents = tl.entries
    ep_bars = sum((e["end"] - e["start"]) / tl.bar for e in tl.episodes)
    S_bars = tl.S / tl.bar
    far = max((min((a["key"][0] * 7) % 12, 12 - (a["key"][0] * 7) % 12) for a in areas), default=0)
    return {"bars": n_bars, "areas": len(areas), "area_changes_per_10": 10 * (len(areas) - 1) / n_bars,
            "area_len": lens, "entries": len(ents), "entries_per_area": len(ents) / max(1, len(areas)),
            "episode_share": ep_bars / n_bars, "stretto": sum(e["kind"] == "stretto" for e in ents),
            "answers": sum(e["kind"] == "answer" for e in ents), "cadences": len(tl.cadences),
            "length_in_subjects": n_bars / max(0.5, S_bars), "pedals": len(tl.pedals),
            "keys": [a["name"] for a in areas]}


def summarise(name, rows):
    if not rows:
        print(name, "no pieces")
        return
    L = np.concatenate([r["area_len"] for r in rows])
    f = lambda k: np.mean([r[k] for r in rows])
    print(f"{name} ({len(rows)} pieces): bars {f('bars'):.0f}, length {f('length_in_subjects'):.1f} subjects; "
          f"areas {f('areas'):.1f} ({f('area_changes_per_10'):.2f} changes/10 bars, median area {np.median(L):.1f} bars); "
          f"entries {f('entries'):.1f} ({f('entries_per_area'):.1f}/area, answers {f('answers'):.1f}, strettos {f('stretto'):.1f}); "
          f"episodes {100 * f('episode_share'):.0f}% of bars; cadences {f('cadences'):.1f}; pedals {f('pedals'):.1f}")
    from collections import Counter
    c = Counter(k for r in rows for k in r["keys"][1:])
    print("   areas visited:", ", ".join(f"{k} {v}" for k, v in c.most_common(10)))


def bach():
    from fugue_data.generator.decisions import load_trajectories, replay
    rows = []
    for t in load_trajectories(("train", "validation", "test")):
        _, _, tl = replay(t)
        rows.append(stats_from_timeline(tl, t["decisions"][0]["bars"]))
    summarise("Bach", rows)


def comp_dir(d):
    from fugue_data.generator.decisions import Timeline, parse
    rows = []
    for m in sorted(glob.glob(d + "/*/meta.json")):
        meta = json.load(open(m))
        form = meta["form"]
        dec = form.get("decisions")
        if not dec:
            continue
        tl = Timeline(form["meter"], form["mode"], form["nv"], form["subject_steps"],
                      form["entries"][0]["start"])
        for line in dec:
            x = parse(line)
            if x and tl.legal(x) is None:
                tl.apply(x)
        rows.append(stats_from_timeline(tl, form["n_steps"] / form["bar"]))
    summarise(d.rstrip("/").split("/")[-1], rows)


def dry(path):
    from fugue_data.generator.decisions import Timeline, parse
    rows = []
    for r in json.load(open(path)):
        tl = Timeline(r["meter"], r["mode"], r["nv"], r["subject_steps"], r["s0"])
        for line in r["decisions"]:
            x = parse(line)
            if x and tl.legal(x) is None:
                tl.apply(x)
        rows.append(stats_from_timeline(tl, max(r["bars"], tl.t / tl.bar)))
    summarise(path.split("/")[-1], rows)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        bach() if a == "bach" else dry(a) if a.endswith(".json") else comp_dir(a)
