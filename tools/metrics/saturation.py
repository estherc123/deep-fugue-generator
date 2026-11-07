"""Subject saturation after the exposition: Bach's trajectories vs compose3 sets.
Usage: saturation.py bach | DIR..."""
import glob, json, sys
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.decisions import Timeline, parse, load_trajectories, replay


def sat(tl):
    ex = [e for e in tl.entries if e.get("expo")]
    if not ex:
        return None
    x_end = max(e["end"] for e in ex)
    mid = [e for e in tl.entries if not e.get("expo")]
    end = max([e["end"] for e in mid] or [x_end])
    if end - x_end < tl.bar:
        return None
    cov = np.zeros(end - x_end, dtype=bool)
    for e in mid:
        cov[max(0, e["start"] - x_end):e["end"] - x_end] = True
    # gaps between consecutive non-stretto mid entries (bars)
    st = sorted(e["start"] for e in mid if e["kind"] != "stretto")
    gaps = np.diff([x_end] + st) / tl.bar - tl.S / tl.bar
    run, runs = 0, []
    prev = x_end
    for e in sorted(mid, key=lambda e: e["start"]):
        if e["start"] - prev < tl.bar:
            run += 1
        else:
            runs.append(run); run = 1
        prev = max(prev, e["end"])
    runs.append(run)
    return cov.mean(), len(mid) / ((end - x_end) / tl.S), max(runs)


def show(name, rows):
    rows = [r for r in rows if r]
    a = np.array(rows)
    print(f"{name} ({len(a)}): subject sounding after the exposition {100 * a[:, 0].mean():.0f}% "
          f"(median {100 * np.median(a[:, 0]):.0f}%); mid entries per subject-length {a[:, 1].mean():.2f}; "
          f"longest run of back-to-back entries mean {a[:, 2].mean():.1f}, max {a[:, 2].max():.0f}")


def comp(d):
    rows = []
    for m in sorted(glob.glob(f"{d}/*/meta.json")):
        meta = json.load(open(m))
        f = meta["form"]
        tl = Timeline(meta["meter"], meta["mode"], f["nv"], f["subject_steps"], f["entries"][0]["start"])
        for line in f["decisions"]:
            dd = parse(line)
            tl.apply(dd)
        # mark expo the old way if the plan predates it
        seen = []
        for e in tl.entries:
            if e["voice"] not in seen and len(seen) < tl.nv:
                seen.append(e["voice"]); e["expo"] = True
            else:
                e["expo"] = False
        rows.append(sat(tl))
    show(d, rows)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "bach":
            show("Bach", [sat(replay(t)[2]) for t in load_trajectories(("train", "validation", "test"))])
        else:
            comp(a)
