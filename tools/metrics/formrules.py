"""Form rules from research/fugue_rules.md (section 9), checked on decision
timelines: Bach's trajectories vs compose3 sets.  Each row: share of pieces
satisfying the rule.   Usage: formrules.py bach DIR...
"""
import glob, json, sys
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.decisions import Timeline, parse, load_trajectories, replay


def checks(tl):
    nv, bar = tl.nv, tl.bar
    ents = tl.entries
    if not ents:
        return None
    L = max(tl.t, max(e["end"] for e in ents))
    ex = [e for e in ents if e.get("expo")]
    x_end = max(e["end"] for e in ex) if ex else 0
    mid = [e for e in ents if not e.get("expo")]
    home = (0, tl.minor)
    r = {}
    # 3: exposition S A S A
    r["3 expo alternates S/A"] = all(e["kind"] == ("answer" if i % 2 else "subject") for i, e in enumerate(ex)) and len(ex) == nv
    # 8: exposition share 15-35%
    r["8 expo 15-35% of piece"] = 0.15 <= x_end / L <= 0.35
    # 17: no tonic-area entries in (x_end, 0.55L), at most one
    early_home = [e for e in mid if x_end <= e["start"] < 0.55 * L and e["area_key"] == home]
    r["17 <=1 tonic entry before 55%"] = len(early_home) <= 1
    # 18: first return to the home area after the first departure in [0.55, 0.8]
    dep = next((a for a in tl.areas[1:]), None)
    ret = next((a for a in tl.areas[1:] if a["key"] == home), None) if dep else None
    r["18 first tonic return 55-80%"] = ret is not None and 0.55 <= ret["start"] / L <= 0.8
    # 22/23: stretto / inversion only after 40%
    dev = [e for e in mid if e["kind"] in ("stretto", "inverted")]
    r["22/23 devices after 40%"] = all(e["start"] >= 0.4 * L for e in dev)
    # 24: statements in [2N, 4N] (stretto fugues up to 6N)
    k = len(ents)
    r["24 statements 2N-4N"] = 2 * nv <= k <= 4 * nv
    r["24' statements <= 6N"] = k <= 6 * nv
    # every voice >= 2 statements
    r["24'' every voice >= 2"] = all(sum(e["voice"] == v for e in ents) >= 2 for v in range(nv))
    # 25: saturation after the exposition 40-70%, max gap <= 4 subject lengths
    if L - x_end > bar:
        cov = np.zeros(L - x_end, dtype=bool)
        for e in mid:
            cov[max(0, e["start"] - x_end):max(0, e["end"] - x_end)] = True
        r["25 saturation 40-70%"] = 0.4 <= cov.mean() <= 0.7
        r["25' saturation <= 70%"] = cov.mean() <= 0.7
        st = sorted([x_end] + [e["start"] for e in mid])
        r["25'' gap <= 4 subjects"] = max(np.diff(st + [L])) <= 4 * tl.S + tl.S
    # 14: no run of > 2 back-to-back non-stretto entries without an episode
    run, worst = 0, 0
    for a in tl.areas:
        for kk, x in a["items"]:
            if kk == "episode":
                run = 0
            elif kk == "entry" and not x.get("expo") and x["kind"] != "stretto":
                run += 1
                worst = max(worst, run)
    r["14 <=2 entries between episodes"] = worst <= 2
    # 12: no voice twice in a row
    r["12 no voice twice in a row"] = all(ents[i]["voice"] != ents[i - 1]["voice"] for i in range(1, len(ents)))
    # 9/10: 1-5 non-tonic areas
    r["10 1-5 non-tonic areas"] = 1 <= len({a["name"] for a in tl.areas if a["key"] != home}) <= 5
    # 21: dominant pedal before the final entry
    fin = max((e["start"] for e in ents if e["area_key"] == home), default=L)
    r["21 no dominant pedal after final entry"] = all(not (q["degree"] == 7 and q["start"] >= fin) for q in tl.pedals)
    return r


def timeline_of_dir(m):
    meta = json.load(open(m))
    f = meta["form"]
    tl = Timeline(meta["meter"], meta["mode"], f["nv"], f["subject_steps"], f["entries"][0]["start"])
    for line in f["decisions"]:
        tl.apply(parse(line))
    return tl


def show(name, rows):
    rows = [r for r in rows if r]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (int(k.split()[0].split("/")[0].rstrip("'")), k))
    return name, {k: np.mean([r[k] for r in rows if k in r]) for k in keys}, len(rows)


if __name__ == "__main__":
    cols = []
    for a in sys.argv[1:]:
        if a == "bach":
            cols.append(show("Bach", [checks(replay(t)[2]) for t in load_trajectories(("train", "validation", "test"))]))
        else:
            cols.append(show(a.rstrip("/").split("/")[-1], [checks(timeline_of_dir(m)) for m in sorted(glob.glob(f"{a}/*/meta.json"))]))
    keys = list(cols[0][1])
    print(f"{'rule':42s}" + "".join(f"{c[0][:18]:>20s}" for c in cols))
    print(f"{'(pieces)':42s}" + "".join(f"{c[2]:>20d}" for c in cols))
    for k in keys:
        print(f"{k:42s}" + "".join(f"{100 * c[1].get(k, float('nan')):>19.0f}%" for c in cols))
