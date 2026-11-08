"""Pacing ("rush") metrics: Bach's WTC vs composed sets.

Per piece:
- expo_gap: bars of free counterpoint (codetta) between one exposition entry's
  end and the next entry's start (negative = overlap), mean over joins;
- expo_long: share of joins with a codetta of at least one bar;
- expo_len: exposition length in subject lengths (nv = no codettas at all);
- density: non-stretto entries after the exposition per 8 bars;
- keys: key-area changes (including the return home);
- bars_per_key: piece bars / (key changes + 1);
- seq: share of bars after the exposition with a detected melodic sequence in
  some voice (sequences.find_sequences, same detector on both);
- seq_free: the same, over bars with no subject entry sounding.

Usage: pace.py bach | DIR...
"""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from fugue_data.generator.sequences import sequence_roles, NONE

WTC = ("bach_wtc1", "bach_wtc2")


def piece(grid, ents, bar, beat, S, nv, key_changes):
    """ents: [(start, end, voice, kind)] sorted by start"""
    firsts, expo = set(), []
    for e in ents:
        if e[2] not in firsts:
            firsts.add(e[2]); expo.append(e)
        if len(firsts) == nv:
            break
    if len(expo) < nv:
        return None
    gaps = [(b[0] - a[1]) / bar for a, b in zip(expo, expo[1:])]
    x_end = max(e[1] for e in expo)
    mid = [e for e in ents if e not in expo and e[0] >= expo[-1][0]]
    n = len(grid)
    rest_bars = max(1e-9, (n - x_end) / bar)
    dens = sum(1 for e in mid if e[3] != "stretto") / rest_bars * 8
    roles = sequence_roles(grid, beat)
    inseq = (roles != NONE).any(axis=1)
    sounding = np.zeros(n, dtype=bool)
    for e in ents:
        sounding[e[0]:e[1]] = True
    nb = n // bar
    bseq = np.array([inseq[i * bar:(i + 1) * bar].mean() > 0.5 for i in range(nb)])
    bsub = np.array([sounding[i * bar:(i + 1) * bar].mean() > 0.5 for i in range(nb)])
    xb = int(np.ceil(x_end / bar))
    post = np.arange(nb) >= xb
    seq = bseq[post].mean() if post.any() else np.nan
    free = post & ~bsub
    seq_free = bseq[free].mean() if free.any() else np.nan
    return dict(expo_gap=np.mean(gaps), expo_long=np.mean([g >= 1 for g in gaps]),
                expo_len=(x_end - expo[0][0]) / S, density=dens, keys=key_changes,
                bars_per_key=nb / (key_changes + 1), seq=seq, seq_free=seq_free,
                free_share=free.sum() / max(1, post.sum()))


def bach():
    from fugue_data.generator.decisions import load_trajectories
    from fugue_data.generator.encode import load_corpus
    grids = {p["piece_id"]: p for p in load_corpus(Path("."), detect_entries=False)
             if p["piece_id"].startswith(WTC)}
    rows = []
    for t in load_trajectories(("train", "validation", "test")):
        if t["piece_id"] not in grids:
            continue
        g = grids[t["piece_id"]]["grid"]
        ents, keys, cur = [], 0, None
        for d in t["decisions"]:
            if d["op"] == "ENTRY":
                e = d["_e"]; ents.append((e["start"], e["end"], d["voice"], d["kind"]))
            if d["op"] == "AREA":
                if cur is not None and d["key"] != cur:
                    keys += 1
                cur = d["key"]
        num, den = t["meter"]
        beat = t["bar"] // (num // 3) if den == 8 and num % 3 == 0 else t["bar"] // num
        r = piece(g, sorted(ents), t["bar"], max(1, beat), t["subject_steps"], t["nv"], keys)
        if r:
            rows.append(r)
    show("Bach WTC", rows)


def comp(d):
    rows = []
    for m in sorted(glob.glob(f"{d}/*/meta.json")):
        f = json.load(open(m))["form"]
        g = np.load(m.replace("meta.json", "generated_1.npy"))
        S = f["subject_steps"]
        ents = sorted((e["start"], e["start"] + S, e["voice"], e["kind"]) for e in f["entries"])
        if f.get("areas"):
            ks = [a[1] for a in f["areas"]]
            kc = sum(1 for a, b in zip(ks, ks[1:]) if a != b)
        else:
            kc = len(f.get("keys") or []) + 1
        r = piece(g, ents, f["bar"], f["beat"], S, f["nv"], kc)
        if r:
            rows.append(r)
    show(d.rstrip("/").split("/")[-1], rows)


def show(name, rows):
    ks = list(rows[0])
    print(f"{name:24s} n={len(rows):2d} " + "  ".join(
        f"{k} {np.nanmean([r[k] for r in rows]):.2f}" for k in ks))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        bach() if a == "bach" else comp(a)
