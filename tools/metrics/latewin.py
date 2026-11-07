"""Perplexity on the late part of long held-out pieces (steps past the note
model's context, where a sliding window has lost the opening), with and
without the memory window.  Usage: latewin.py MODEL[:mem] ...
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, "src")
from fugue_data.generator.encode import load_corpus
from fugue_data.generator.sample import load_model
from fugue_data.generator.train import build_sequence, collate
from pathlib import Path

ROOT = Path(".").resolve()
pieces = [p for p in load_corpus(ROOT, baroque=True, labels=True) if p["split"] in ("validation", "test")]
for arg in sys.argv[1:]:
    path, _, m = arg.partition(":")
    model, ck = load_model(ROOT / path, "cuda")
    mem = float(m) if m else model.mem
    ctx = model.ctx
    nll = n = 0.0
    nll_f = n_f = 0.0
    for p in pieces:
        nv = p["nv"]
        seq0, _, l0 = build_sequence(p, 0, ctx, 0, True)
        pre = int((~l0).sum())
        room = (ctx - pre) // nv - 1
        if p["n_steps"] <= room + 16:
            continue
        # score steps room..end in windows ending at each scored chunk
        for s_end in range(room + 64, p["n_steps"] + 64, 64):
            s_end = min(s_end, p["n_steps"])
            M = int(mem * (((ctx + 1 - pre) // nv) * nv) / nv) if mem else 0
            start = max(0, s_end - (room - M))
            seq, feats, loss = build_sequence(p, start, ctx, 0, True, mem=mem)
            # score only the last 64 steps
            idx = np.flatnonzero(loss)
            keep = idx[-64 * nv:]
            loss[:] = False
            loss[keep] = True
            x, fx, y = collate([(seq, feats, loss)], ctx, "cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x, fx)
            l = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum")
            nll += l.item(); n += int((y != -100).sum())
    print(f"{arg}: late-part ppl {np.exp(nll / n):.4f} over {int(n)} tokens (mem {mem})", flush=True)
