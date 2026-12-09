"""Stage 3: Anticipatory-Interleaved 16th-Note Diminution Transformer.

Elaborates a beat-level contrapuntal skeleton (from Stage 2 or Bach oracle) into
full 16th-note counterpoint by interleaving upcoming bar skeletons directly
into the causal token stream:

    [PREFIX + SUBJ]
    [SKEL bar 1] [SKEL bar 2] -> [MUSIC bar 1]
                 [SKEL bar 3] -> [MUSIC bar 2]
                 [SKEL bar 4] -> [MUSIC bar 3]

To prevent any off-by-one coordinate misalignment across [SKEL] / [MUSIC]
boundaries, every position `i` embeds:
  1. `cur_feats` (seg, voice, bar, beat, sub) of token `i` itself, plus
     `tok[i]` and `attr[i]` (so every [SKEL] token sits in the KV cache with
     its exact (bar, beat, voice, pitch, attr) key), AND
  2. `next_feats` (voice, bar, beat, sub, prog, role, pnote, epc, key,
     next_key, to_key, to_cad, cad_key, pedal) describing token `i + 1`
     being predicted.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .encode import FEATURES
from .model import Block
from .rhythm_roles import N_RHYTHM_ROLES
from .skeleton import N_ATTRS

SEG_SKEL = 4  # encode.SEG uses 1=prefix, 2=subject, 3=music; 4=skeleton

CUR_FEATURES = {
    "seg": 5,
    "voice": FEATURES["voice"],
    "bar": FEATURES["bar"],
    "beat": FEATURES["beat"],
    "sub": FEATURES["sub"],
}

NEXT_FEATURES = {
    "voice": FEATURES["voice"],
    "bar": FEATURES["bar"],
    "beat": FEATURES["beat"],
    "sub": FEATURES["sub"],
    "prog": FEATURES["prog"],
    "role": FEATURES["role"],
    "pnote": FEATURES["pnote"],
    "epc": FEATURES["epc"],
    "key": FEATURES["key"],
    "next_key": FEATURES["next_key"],
    "to_key": FEATURES["to_key"],
    "to_cad": FEATURES["to_cad"],
    "cad_key": FEATURES["cad_key"],
    "pedal": FEATURES["pedal"],
}

NEXT_FEATURES_RROLE = {
    **NEXT_FEATURES,
    "rhythm_role": N_RHYTHM_ROLES,
}


class DiminutionGenerator(nn.Module):
    def __init__(self, vocab: int, d: int = 512, layers: int = 10, heads: int = 8,
                 ctx: int = 3072, drop: float = 0.2,
                 cur_features: dict | None = None,
                 next_features: dict | None = None,
                 n_attrs: int = N_ATTRS):
        super().__init__()
        self.voice_order = "top_down"
        self.ctx = ctx
        self.d = d
        self.n_attrs = n_attrs
        self.tok = nn.Embedding(vocab, d)
        self.attr_emb = nn.Embedding(n_attrs, d)
        self.pos = nn.Embedding(ctx, d)
        self.cur_feat = nn.ModuleDict({
            k: nn.Embedding(n, d) for k, n in (cur_features or CUR_FEATURES).items()
        })
        self.next_feat = nn.ModuleDict({
            k: nn.Embedding(n, d) for k, n in (next_features or NEXT_FEATURES).items()
        })
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, attr_in: torch.Tensor,
                cur_fx: dict[str, torch.Tensor],
                next_fx: dict[str, torch.Tensor]) -> torch.Tensor:
        b, t = idx.shape
        x = self.tok(idx) + self.attr_emb(attr_in) + self.pos(torch.arange(t, device=idx.device))
        for k, emb in self.cur_feat.items():
            if k in cur_fx:
                x = x + emb(cur_fx[k])
        for k, emb in self.next_feat.items():
            if k in next_fx:
                x = x + emb(next_fx[k])
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))

    def forward_kv(self, idx: torch.Tensor, attr_in: torch.Tensor,
                   cur_fx: dict[str, torch.Tensor],
                   next_fx: dict[str, torch.Tensor],
                   pos_offset: int = 0, past_kv: list | None = None):
        """Incremental KV-cached forward returning (logits, new_past_kv)."""
        b, t = idx.shape
        pos = torch.arange(pos_offset, pos_offset + t, device=idx.device)
        x = self.tok(idx) + self.attr_emb(attr_in) + self.pos(pos)
        for k, emb in self.cur_feat.items():
            if k in cur_fx:
                x = x + emb(cur_fx[k])
        for k, emb in self.next_feat.items():
            if k in next_fx:
                x = x + emb(next_fx[k])
        new_kv = []
        for li, blk in enumerate(self.blocks):
            x, kv = blk.forward_kv(x, None if past_kv is None else past_kv[li])
            new_kv.append(kv)
        return self.head(self.ln(x)), new_kv


def load_diminution_model(path: Path, dev: str = "cuda"):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = ck["config"]["model"]
    model = DiminutionGenerator(
        len(ck["vocab"]), m["d"], m["layers"], m["heads"],
        m["ctx"], 0.0, ck.get("cur_features"), ck.get("next_features"),
        ck.get("n_attrs", N_ATTRS),
    ).to(dev)
    model.voice_order = ck["config"].get("voice_order", "top_down")
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck
