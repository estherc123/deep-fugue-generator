"""Stage 2: Beat-Level Contrapuntal Skeleton Transformer.

Generates polyphonic beat-level counterpoint (Bass -> Soprano -> Inner voices)
conditioned on macro form features (key/area, cadences, pedals, sequence
markers, pinned subject entries) with a full-piece context window (ctx=2048
fits ~128 bars of 4-voice music).

At each (beat, voice) position, models the exact joint distribution:
    P(pitch, attr | history, plan) = P(pitch | h) * P(attr | h, emb(pitch))
where pitch in {REST, NOTE_ON_21..108} and attr in 1..6 encodes
(ON_BEAT / HELD_ACROSS_BEAT / OFF_BEAT) x (sustain / active).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block
from .skeleton import N_ATTRS, SKEL_FEATURES


class SkeletonGenerator(nn.Module):
    def __init__(self, vocab: int, d: int = 384, layers: int = 8, heads: int = 6,
                 ctx: int = 2048, drop: float = 0.2, features: dict | None = None,
                 n_attrs: int = N_ATTRS):
        super().__init__()
        self.ctx = ctx
        self.d = d
        self.n_attrs = n_attrs
        self.tok = nn.Embedding(vocab, d)
        self.attr_emb = nn.Embedding(n_attrs, d)
        self.pos = nn.Embedding(ctx, d)
        self.feat = nn.ModuleDict({
            k: nn.Embedding(n, d) for k, n in (features or SKEL_FEATURES).items()
        })
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head_pitch = nn.Linear(d, vocab, bias=False)
        self.head_pitch.weight = self.tok.weight
        # Conditioned attribute head: predicts (mode, act) given hidden state + chosen pitch
        self.head_attr = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, n_attrs),
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def hidden(self, idx: torch.Tensor, attr_in: torch.Tensor,
               feats: dict[str, torch.Tensor]) -> torch.Tensor:
        b, t = idx.shape
        x = self.tok(idx) + self.attr_emb(attr_in) + self.pos(torch.arange(t, device=idx.device))
        for k, emb in self.feat.items():
            if k in feats:
                x = x + emb(feats[k])
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.ln(x)

    def hidden_kv(self, idx: torch.Tensor, attr_in: torch.Tensor,
                  feats: dict[str, torch.Tensor], pos_offset: int = 0,
                  past_kv: list | None = None):
        """Incremental KV-cached forward returning (hidden, new_past_kv)."""
        b, t = idx.shape
        pos = torch.arange(pos_offset, pos_offset + t, device=idx.device)
        x = self.tok(idx) + self.attr_emb(attr_in) + self.pos(pos)
        for k, emb in self.feat.items():
            if k in feats:
                x = x + emb(feats[k])
        new_kv = []
        for li, blk in enumerate(self.blocks):
            x, kv = blk.forward_kv(x, None if past_kv is None else past_kv[li])
            new_kv.append(kv)
        return self.ln(x), new_kv

    def attr_logits(self, h: torch.Tensor, pitch_tok: torch.Tensor) -> torch.Tensor:
        """Attribute logits given final hidden state `h` and target/sampled pitch token."""
        p_emb = self.tok(pitch_tok.clamp(min=0))
        return self.head_attr(torch.cat([h, p_emb], dim=-1))

    def forward(self, idx: torch.Tensor, attr_in: torch.Tensor,
                feats: dict[str, torch.Tensor],
                target_pitch: torch.Tensor | None = None):
        h = self.hidden(idx, attr_in, feats)
        pitch_logits = self.head_pitch(h)
        if target_pitch is None:
            return pitch_logits, h
        a_logits = self.attr_logits(h, target_pitch)
        return pitch_logits, a_logits


def load_skeleton_model(path: Path, dev: str = "cuda"):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = ck["config"]["model"]
    model = SkeletonGenerator(
        len(ck["vocab"]), m["d"], m["layers"], m["heads"],
        m["ctx"], 0.0, ck.get("features"), ck.get("n_attrs", N_ATTRS),
    ).to(dev)
    model.load_state_dict(ck["state"])
    model.mem = ck["config"].get("memory", 0.0)
    model.eval()
    return model, ck
