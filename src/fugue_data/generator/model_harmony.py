"""Stage 1.5 Neural Bach Phrase Chord Generator (`BachPhraseHarmonyNet`).

Architecture (v3 — Context + Key-Change Build-Up + Pedal Aware):
- Bidirectional Condition Encoder over `[prev_ctx (4 beats, pos=-4..-1), phrase (L beats, pos=0..L-1)]`:
  - Per-unit phrase scaffold: local key trajectory, mode, beat position,
    distance-to-cadence, **upcoming key lookahead (`next_key_rel`, `next_minor`,
    `dist_to_mod`)**, **pedal bass (`pedal_pc`)**, pinned melody/subject pitch
    classes (onset & weak subdivisions), previous-phrase 4-beat context
    (`is_ctx=1`), target end-key, target cadence (PAC/IAC/HC/DC/none), genre,
    and harmonic-richness bucket.
- Autoregressive Causal Chord Decoder (pre-norm TransformerDecoder with
  self-attention flowing seamlessly from the 4 preceding context chords
  `c_{-4..-1}` right into `c_0..c_{L-1}`, plus cross-attention to the full
  encoded scaffold).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .bach_phrase_dataset import N_STATES

BOS_CHORD = N_STATES        # 433
PAD_CHORD = N_STATES + 1    # 434
CHORD_VOCAB = N_STATES + 2  # 435
CTX_LEN = 4
MAX_PHRASE_LEN = 64
MAX_TOTAL_LEN = CTX_LEN + MAX_PHRASE_LEN


class BachPhraseHarmonyNet(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        enc_layers: int = 3,
        dec_layers: int = 4,
        dropout: float = 0.25,
        use_v3: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers
        self.dropout = dropout
        self.use_v3 = use_v3

        # Per-unit scaffold embeddings
        self.emb_key_rel = nn.Embedding(12, d_model)
        self.emb_minor = nn.Embedding(2, d_model)
        self.emb_beat_pos = nn.Embedding(16, d_model)
        self.emb_per_bar = nn.Embedding(16, d_model)
        self.emb_pos = nn.Embedding(MAX_TOTAL_LEN, d_model)
        self.emb_dist_end = nn.Embedding(MAX_PHRASE_LEN, d_model)
        self.emb_key_delta = nn.Embedding(12, d_model)

        # v3 features: explicit context flag, key-change lookahead, & pedal awareness
        if use_v3:
            self.emb_is_ctx = nn.Embedding(2, d_model)
            self.emb_next_key = nn.Embedding(12, d_model)
            self.emb_next_minor = nn.Embedding(2, d_model)
            self.emb_dist_mod = nn.Embedding(17, d_model)  # 0..15 beats, 16=none
            self.emb_pedal = nn.Embedding(13, d_model)     # 0=no pedal, 1..12=pc+1

        # Pinned subject/melody pitch classes (12-dim onset + 12-dim weak + 1 has_pinned)
        self.pin_proj = nn.Sequential(
            nn.Linear(25, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Phrase-global conditioning embeddings
        self.emb_prev_chord = nn.Embedding(CHORD_VOCAB, d_model)
        self.emb_end_key = nn.Embedding(12, d_model)
        self.emb_end_minor = nn.Embedding(2, d_model)
        self.emb_cadence = nn.Embedding(6, d_model)
        self.emb_genre = nn.Embedding(10, d_model)     # 0=any, 1..8 genres
        self.emb_richness = nn.Embedding(4, d_model)   # 0..2 buckets, 3=any

        self.enc_norm_in = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)

        # Causal chord decoder
        self.emb_chord = nn.Embedding(CHORD_VOCAB, d_model)
        self.dec_norm_in = nn.LayerNorm(d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_STATES)

    def encode_scaffold(
        self,
        key_rel: torch.Tensor,          # (B, L) long 0..11
        minor: torch.Tensor,            # (B, L) long 0..1
        beat_pos: torch.Tensor,         # (B, L) long 0..15
        per_bar: torch.Tensor,          # (B,) long 1..15
        lengths: torch.Tensor,          # (B,) long
        pin_onset: torch.Tensor,        # (B, L, 12) float
        pin_weak: torch.Tensor,         # (B, L, 12) float
        prev_chord: torch.Tensor,       # (B,) long 0..432
        end_key_rel: torch.Tensor,      # (B,) long 0..11
        end_minor: torch.Tensor,        # (B,) long 0..1
        cadence_id: torch.Tensor,       # (B,) long 0..4
        genre_id: torch.Tensor,         # (B,) long 0..8
        richness: torch.Tensor,         # (B,) long 0..3
        # v3 optional tensors:
        prev_chords: torch.Tensor | None = None,    # (B, 4) long
        prev_key_rel: torch.Tensor | None = None,   # (B, 4) long
        prev_minor: torch.Tensor | None = None,     # (B, 4) long
        prev_beat_pos: torch.Tensor | None = None,  # (B, 4) long
        prev_len: torch.Tensor | None = None,       # (B,) long 0..4
        next_key_rel: torch.Tensor | None = None,   # (B, L) long 0..11
        next_minor: torch.Tensor | None = None,     # (B, L) long 0..1
        dist_to_mod: torch.Tensor | None = None,    # (B, L) long 0..16
        pedal_pc: torch.Tensor | None = None,       # (B, L) long -1..11
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = key_rel.shape
        dev = key_rel.device
        pos_ph = torch.arange(L, device=dev).unsqueeze(0).expand(B, L).clamp(max=MAX_PHRASE_LEN - 1)
        ph_pad = pos_ph >= lengths.unsqueeze(1)
        dist_end = (lengths.unsqueeze(1) - 1 - pos_ph).clamp(min=0, max=MAX_PHRASE_LEN - 1)

        key_delta = torch.zeros_like(key_rel)
        if L > 1:
            key_delta[:, 1:] = (key_rel[:, 1:] - key_rel[:, :-1]) % 12

        has_pin = ((pin_onset.sum(dim=-1, keepdim=True) + pin_weak.sum(dim=-1, keepdim=True)) > 0).float()
        pin_feat = torch.cat([pin_onset, pin_weak, has_pin], dim=-1)

        g_emb = (
            self.emb_prev_chord(prev_chord)
            + self.emb_end_key(end_key_rel)
            + self.emb_end_minor(end_minor)
            + self.emb_cadence(cadence_id)
            + self.emb_genre(genre_id)
            + self.emb_richness(richness)
            + self.emb_per_bar(per_bar.clamp(0, 15))
        ).unsqueeze(1)

        pos_idx_ph = (pos_ph + CTX_LEN) if self.use_v3 else pos_ph
        x_ph = (
            self.emb_key_rel(key_rel.clamp(0, 11))
            + self.emb_minor(minor.clamp(0, 1))
            + self.emb_beat_pos(beat_pos.clamp(0, 15))
            + self.emb_pos(pos_idx_ph)
            + self.emb_dist_end(dist_end)
            + self.emb_key_delta(key_delta)
            + self.pin_proj(pin_feat)
            + g_emb
        )

        if not self.use_v3:
            x_ph = self.enc_norm_in(x_ph)
            h_enc = self.encoder(x_ph, src_key_padding_mask=ph_pad)
            return h_enc, ph_pad

        # Add v3 phrase-position lookahead & pedal embeddings
        if next_key_rel is None:
            next_key_rel = torch.zeros_like(key_rel)
        if next_minor is None:
            next_minor = minor
        if dist_to_mod is None:
            dist_to_mod = torch.full_like(key_rel, 16)
        if pedal_pc is None:
            pedal_pc = torch.full_like(key_rel, -1)

        x_ph = (
            x_ph
            + self.emb_is_ctx(torch.zeros((B, L), dtype=torch.long, device=dev))
            + self.emb_next_key(next_key_rel.clamp(0, 11))
            + self.emb_next_minor(next_minor.clamp(0, 1))
            + self.emb_dist_mod(dist_to_mod.clamp(0, 16))
            + self.emb_pedal((pedal_pc + 1).clamp(0, 12))
        )

        # Build the 4 preceding context slots (pos_idx = 0..3, right-aligned)
        if prev_chords is None:
            prev_chords = torch.zeros((B, CTX_LEN), dtype=torch.long, device=dev)
        if prev_key_rel is None:
            prev_key_rel = torch.zeros((B, CTX_LEN), dtype=torch.long, device=dev)
        if prev_minor is None:
            prev_minor = torch.zeros((B, CTX_LEN), dtype=torch.long, device=dev)
        if prev_beat_pos is None:
            prev_beat_pos = torch.zeros((B, CTX_LEN), dtype=torch.long, device=dev)
        if prev_len is None:
            prev_len = torch.zeros((B,), dtype=torch.long, device=dev)

        ctx_idx = torch.arange(CTX_LEN, device=dev).unsqueeze(0).expand(B, CTX_LEN)
        ctx_pad = ctx_idx < (CTX_LEN - prev_len.unsqueeze(1))  # True where no preceding beat exists

        x_ctx = (
            self.emb_chord(prev_chords.clamp(0, CHORD_VOCAB - 1))
            + self.emb_key_rel(prev_key_rel.clamp(0, 11))
            + self.emb_minor(prev_minor.clamp(0, 1))
            + self.emb_beat_pos(prev_beat_pos.clamp(0, 15))
            + self.emb_pos(ctx_idx)
            + self.emb_is_ctx(torch.ones((B, CTX_LEN), dtype=torch.long, device=dev))
            + g_emb
        )

        x_all = self.enc_norm_in(torch.cat([x_ctx, x_ph], dim=1))
        pad_all = torch.cat([ctx_pad, ph_pad], dim=1)
        h_enc = self.encoder(x_all, src_key_padding_mask=pad_all)
        return h_enc, pad_all

    def decode_from_enc(
        self,
        h_enc: torch.Tensor,          # (B, C+L_full, D)
        pad_mask: torch.Tensor,       # (B, C+L_full)
        chord_in: torch.Tensor,       # (B, T) long (T <= C+L_full)
    ) -> torch.Tensor:
        B, T = chord_in.shape
        dev = chord_in.device
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T).clamp(max=MAX_TOTAL_LEN - 1)
        y = self.dec_norm_in(self.emb_chord(chord_in) + h_enc[:, :T, :] + self.emb_pos(pos))
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=dev)
        tgt_pad = pad_mask[:, :T].to(dtype=y.dtype).masked_fill(pad_mask[:, :T], float("-inf"))
        mem_pad = pad_mask.to(dtype=y.dtype).masked_fill(pad_mask, float("-inf"))
        h = self.decoder(
            tgt=y,
            memory=h_enc,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=mem_pad,
        )
        return self.head(self.out_norm(h))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h_enc, pad_mask = self.encode_scaffold(
            key_rel=batch["key_rel"],
            minor=batch["minor"],
            beat_pos=batch["beat_pos"],
            per_bar=batch["per_bar"],
            lengths=batch["lengths"],
            pin_onset=batch["pin_onset"],
            pin_weak=batch["pin_weak"],
            prev_chord=batch["prev_chord"],
            end_key_rel=batch["end_key_rel"],
            end_minor=batch["end_minor"],
            cadence_id=batch["cadence_id"],
            genre_id=batch["genre_id"],
            richness=batch["richness"],
            prev_chords=batch.get("prev_chords"),
            prev_key_rel=batch.get("prev_key_rel"),
            prev_minor=batch.get("prev_minor"),
            prev_beat_pos=batch.get("prev_beat_pos"),
            prev_len=batch.get("prev_len"),
            next_key_rel=batch.get("next_key_rel"),
            next_minor=batch.get("next_minor"),
            dist_to_mod=batch.get("dist_to_mod"),
            pedal_pc=batch.get("pedal_pc"),
        )
        logits = self.decode_from_enc(h_enc, pad_mask, batch["chord_in"])
        return logits[:, CTX_LEN:, :] if self.use_v3 else logits

    def config(self) -> dict:
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "enc_layers": self.enc_layers,
            "dec_layers": self.dec_layers,
            "dropout": self.dropout,
            "n_states": N_STATES,
            "use_v3": self.use_v3,
            "ctx_len": CTX_LEN if self.use_v3 else 0,
        }
