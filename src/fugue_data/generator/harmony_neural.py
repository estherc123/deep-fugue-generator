"""Stage 1.5 Neural Bach Phrase Chord Generator — v3 inference & Stage 1 drop-in.

Supports both v1/v2 and v3 (`use_v3=True`) checkpoints:
- True 4-beat preceding context (`pos = -4..-1`) across every phrase seam
- Piece-wide key-change lookahead (`next_key_rel`, `next_minor`, `dist_to_mod`)
- Explicit pedal bass awareness (`pedal_pc`)
- Entry-aware phrase splitting (never cuts mid-subject!) & adaptive section richness
  (`richness=1` on subject entries, `richness=2` on modulating episodes)
- Seam `bass_smooth` continuity at `idx == 0` + anti-stall harmonic rhythm cap
  (no whole-bar `dim7`/`dom7` stalls!)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import harmony as legacy_h
from .bach_phrase_dataset import (
    CAD_TO_ID,
    GENRE_NAMES,
    N_INVS,
    N_STATES,
    id_to_state,
    remap_state_key,
)
from .labels import QUALS
from .model_harmony import BOS_CHORD, CTX_LEN, MAX_PHRASE_LEN, PAD_CHORD, BachPhraseHarmonyNet

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CKPT = ROOT / "data" / "models" / "harmony_bach_v3.pt"

_CACHE: dict[tuple[str, str], tuple[BachPhraseHarmonyNet, dict]] = {}
_GENRE_STR_TO_ID = {v: k for k, v in GENRE_NAMES.items()}
_TENSE_QUALS = frozenset({"dim", "dim7", "hdim7", "dom7", "aug"})

# Precompute chord pitch-class sets, bass pitch classes, qualities, and legacy IDs
_STATE_PCS_REL: list[frozenset[int]] = [frozenset()] * N_STATES
_STATE_BASS_REL: np.ndarray = np.full(N_STATES, -1, dtype=np.int16)
_STATE_QUAL: list[str | None] = [None] * N_STATES
_STATE_ROOT_REL: np.ndarray = np.full(N_STATES, -1, dtype=np.int16)
_STATE_INV: np.ndarray = np.zeros(N_STATES, dtype=np.int16)
_STATE_IS_TENSE: np.ndarray = np.zeros(N_STATES, dtype=bool)
_STATE_LEGACY_ID: np.ndarray = np.full(N_STATES, legacy_h.SIDX[None], dtype=np.int32)

for _sid in range(1, N_STATES):
    _st = id_to_state(_sid)
    if _st is None:
        continue
    _r, _q, _inv = _st
    _tones = QUALS[_q]
    _STATE_PCS_REL[_sid] = frozenset((_r + t) % 12 for t in _tones)
    _STATE_BASS_REL[_sid] = (_r + _tones[min(_inv, len(_tones) - 1)]) % 12
    _STATE_QUAL[_sid] = _q
    _STATE_ROOT_REL[_sid] = _r
    _STATE_INV[_sid] = _inv
    _STATE_IS_TENSE[_sid] = (_q in _TENSE_QUALS)
    _STATE_LEGACY_ID[_sid] = legacy_h.SIDX[(_r, _q, 1 if _inv >= 1 else 0)]


def load_neural_harmony(ckpt_path: str | Path = DEFAULT_CKPT, device: str | None = None) -> tuple[BachPhraseHarmonyNet, dict]:
    p = str(Path(ckpt_path).resolve())
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (p, dev)
    if key not in _CACHE:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = BachPhraseHarmonyNet(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            enc_layers=cfg["enc_layers"],
            dec_layers=cfg["dec_layers"],
            dropout=cfg.get("dropout", 0.14),
            use_v3=bool(cfg.get("use_v3", False)),
        )
        model.load_state_dict(ck["model_state"])
        model.eval().to(dev)
        _CACHE[key] = (model, ck)
    return _CACHE[key]


def _legacy_allowed_to_mask(allowed_legacy: set[int] | None) -> np.ndarray | None:
    if allowed_legacy is None:
        return None
    mask = np.zeros(N_STATES, dtype=bool)
    for sid in range(1, N_STATES):
        if int(_STATE_LEGACY_ID[sid]) in allowed_legacy:
            mask[sid] = True
    if legacy_h.SIDX[None] in allowed_legacy:
        mask[0] = True
    return mask if mask.any() else None


def _fixed_bass_mask(allowed, bass_rel):
    """Keep the planned chord family where a different inversion fits the bass."""
    exact = _STATE_BASS_REL == bass_rel
    if allowed is None:
        return exact
    if (allowed & exact).any():
        return allowed & exact
    # The cadence or sequence may prescribe the right chord in a different
    # inversion. Retain its root and quality before considering other chords.
    families = np.repeat(allowed[1:].reshape(-1, N_INVS).any(axis=1), N_INVS)
    compatible = exact & np.r_[False, families]
    return compatible if compatible.any() else exact


def _unit_emission_bias(
    kt: int,
    minor: bool,
    fixed_pcs: set[int],
    weak_pcs: set[int],
    seventh_bonus: float = 0.0,
) -> np.ndarray:
    bias = np.zeros(N_STATES, dtype=np.float32)
    bias[0] = -1e4

    voc = legacy_h.VOCAB["minor" if minor else "major"]
    for sid in range(1, N_STATES):
        r = int(_STATE_ROOT_REL[sid])
        q = _STATE_QUAL[sid]
        if q not in voc.get(r, ()):
            bias[sid] -= 2.4
        elif minor and r == 7 and q == "min":
            bias[sid] -= 1.0
        if seventh_bonus > 0.0 and q in legacy_h.SEVENTH_SHARE:
            bias[sid] += float(seventh_bonus * legacy_h.SEVENTH_SHARE[q])

    if not fixed_pcs and not weak_pcs:
        return bias

    fix_rel = {(p - kt) % 12 for p in fixed_pcs}
    wk_rel = {(p - kt) % 12 for p in weak_pcs}
    log_nct = float(np.log(legacy_h.EMIT_NCT))
    log_wnct = float(np.log(legacy_h.EMIT_WEAK_NCT))

    all_rel = fix_rel | wk_rel
    for sid in range(1, N_STATES):
        pcs = _STATE_PCS_REL[sid]
        for pc in fix_rel:
            if pc not in pcs:
                bias[sid] += log_nct
                if any((pc - c) % 12 in (1, 11) for c in pcs):
                    bias[sid] += legacy_h.CHROM_CLASH * 0.65
        for pc in wk_rel:
            if pc not in pcs:
                bias[sid] += log_wnct
        # In minor keys, never place a raised-7th chord (V / V7 / vii° containing #7)
        # over a beat where the pinned subject sounds b3 (creating a III+ augmented triad
        # clash #7+b3, e.g. D# against G in E minor!) or natural-7 (cross-relation #7 vs b7)!
        if minor and (11 in pcs):
            if 3 in all_rel:
                bias[sid] -= 4.5
            if 10 in all_rel:
                bias[sid] -= 3.0
    return bias


def _compute_key_lookahead(keys: list[tuple[int, bool]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piece-wide forward scan for upcoming key changes (sees across phrase seams!)."""
    n_u = len(keys)
    next_k_rel = np.zeros(n_u, dtype=np.int64)
    next_m = np.zeros(n_u, dtype=np.int64)
    dist_m = np.full(n_u, 16, dtype=np.int64)
    if n_u == 0:
        return next_k_rel, next_m, dist_m

    cur_nk, cur_nm, cur_d = keys[-1][0], int(bool(keys[-1][1])), 16
    for u in range(n_u - 1, -1, -1):
        kt, km = keys[u][0], int(bool(keys[u][1]))
        if u + 1 < n_u and (keys[u + 1][0], int(bool(keys[u + 1][1]))) != (kt, km):
            cur_nk, cur_nm, cur_d = keys[u + 1][0], int(bool(keys[u + 1][1])), 1
        elif cur_d < 16:
            cur_d = min(16, cur_d + 1)
        if cur_d < 16:
            next_k_rel[u] = (cur_nk - kt) % 12
            next_m[u] = cur_nm
            dist_m[u] = cur_d
        else:
            next_k_rel[u] = 0
            next_m[u] = km
            dist_m[u] = 16
    return next_k_rel, next_m, dist_m


def _infer_phrase_bounds(
    n_units: int,
    keys: list[tuple[int, bool]],
    allowed: list[set[int] | None] | None,
    per_bar_units: int,
    phrase_bounds: list[tuple[int, int, str]] | None = None,
    entry_busy: np.ndarray | None = None,
    section_starts: set[int] | None = None,
) -> list[tuple[int, int, str]]:
    """Split [0, n_units) into clean 8..34-unit phrases WITHOUT cutting mid-subject."""

    def split_span(s: int, e: int, ct: str) -> list[tuple[int, int, str]]:
        out = []
        while e - s > 34:
            target = s + min(24, max(12, (e - s) // 2))
            # Search candidate cut points in [s+8, e-8] preferring:
            # 1) NOT inside a forced subject/answer entry (entry_busy == False)
            # 2) Stage 1 section boundary (section_starts)
            # 3) Barline (u % per_bar_units == 0)
            best_u = None
            best_cost = 1e9
            for u in range(s + 8, e - 7):
                cost = abs(u - target) * 0.25
                if entry_busy is not None and bool(entry_busy[u]):
                    cost += 40.0  # never slice mid-subject if a clean boundary exists!
                if section_starts and u in section_starts:
                    cost -= 6.0
                if per_bar_units > 1 and (u % per_bar_units == 0):
                    cost -= 3.0
                if cost < best_cost:
                    best_cost = cost
                    best_u = u
            if best_u is None or best_u <= s + 5 or best_u >= e - 5:
                break
            out.append((s, best_u, "none"))
            s = best_u
        if e > s:
            out.append((s, e, ct))
        return out

    if phrase_bounds:
        out = []
        for s, e, ct in phrase_bounds:
            s = max(0, min(n_units, int(s)))
            e = max(s, min(n_units, int(e)))
            out.extend(split_span(s, e, ct))
        if out:
            return out

    return split_span(0, n_units, "PAC")


@torch.no_grad()
def plan_chords_neural(
    n_units: int,
    keys: list[tuple[int, bool]],
    fixed_notes: list[set[int]],
    allowed: list[set[int] | None] | None,
    rng: np.random.Generator,
    *,
    ckpt_path: str | Path = DEFAULT_CKPT,
    temperature: float = 0.88,
    top_p: float = 0.92,
    weak_notes: list[set[int]] | None = None,
    seventh_bonus: float = 0.0,
    per_bar_units: int = 4,
    bass_smooth: float = 1.0,
    phrase_bounds: list[tuple[int, int, str]] | None = None,
    genre: str = "any",
    richness: int = 2,
    adaptive_richness: bool = True,
    pedal_pcs: list[int] | None = None,
    pinned_bass: np.ndarray | None = None,
    entry_busy: np.ndarray | None = None,
    section_starts: set[int] | None = None,
    n_candidates: int = 16,
) -> list[tuple[int, str, int] | None]:
    """Sample full-fugue chord progression phrase-by-phrase using `BachPhraseHarmonyNet`."""
    model, _ = load_neural_harmony(ckpt_path)
    use_v3 = bool(getattr(model, "use_v3", False))
    dev = next(model.parameters()).device
    genre_id = _GENRE_STR_TO_ID.get(genre, 0)
    K = max(1, int(n_candidates))
    wk_all = weak_notes if weak_notes is not None else [set() for _ in range(n_units)]

    # Piece-wide key-change lookahead & pedal array (crosses phrase seams!)
    next_k_all, next_m_all, dist_m_all = _compute_key_lookahead(keys)
    if pedal_pcs is not None and len(pedal_pcs) == n_units:
        ped_arr_all = np.array(pedal_pcs, dtype=np.int64)
    else:
        ped_arr_all = np.full(n_units, -1, dtype=np.int64)

    bounds = _infer_phrase_bounds(
        n_units, keys, allowed, per_bar_units, phrase_bounds,
        entry_busy=entry_busy, section_starts=section_starts,
    )
    result_ids = [0] * n_units

    g_torch = torch.Generator(device=dev)
    g_torch.manual_seed(int(rng.integers(0, 2**31 - 1)))

    for p_start, p_end, cad_str in bounds:
        L = p_end - p_start
        if L <= 0:
            continue
        if L > MAX_PHRASE_LEN:
            L = MAX_PHRASE_LEN
            p_end = p_start + L

        t0 = keys[p_start][0]
        # Build true 4-beat context trajectory from the preceding chosen chords!
        c_start = max(0, p_start - CTX_LEN)
        p_len = p_start - c_start
        prev_chords = np.zeros(CTX_LEN, dtype=np.int64)
        prev_key_rel = np.zeros(CTX_LEN, dtype=np.int64)
        prev_minor = np.zeros(CTX_LEN, dtype=np.int64)
        prev_beat_pos = np.zeros(CTX_LEN, dtype=np.int64)
        if p_len > 0:
            off = CTX_LEN - p_len
            for j, u_p in enumerate(range(c_start, p_start)):
                prev_chords[off + j] = int(result_ids[u_p])
                prev_key_rel[off + j] = (keys[u_p][0] - t0) % 12
                prev_minor[off + j] = int(bool(keys[u_p][1]))
                prev_beat_pos[off + j] = u_p % max(1, per_bar_units)
            prev_mapped = remap_state_key(int(result_ids[p_start - 1]), keys[p_start - 1][0], t0) if result_ids[p_start - 1] > 0 else 0
        else:
            prev_mapped = 0

        # Adaptive richness: stable/supportive (1) on subject-entry phrases, chromatic/adventurous (2) on episodes!
        if adaptive_richness and entry_busy is not None:
            entry_frac = float(entry_busy[p_start:p_end].mean()) if L > 0 else 0.0
            rich_id = 1 if entry_frac >= 0.45 else int(max(0, min(3, richness)))
        else:
            rich_id = int(max(0, min(3, richness)))

        key_rel = np.array([(keys[u][0] - t0) % 12 for u in range(p_start, p_end)], dtype=np.int64)
        minor_arr = np.array([int(bool(keys[u][1])) for u in range(p_start, p_end)], dtype=np.int64)
        beat_pos = np.array([u % max(1, per_bar_units) for u in range(p_start, p_end)], dtype=np.int64)
        nk_seg = next_k_all[p_start:p_end]
        nm_seg = next_m_all[p_start:p_end]
        dm_seg = dist_m_all[p_start:p_end]
        ped_seg = ped_arr_all[p_start:p_end]

        pin_on = np.zeros((L, 12), dtype=np.float32)
        pin_wk = np.zeros((L, 12), dtype=np.float32)
        emit_biases = []
        allow_masks = []
        for idx, u in enumerate(range(p_start, p_end)):
            kt, km = keys[u]
            f_pcs = fixed_notes[u] if u < len(fixed_notes) else set()
            w_pcs = wk_all[u] if u < len(wk_all) else set()
            for pc in f_pcs:
                pin_on[idx, (pc - kt) % 12] = 1.0
            for pc in w_pcs:
                pin_wk[idx, (pc - kt) % 12] = 1.0
            emit_biases.append(_unit_emission_bias(kt, bool(km), f_pcs, w_pcs, seventh_bonus=seventh_bonus))
            al_u = allowed[u] if (allowed is not None and u < len(allowed)) else None
            mask = _legacy_allowed_to_mask(al_u)
            if pinned_bass is not None and pinned_bass[u] >= 0:
                mask = _fixed_bass_mask(mask, (int(pinned_bass[u]) - kt) % 12)
            allow_masks.append(mask)

        t_kr = torch.from_numpy(key_rel).unsqueeze(0).to(dev)
        t_mn = torch.from_numpy(minor_arr).unsqueeze(0).to(dev)
        t_bp = torch.from_numpy(beat_pos).unsqueeze(0).to(dev)
        t_pb = torch.tensor([min(15, max(1, per_bar_units))], dtype=torch.long, device=dev)
        t_len = torch.tensor([L], dtype=torch.long, device=dev)
        t_pon = torch.from_numpy(pin_on).unsqueeze(0).to(dev)
        t_pwk = torch.from_numpy(pin_wk).unsqueeze(0).to(dev)
        t_prev = torch.tensor([prev_mapped], dtype=torch.long, device=dev)
        t_ek = torch.tensor([int(key_rel[-1])], dtype=torch.long, device=dev)
        t_em = torch.tensor([int(minor_arr[-1])], dtype=torch.long, device=dev)
        t_cad = torch.tensor([CAD_TO_ID.get(cad_str, 0)], dtype=torch.long, device=dev)
        t_gen = torch.tensor([genre_id], dtype=torch.long, device=dev)
        t_rch = torch.tensor([rich_id], dtype=torch.long, device=dev)

        enc_kwargs = {}
        if use_v3:
            enc_kwargs = {
                "prev_chords": torch.from_numpy(prev_chords).unsqueeze(0).to(dev),
                "prev_key_rel": torch.from_numpy(prev_key_rel).unsqueeze(0).to(dev),
                "prev_minor": torch.from_numpy(prev_minor).unsqueeze(0).to(dev),
                "prev_beat_pos": torch.from_numpy(prev_beat_pos).unsqueeze(0).to(dev),
                "prev_len": torch.tensor([p_len], dtype=torch.long, device=dev),
                "next_key_rel": torch.from_numpy(nk_seg).unsqueeze(0).to(dev),
                "next_minor": torch.from_numpy(nm_seg).unsqueeze(0).to(dev),
                "dist_to_mod": torch.from_numpy(dm_seg).unsqueeze(0).to(dev),
                "pedal_pc": torch.from_numpy(ped_seg).unsqueeze(0).to(dev),
            }

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_enc_1, pad_1 = model.encode_scaffold(
                t_kr, t_mn, t_bp, t_pb, t_len, t_pon, t_pwk,
                t_prev, t_ek, t_em, t_cad, t_gen, t_rch, **enc_kwargs,
            )
        h_enc = h_enc_1.expand(K, -1, -1).contiguous()
        pad_mask = pad_1.expand(K, -1).contiguous()

        # Prepare decoder input buffer (with CTX_LEN prefix slots for v3!)
        dec_off = CTX_LEN if use_v3 else 0
        chord_in = torch.full((K, dec_off + L), PAD_CHORD, dtype=torch.long, device=dev)
        if use_v3:
            if p_len > 0:
                off = CTX_LEN - p_len
                chord_in[:, off] = BOS_CHORD
                for j in range(1, p_len):
                    chord_in[:, off + j] = int(prev_chords[off + j - 1])
                chord_in[:, CTX_LEN] = int(prev_chords[CTX_LEN - 1])
            else:
                chord_in[:, CTX_LEN] = BOS_CHORD
        else:
            chord_in[:, 0] = BOS_CHORD

        chosen = np.zeros((K, L), dtype=np.int64)
        cand_lp = np.zeros(K, dtype=np.float64)

        for idx in range(L):
            u_abs = p_start + idx
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                logits_all = model.decode_from_enc(h_enc, pad_mask, chord_in[:, :dec_off + idx + 1])
            logits = logits_all[:, -1, :].float()  # (K, N_STATES)

            raw_lp = torch.log_softmax(logits, dim=-1)
            eb = torch.from_numpy(emit_biases[idx]).to(dev)
            logits = logits + eb.unsqueeze(0)

            am = allow_masks[idx]
            if am is not None:
                logits[:, ~torch.from_numpy(am).to(dev)] = float("-inf")
            else:
                logits[:, 0] = float("-inf")

            # Bass smoothness (INCLUDING RIGHT ACROSS THE PHRASE SEAM idx == 0!)
            # + Anti-stall harmonic rhythm guard (no 3-4 beat dim7/dom7 stalls!)
            if u_abs > 0:
                kt_cur = keys[u_abs][0]
                kt_prev = keys[u_abs - 1][0]
                is_ped = ped_seg[idx] >= 0
                for k_i in range(K):
                    prev_sid = int(chosen[k_i, idx - 1]) if idx > 0 else int(result_ids[u_abs - 1])
                    if prev_sid > 0 and _STATE_BASS_REL[prev_sid] >= 0:
                        if bass_smooth > 0.0:
                            prev_b_abs = (kt_prev + int(_STATE_BASS_REL[prev_sid])) % 12
                            cur_b_abs = (kt_cur + _STATE_BASS_REL) % 12
                            bd = (cur_b_abs - prev_b_abs) % 12
                            b_adj = np.zeros(N_STATES, dtype=np.float32)
                            # Stronger smoothness right across the phrase seam!
                            w_b = (0.75 if idx == 0 else 0.45) * bass_smooth
                            b_adj[(bd == 1) | (bd == 2) | (bd == 10) | (bd == 11)] += w_b
                            b_adj[(bd == 3) | (bd == 6)] -= 0.40 * bass_smooth
                            # Bach 4/2 (3rd inversion, 7th in bass!) MUST resolve down by step (e.g. V42 -> I6)!
                            if int(_STATE_INV[prev_sid]) == 3:
                                b_adj[(bd == 10) | (bd == 11)] += 2.6  # bass steps DOWN (-2 or -1 st)
                                b_adj[(bd != 0) & (bd != 10) & (bd != 11)] -= 2.8
                            logits[k_i] += torch.from_numpy(b_adj).to(dev)

                        # Count consecutive identical absolute chords right before u_abs
                        run_len = 0
                        prev_abs_r = (kt_prev + int(_STATE_ROOT_REL[prev_sid])) % 12
                        prev_q = _STATE_QUAL[prev_sid]
                        for back in range(1, 5):
                            ub = u_abs - back
                            if ub < 0:
                                break
                            sid_b = int(chosen[k_i, idx - back]) if idx - back >= 0 else int(result_ids[ub])
                            if sid_b <= 0:
                                break
                            if ((keys[ub][0] + int(_STATE_ROOT_REL[sid_b])) % 12 == prev_abs_r
                                    and _STATE_QUAL[sid_b] == prev_q):
                                run_len += 1
                            else:
                                break
                        if run_len >= 2 and not is_ped:
                            same_sid = remap_state_key(prev_sid, kt_prev, kt_cur)
                            if same_sid > 0:
                                # Hard-deter stalled dim7/dom7/hdim7 chords (>2 beats) & gently deter triad stalls
                                pen = 4.5 if _STATE_IS_TENSE[prev_sid] else (1.5 if run_len == 2 else 3.2)
                                # Also penalize any inversion of the exact same tense chord!
                                if _STATE_IS_TENSE[prev_sid]:
                                    r_cur = (prev_abs_r - kt_cur) % 12
                                    for inv_c in range(4):
                                        s_c = 1 + (r_cur * 9 + legacy_h.QUAL_NAMES.index(prev_q)) * 4 + inv_c
                                        if s_c < N_STATES:
                                            logits[k_i, s_c] -= pen
                                else:
                                    logits[k_i, same_sid] -= pen

                        # Anti-harmonic-ping-pong: deter X -> Y -> X -> Y (e.g. B7 -> Em -> B7 -> Em)!
                        if u_abs >= 3 and not is_ped:
                            def _abs_rq(u_q):
                                sid_q = int(chosen[k_i, u_q - p_start]) if u_q >= p_start else int(result_ids[u_q])
                                if sid_q <= 0:
                                    return None
                                return ((keys[u_q][0] + int(_STATE_ROOT_REL[sid_q])) % 12, _STATE_QUAL[sid_q])
                            c1 = _abs_rq(u_abs - 1)
                            c2 = _abs_rq(u_abs - 2)
                            c3 = _abs_rq(u_abs - 3)
                            if c1 is not None and c2 is not None and c3 is not None and c1 != c2 and c1 == c3:
                                # Already have c2 -> c1 -> c2? Wait: u-3=c3, u-2=c2, u-1=c1 with c1==c3 => c1 -> c2 -> c1!
                                # Strongly penalize returning to c2 right now!
                                r_ban = (c2[0] - kt_cur) % 12
                                q_idx = legacy_h.QUAL_NAMES.index(c2[1])
                                for inv_c in range(4):
                                    s_c = 1 + (r_ban * 9 + q_idx) * 4 + inv_c
                                    if s_c < N_STATES:
                                        logits[k_i, s_c] -= 3.8

            scaled = logits / max(0.15, float(temperature))
            probs = torch.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sp, si = torch.sort(probs, dim=-1, descending=True)
                cs = torch.cumsum(sp, dim=-1)
                drop = cs - sp > top_p
                sp = sp.masked_fill(drop, 0.0)
                sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                pick_pos = torch.multinomial(sp, 1, generator=g_torch).squeeze(-1)
                pick = si.gather(1, pick_pos.unsqueeze(-1)).squeeze(-1)
            else:
                pick = torch.multinomial(probs, 1, generator=g_torch).squeeze(-1)

            pick_np = pick.cpu().numpy()
            chosen[:, idx] = pick_np
            cand_lp += raw_lp.gather(1, pick.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            if idx + 1 < L:
                chord_in[:, dec_off + idx + 1] = pick

        # Best-of-K phrase reranking: Bach log-prob + subject fit + smooth bass (incl. seam!) + momentum
        best_k = 0
        best_score = -1e18
        for k_i in range(K):
            seq = chosen[k_i]
            score = cand_lp[k_i] / max(1, L)
            for idx in range(L):
                score += 0.35 * float(emit_biases[idx][seq[idx]]) / max(1, L)
            b_step = 0
            b_moves = 0
            b_tritone = 0
            uniq_ch = len(set(int(x) for x in seq if x > 0))
            max_run = 1
            tense_stalls = 0
            cur_run = 1
            for idx in range(L):
                u_abs = p_start + idx
                if idx == 0 and p_start > 0 and result_ids[p_start - 1] > 0 and seq[0] > 0:
                    b1 = (keys[u_abs][0] + int(_STATE_BASS_REL[seq[0]])) % 12
                    b0 = (keys[u_abs - 1][0] + int(_STATE_BASS_REL[result_ids[p_start - 1]])) % 12
                    d = (b1 - b0) % 12
                    if d in (0, 1, 2, 5, 7, 10, 11):
                        score += 0.25  # smooth seam handoff!
                    elif d == 6:
                        score -= 0.40
                if idx > 0:
                    if seq[idx] == seq[idx - 1]:
                        cur_run += 1
                        max_run = max(max_run, cur_run)
                        if cur_run >= 3 and _STATE_IS_TENSE[seq[idx]]:
                            tense_stalls += 1
                    else:
                        cur_run = 1
                    if seq[idx] > 0 and seq[idx - 1] > 0:
                        b1 = (keys[u_abs][0] + int(_STATE_BASS_REL[seq[idx]])) % 12
                        b0 = (keys[u_abs - 1][0] + int(_STATE_BASS_REL[seq[idx - 1]])) % 12
                        d = (b1 - b0) % 12
                        if d != 0:
                            b_moves += 1
                            if d in (1, 2, 10, 11):
                                b_step += 1
                            elif d == 6:
                                b_tritone += 1
            if b_moves > 0:
                score += 0.40 * (b_step / b_moves) - 0.30 * (b_tritone / b_moves)
            score += 0.25 * min(1.0, uniq_ch / max(4.0, L * 0.45))
            if max_run > 3:
                score -= 0.30 * (max_run - 3)
            score -= 0.45 * tense_stalls
            # Penalize 2-chord harmonic ping-pong (X -> Y -> X -> Y) inside phrase!
            abs_rqs = []
            for idx_q in range(L):
                sid_q = int(seq[idx_q])
                if sid_q > 0:
                    abs_rqs.append(((keys[p_start + idx_q][0] + int(_STATE_ROOT_REL[sid_q])) % 12, _STATE_QUAL[sid_q]))
                else:
                    abs_rqs.append(None)
            hp_cnt = 0
            for idx_q in range(3, L):
                if (abs_rqs[idx_q] is not None and abs_rqs[idx_q - 1] is not None
                        and abs_rqs[idx_q] == abs_rqs[idx_q - 2]
                        and abs_rqs[idx_q - 1] == abs_rqs[idx_q - 3]
                        and abs_rqs[idx_q] != abs_rqs[idx_q - 1]):
                    hp_cnt += 1
            score -= 0.65 * hp_cnt
            if score > best_score:
                best_score = score
                best_k = k_i

        best_seq = chosen[best_k]
        for idx, u in enumerate(range(p_start, p_end)):
            result_ids[u] = int(best_seq[idx])

    return [id_to_state(cid) for cid in result_ids]
