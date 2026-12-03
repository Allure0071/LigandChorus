"""Multi-signal enzyme activity rewards grounded in EnzyArena empirical findings.

Design principles (from EnzyArena, Zeng et al. 2026):
1. Do not rely on supervised kinetic predictors (DLKcat/UniKP/CatPred) as primary RL rewards;
   they overfit database confounders and lose rank correlation on independent mutants.
2. Combine rank-normalized consensus zero-shot fitness (e.g., ESM-1v + SaProt) with
   a hinge stability gate (ThermoMPNN / folding scTM) and catalytic-site retention
   (M-CSA / active-site residue preservation).
3. Keep stability as a hinge floor (no unbounded reward above threshold) to respect
   the activity-stability trade-off.
4. Return decomposed sub-rewards alongside the composite scalar so every update is auditable.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
METAL_COORDINATORS = {AA_TO_IDX[aa] for aa in ("H", "C", "D", "E")}


def tokens_to_sequence(tokens: Sequence[int] | np.ndarray | torch.Tensor) -> str:
    if torch.is_tensor(tokens):
        arr = tokens.detach().cpu().tolist()
    elif isinstance(tokens, np.ndarray):
        arr = tokens.tolist()
    else:
        arr = list(tokens)
    return "".join(AA_ALPHABET[t] if 0 <= int(t) < 20 else "X" for t in arr)


def rank_percentiles(values: Sequence[float]) -> np.ndarray:
    """Convert raw scores within a candidate group to [0, 1] average-tie percentiles."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.full(1, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks / float(n - 1)


def zscore_group(values: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    std = float(arr.std())
    if std < eps:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / (std + eps)


class ConsensusRankAggregator:
    """Aggregate multiple heterogeneous scorers by within-group rank percentiles."""

    def __init__(self, weights: Mapping[str, float] | None = None):
        self.weights = dict(weights) if weights is not None else {}

    def aggregate(self, scores_by_model: Mapping[str, Sequence[float]]) -> np.ndarray:
        if not scores_by_model:
            raise ValueError("scores_by_model must contain at least one scorer")
        names = list(scores_by_model.keys())
        n = len(scores_by_model[names[0]])
        total = np.zeros(n, dtype=np.float64)
        w_sum = 0.0
        for name in names:
            vals = scores_by_model[name]
            if len(vals) != n:
                raise ValueError(f"Scorer {name!r} returned {len(vals)} values, expected {n}")
            w = float(self.weights.get(name, 1.0))
            if w <= 0.0:
                continue
            total += w * rank_percentiles(vals)
            w_sum += w
        if w_sum <= 0.0:
            raise ValueError("Total positive scorer weight must be > 0")
        return total / w_sum


class StabilityGate:
    """Hinge stability gate: passes (1.0) once stability meets floor, penalizes collapse.

    Avoids unbounded stability maximization (activity-stability trade-off).
    Assumes higher score = more stable (pass negative ddG for ThermoMPNN/RaSP/FoldX).
    """

    def __init__(self, floor: float = -1.0, soft_scale: float = 1.0, min_gate: float = 0.05):
        if soft_scale <= 0.0:
            raise ValueError("soft_scale must be positive")
        if not 0.0 <= min_gate <= 1.0:
            raise ValueError("min_gate must be in [0, 1]")
        self.floor = float(floor)
        self.soft_scale = float(soft_scale)
        self.min_gate = float(min_gate)

    def __call__(self, stability_scores: Sequence[float]) -> np.ndarray:
        arr = np.asarray(stability_scores, dtype=np.float64)
        deficit = np.maximum(0.0, self.floor - arr)
        gate = np.exp(-deficit / self.soft_scale)
        return np.clip(gate, self.min_gate, 1.0)


class CatalyticSiteReward:
    """Reward retention of catalytic residues (M-CSA) and active-site pocket chemistry."""

    def __init__(self, catalytic_weight: float = 0.7, pocket_weight: float = 0.3):
        self.catalytic_weight = float(catalytic_weight)
        self.pocket_weight = float(pocket_weight)

    def score_group(
        self,
        candidates: torch.Tensor,
        native: torch.Tensor,
        *,
        pocket_positions: Sequence[int],
        catalytic_positions: Sequence[int] | None = None,
        is_metal_site: bool = False,
    ) -> dict[str, np.ndarray]:
        """Score [G, L] token candidates against [L] native sequence."""
        cand_np = candidates.detach().cpu().numpy()
        nat_np = native.detach().cpu().numpy()
        g = cand_np.shape[0]

        if pocket_positions:
            p_idx = np.asarray(pocket_positions, dtype=np.int64)
            pocket_ret = (cand_np[:, p_idx] == nat_np[None, p_idx]).mean(axis=1).astype(np.float64)
        else:
            pocket_ret = np.ones(g, dtype=np.float64)

        if catalytic_positions:
            c_idx = np.asarray(catalytic_positions, dtype=np.int64)
            cat_ret = (cand_np[:, c_idx] == nat_np[None, c_idx]).mean(axis=1).astype(np.float64)
            combined = self.catalytic_weight * cat_ret + self.pocket_weight * pocket_ret
        elif is_metal_site and pocket_positions:
            # For catalytic metal sites without explicit M-CSA indices, track H/C/D/E ligand preservation.
            p_idx = np.asarray(pocket_positions, dtype=np.int64)
            nat_coord = np.isin(nat_np[p_idx], list(METAL_COORDINATORS))
            if nat_coord.any():
                coord_pos = p_idx[nat_coord]
                cat_ret = np.isin(cand_np[:, coord_pos], list(METAL_COORDINATORS)).mean(axis=1).astype(np.float64)
                combined = self.catalytic_weight * cat_ret + self.pocket_weight * pocket_ret
            else:
                cat_ret = pocket_ret.copy()
                combined = pocket_ret.copy()
        else:
            cat_ret = pocket_ret.copy()
            combined = pocket_ret.copy()

        return {
            "catalytic_retention": cat_ret,
            "pocket_retention": pocket_ret,
            "catalytic_score": combined,
        }


@torch.inference_mode()
def structure_conditional_logp(
    ref_model,
    feature_dict: Mapping[str, torch.Tensor],
    candidates: torch.Tensor,
    target_mask: torch.Tensor,
) -> np.ndarray:
    """Compute reference model masked-conditional mean log-prob on target positions.

    Works with LigandChorus (frozen encoder + parallel decoder) and duck-typed V2 models
    exposing ``encode(feature_dict)`` and ``decode(encoded, mask, noisy, clock)`` or
    ``decode(h_V, h_E, E_idx, mask, noisy, clock)``.
    """
    device = target_mask.device
    g, length = candidates.shape
    mask = feature_dict["mask"].to(device)
    valid = target_mask.bool().to(device)
    all_mask = torch.full((1, length), 20, dtype=torch.long, device=device)
    t_zero = torch.zeros(1, device=device)

    if hasattr(ref_model, "encode"):
        encoded = ref_model.encode(feature_dict)
    elif hasattr(ref_model, "ligandmpnn"):
        encoded = ref_model.ligandmpnn.encode(feature_dict)
    else:
        raise TypeError("ref_model must provide encode() or ligandmpnn.encode()")
    logits = ref_model.decode(encoded, mask, all_mask, t_zero)[0, :, :20]

    log_probs = F.log_softmax(logits.float(), dim=-1)  # [L, 20]
    pos_idx = torch.nonzero(valid, as_tuple=False).flatten()
    if pos_idx.numel() == 0:
        return np.zeros(g, dtype=np.float64)
    cand_tok = candidates[:, pos_idx].to(device).clamp(0, 19)
    gathered = log_probs[pos_idx].unsqueeze(0).expand(g, -1, -1).gather(-1, cand_tok.unsqueeze(-1)).squeeze(-1)
    return gathered.mean(dim=-1).detach().cpu().numpy().astype(np.float64)


def score_from_wt_marginal_table(
    table: np.ndarray,
    wt_tokens: Sequence[int] | np.ndarray | torch.Tensor,
    cand_tokens: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Vectorized additive WT-marginal scoring from a precomputed [L, 20] table.

    Computes ``sum_{j: cand[i, j] != wt[j]} (table[j, cand[i, j]] - table[j, wt[j]])``
    over valid residues (0 <= token < 20), so both raw log-prob tables and already
    WT-centered delta tables yield identical mutation scores in microseconds.
    """
    tbl = np.asarray(table, dtype=np.float64)
    if tbl.ndim != 2 or tbl.shape[1] != 20:
        raise ValueError(f"Expected [L, 20] table, got shape {tbl.shape}")
    wt = wt_tokens.detach().cpu().numpy() if torch.is_tensor(wt_tokens) else np.asarray(wt_tokens)
    cand = cand_tokens.detach().cpu().numpy() if torch.is_tensor(cand_tokens) else np.asarray(cand_tokens)
    wt = wt.astype(np.int64)
    cand = cand.astype(np.int64)
    if cand.ndim != 2 or wt.ndim != 1 or cand.shape[1] != wt.shape[0] or tbl.shape[0] != wt.shape[0]:
        raise ValueError(f"Shape mismatch: table={tbl.shape}, wt={wt.shape}, cand={cand.shape}")

    valid_wt = (wt >= 0) & (wt < 20)
    safe_wt = np.clip(wt, 0, 19)
    safe_cand = np.clip(cand, 0, 19)
    pos = np.arange(wt.shape[0])[None, :]
    wt_vals = tbl[np.arange(wt.shape[0]), safe_wt][None, :]
    cand_vals = tbl[pos, safe_cand]
    mutated = (cand != wt[None, :]) & valid_wt[None, :] & (cand >= 0) & (cand < 20)
    deltas = np.where(mutated, cand_vals - wt_vals, 0.0)
    return deltas.sum(axis=1).astype(np.float64)


class WTMarginalCache:
    """Zero-VRAM Mode-A lookup cache of precomputed [L_target, 20] scorer tables.

    Expects one ``{key}.npz`` file per enzyme structure under ``cache_dir``.
    Zero-shot tables (e.g. ``esm1v``, ``saprot``, ``gemme``) are routed to
    ``precomputed_zero_shot``; stability tables (e.g. ``thermompnn``, ``rasp``)
    are routed to ``precomputed_stability`` (higher = more stable).
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        zero_shot_keys: Sequence[str] = ("esm1v", "saprot", "gemme"),
        stability_key: str = "thermompnn",
        stability_normalize: str = "per_residue",
    ):
        self.cache_dir = Path(cache_dir)
        self.zero_shot_keys = tuple(zero_shot_keys)
        self.stability_key = stability_key
        if stability_normalize not in ("per_residue", "sum"):
            raise ValueError(f"Unsupported stability_normalize: {stability_normalize!r}")
        self.stability_normalize = stability_normalize

    def score_target_candidates(
        self,
        key: str,
        wt_target_tokens: np.ndarray | torch.Tensor,
        cand_target_tokens: np.ndarray | torch.Tensor,
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        zs_scores, stab_scores, _ = self.score_target_candidates_with_tokens(
            key, wt_target_tokens, cand_target_tokens
        )
        return zs_scores, stab_scores

    def score_target_candidates_with_tokens(
        self,
        key: str,
        wt_target_tokens: np.ndarray | torch.Tensor,
        cand_target_tokens: np.ndarray | torch.Tensor,
        *,
        zs_weight: float = 0.65,
        stability_weight: float = 0.35,
        stability_cap: float = 0.25,
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]:
        """Return sequence-level scores PLUS per-residue [G, L_target] quality matrix.

        The per-residue quality matrix combines within-position rank-normalized zero-shot
        deltas (ESM-1v, SaProt, GEMME) and hinge-capped ThermoMPNN -ddG deltas so GRPO can
        assign direct residue-level credit without O(sqrt(L)) sequence credit-assignment noise.
        """
        path = self.cache_dir / f"{key}.npz"
        if not path.is_file():
            return {}, None, None
        wt = wt_target_tokens.detach().cpu().numpy() if torch.is_tensor(wt_target_tokens) else np.asarray(wt_target_tokens)
        cand = cand_target_tokens.detach().cpu().numpy() if torch.is_tensor(cand_target_tokens) else np.asarray(cand_target_tokens)
        wt = wt.astype(np.int64)
        cand = cand.astype(np.int64)
        g, length = cand.shape
        safe_wt = np.clip(wt, 0, 19)
        safe_cand = np.clip(cand, 0, 19)
        valid_pos = (wt >= 0) & (wt < 20)
        pos = np.arange(length)[None, :]

        zs_scores: dict[str, np.ndarray] = {}
        stab_scores: np.ndarray | None = None
        zs_tok_accum = np.zeros((g, length), dtype=np.float64)
        zs_tok_count = 0
        stab_tok: np.ndarray | None = None

        with np.load(path) as data:
            for name in self.zero_shot_keys:
                if name in data:
                    tbl = data[name]
                    if tbl.shape == (length, 20):
                        tbl64 = np.asarray(tbl, dtype=np.float64)
                        wt_v = tbl64[np.arange(length), safe_wt][None, :]
                        delta = np.where(valid_pos[None, :] & (cand >= 0) & (cand < 20), tbl64[pos, safe_cand] - wt_v, 0.0)
                        zs_scores[name] = delta.sum(axis=1)
                        # Standardize per-position across group so models share a unit scale
                        std_j = delta.std(axis=0, keepdims=True)
                        z_j = np.where(std_j > 1e-6, (delta - delta.mean(axis=0, keepdims=True)) / (std_j + 1e-6), 0.0)
                        zs_tok_accum += z_j
                        zs_tok_count += 1
            if self.stability_key and self.stability_key in data:
                tbl = data[self.stability_key]
                if tbl.shape == (length, 20):
                    tbl64 = np.asarray(tbl, dtype=np.float64)
                    wt_v = tbl64[np.arange(length), safe_wt][None, :]
                    delta = np.where(valid_pos[None, :] & (cand >= 0) & (cand < 20), tbl64[pos, safe_cand] - wt_v, 0.0)
                    raw_stab = delta.sum(axis=1)
                    stab_scores = (raw_stab / float(max(length, 1))) if self.stability_normalize == "per_residue" else raw_stab
                    # Hinge-cap per-residue stability delta so GRPO fixes destabilizing sites without rigidity hacking
                    capped = np.minimum(delta, float(stability_cap))
                    std_s = capped.std(axis=0, keepdims=True)
                    stab_tok = np.where(std_s > 1e-6, (capped - capped.mean(axis=0, keepdims=True)) / (std_s + 1e-6), 0.0)

        tok_adv: np.ndarray | None = None
        if zs_tok_count > 0 or stab_tok is not None:
            num = np.zeros((g, length), dtype=np.float64)
            den = 0.0
            if zs_tok_count > 0:
                num += zs_weight * (zs_tok_accum / float(zs_tok_count))
                den += zs_weight
            if stab_tok is not None:
                num += stability_weight * stab_tok
                den += stability_weight
            tok_adv = (num / max(den, 1e-6)).astype(np.float32)

        return zs_scores, stab_scores, tok_adv


class ESMZeroShotScorer:
    """Lazy-loaded ESM-1v / ESM-2 / SaProt WT-marginal scorer with long-sequence windowing.

    Optional dependency (requires ``transformers`` only when instantiated).
    Supports both standard ESM models (``facebook/esm1v_t33_650M_UR90S_1``) and
    SaProt structure-aware models (``westlake-repl/SaProt_650M_AF2`` using either
    Foldseek 3Di tokens or ``#`` masked structure tokens).
    """

    def __init__(
        self,
        model_name: str = "facebook/esm1v_t33_650M_UR90S_1",
        device: str = "cpu",
        *,
        is_saprot: bool | None = None,
        dtype: torch.dtype | None = None,
    ):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.model_name = model_name
        self.device = torch.device(device)
        self.is_saprot = ("saprot" in model_name.lower()) if is_saprot is None else bool(is_saprot)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        load_kwargs = {"torch_dtype": dtype} if dtype is not None else {}
        self.model = AutoModelForMaskedLM.from_pretrained(model_name, **load_kwargs).to(self.device).eval()
        if self.is_saprot:
            self.aa_token_ids = {aa: self.tokenizer.convert_tokens_to_ids(f"{aa}#") for aa in AA_ALPHABET}
        else:
            self.aa_token_ids = {aa: self.tokenizer.convert_tokens_to_ids(aa) for aa in AA_ALPHABET}
        self._aa_id_list = [self.aa_token_ids[aa] for aa in AA_ALPHABET]

    def _window_log_probs(self, sub_seq: str, sub_3di: str | None = None) -> np.ndarray:
        if self.is_saprot:
            fold_tokens = sub_3di if (sub_3di is not None and len(sub_3di) == len(sub_seq)) else ("#" * len(sub_seq))
            text = "".join(f"{aa}{st}" for aa, st in zip(sub_seq, fold_tokens))
            enc = self.tokenizer(text, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits[0]  # [L+2, V]
            log_probs = F.log_softmax(logits.float(), dim=-1)[1 : 1 + len(sub_seq)]
            if sub_3di is not None and len(sub_3di) == len(sub_seq):
                out = np.empty((len(sub_seq), 20), dtype=np.float32)
                for i, st in enumerate(fold_tokens):
                    ids = [self.tokenizer.convert_tokens_to_ids(f"{aa}{st}") for aa in AA_ALPHABET]
                    out[i] = log_probs[i, ids].detach().cpu().numpy()
                return out
            return log_probs[:, self._aa_id_list].detach().cpu().numpy().astype(np.float32)

        enc = self.tokenizer(sub_seq, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits[0]  # [L+2, V]
        log_probs = F.log_softmax(logits.float(), dim=-1)[1 : 1 + len(sub_seq)]
        return log_probs[:, self._aa_id_list].detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def compute_wt_marginal_table(
        self,
        wt_sequence: str,
        *,
        foldseek_3di: str | None = None,
        max_window: int = 1022,
        stride: int = 512,
    ) -> np.ndarray:
        """Compute full [L, 20] WT-centered log-odds table, sliding over long enzymes (>1022 aa)."""
        length = len(wt_sequence)
        if length == 0:
            return np.zeros((0, 20), dtype=np.float32)

        if length <= max_window:
            raw_lp = self._window_log_probs(wt_sequence, foldseek_3di)
        else:
            accum = np.zeros((length, 20), dtype=np.float64)
            counts = np.zeros((length, 1), dtype=np.float64)
            starts = list(range(0, max(1, length - max_window + 1), stride))
            if starts[-1] + max_window < length:
                starts.append(length - max_window)
            for s0 in starts:
                s1 = min(length, s0 + max_window)
                sub_3di = foldseek_3di[s0:s1] if foldseek_3di is not None else None
                accum[s0:s1] += self._window_log_probs(wt_sequence[s0:s1], sub_3di)
                counts[s0:s1] += 1.0
            raw_lp = (accum / np.maximum(counts, 1.0)).astype(np.float32)

        # Center each row at the wild-type amino acid so table[pos, mut] = log P(mut) - log P(wt)
        for pos, aa in enumerate(wt_sequence):
            if aa in AA_TO_IDX:
                raw_lp[pos] -= raw_lp[pos, AA_TO_IDX[aa]]
        return raw_lp

    @torch.inference_mode()
    def score_mutants_wt_marginal(self, wt_sequence: str, candidate_sequences: Sequence[str]) -> np.ndarray:
        """Fast wild-type marginal scoring: single forward pass on WT, sum log P(mut) - log P(wt)."""
        table = self.compute_wt_marginal_table(wt_sequence)
        wt_tok = np.array([AA_TO_IDX.get(aa, 20) for aa in wt_sequence], dtype=np.int64)
        cand_tok = np.array(
            [[AA_TO_IDX.get(aa, 20) for aa in seq] for seq in candidate_sequences],
            dtype=np.int64,
        )
        return score_from_wt_marginal_table(table, wt_tok, cand_tok)

    def _encode_sequence_ids(
        self,
        sequence: str,
        *,
        foldseek_3di: str | None = None,
        structure_mode: str = "masked_hash",
    ) -> list[int]:
        unk = int(self.tokenizer.unk_token_id)
        if not self.is_saprot or structure_mode == "masked_hash":
            return [int(self.aa_token_ids.get(aa, unk)) for aa in sequence]
        if foldseek_3di is None or len(foldseek_3di) != len(sequence):
            raise ValueError(
                f"explicit_3di mode requires foldseek_3di matching sequence length "
                f"({len(sequence)}), got {None if foldseek_3di is None else len(foldseek_3di)}"
            )
        ids: list[int] = []
        for aa, st in zip(sequence, foldseek_3di):
            st_c = st.lower() if (st and st != "#") else "#"
            tid = self.tokenizer.convert_tokens_to_ids(f"{aa}{st_c}")
            if tid is None or int(tid) == unk:
                tid = self.aa_token_ids.get(aa, unk)
            ids.append(int(tid))
        return ids

    def _saprot_mask_token_id_for_3di(self, st: str, default_mask_id: int) -> tuple[int, bool]:
        """Return official SaProt structure-preserving mask token ID ``#{3di}`` if in vocab."""
        unk = int(self.tokenizer.unk_token_id)
        st_c = st.lower() if (st and st != "#") else "#"
        if st_c != "#":
            tid = self.tokenizer.convert_tokens_to_ids(f"#{st_c}")
            if tid is not None and int(tid) != unk:
                return int(tid), True
        return int(default_mask_id), False

    def _saprot_aa_ids_for_3di(self, st: str) -> list[int]:
        """Return the 20 token IDs ``{aa}{3di}`` for a given structure letter ``st``."""
        unk = int(self.tokenizer.unk_token_id)
        st_c = st.lower() if (st and st != "#") else "#"
        out = []
        for aa in AA_ALPHABET:
            tid = self.tokenizer.convert_tokens_to_ids(f"{aa}{st_c}")
            if tid is None or int(tid) == unk:
                tid = self.aa_token_ids.get(aa, unk)
            out.append(int(tid))
        return out

    @torch.inference_mode()
    def score_mutants_masked_pll(
        self,
        wt_sequence: str,
        candidate_sequences: Sequence[str],
        *,
        pocket_positions: Sequence[int] | None = None,
        foldseek_3di: str | None = None,
        structure_mode: str = "masked_hash",
        token_score_definition: str | None = None,
        three_di_source: str = "none",
        residue_map_hash: str = "",
        num_blocks: int = 4,
        mask_frac: float = 0.25,
        batch_size: int = 16,
        max_window: int = 1022,
        seed: int = 0,
        return_per_token: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mode-B nonlinear full-sequence stochastic block-masked PLL (per masked residue).

        Uses shared disjoint mask blocks across all candidates in the group (common random
        numbers) with pocket-position priority, avoiding both unmasked self-copy bias and
        O(G * L) single-site forward passes. When ``num_blocks * mask_frac >= 1.0`` (default
        ``4 * 0.25``), partitions 100% of valid residues across disjoint blocks.

        For SaProt models, ``structure_mode`` explicitly distinguishes:
          - ``"masked_hash"`` (legacy): encodes ``{aa}#`` with standard ``<mask>`` token.
          - ``"explicit_3di"``: encodes ``{aa}{3di}`` aligned strictly to ``wt_sequence``
            (raising ``ValueError`` on length mismatch), masks with ``#{3di}`` when in vocab
            (falling back to ``<mask>``), and scores either conditional ``aa_given_3di``
            (log-softmax over the 20 ``{aa}{3di}`` tokens at each masked site) or
            ``joint_vocab`` (log-softmax over the full SaProt vocabulary).

        Provenance metadata from the latest call is stored in ``self.last_score_metadata``.
        """
        import hashlib

        if structure_mode not in ("masked_hash", "explicit_3di"):
            raise ValueError(f"Unsupported structure_mode: {structure_mode!r}")
        if token_score_definition is None:
            score_def = "aa_given_3di" if (self.is_saprot and structure_mode == "explicit_3di") else "joint_vocab"
        else:
            if token_score_definition not in ("aa_given_3di", "joint_vocab"):
                raise ValueError(f"Unsupported token_score_definition: {token_score_definition!r}")
            score_def = token_score_definition

        n_cand = len(candidate_sequences)
        length = len(wt_sequence)
        if self.is_saprot and structure_mode == "explicit_3di":
            if foldseek_3di is None or len(foldseek_3di) != length:
                raise ValueError(
                    f"explicit_3di mode requires foldseek_3di of exact length {length}, "
                    f"got {None if foldseek_3di is None else len(foldseek_3di)}"
                )
            for ci, seq in enumerate(candidate_sequences):
                if len(seq) != length:
                    raise ValueError(
                        f"Candidate {ci} length {len(seq)} != wt_sequence length {length}"
                    )

        valid_3di_frac = (
            float(sum(1 for c in foldseek_3di if c and c != "#") / max(length, 1))
            if (self.is_saprot and structure_mode == "explicit_3di" and foldseek_3di is not None)
            else 0.0
        )
        three_di_hash = (
            hashlib.sha256(foldseek_3di.encode("utf-8")).hexdigest()[:16]
            if (self.is_saprot and structure_mode == "explicit_3di" and foldseek_3di is not None)
            else ""
        )
        self.last_score_metadata = {
            "model_name": self.model_name,
            "is_saprot": self.is_saprot,
            "structure_mode": structure_mode if self.is_saprot else "sequence_only",
            "token_score_definition": score_def,
            "three_di_source": three_di_source if (self.is_saprot and structure_mode == "explicit_3di") else "none",
            "three_di_hash": three_di_hash,
            "residue_map_hash": residue_map_hash,
            "valid_3di_fraction": round(valid_3di_frac, 6),
            "mask_blocks": int(num_blocks),
            "mask_frac": float(mask_frac),
            "seed": int(seed),
            "mask_token_strategy": "mask_id",
        }

        if n_cand == 0 or length == 0:
            seq_zero = np.zeros(n_cand, dtype=np.float64)
            if return_per_token:
                return seq_zero, np.zeros((n_cand, length), dtype=np.float64), np.zeros((n_cand, length), dtype=bool)
            return seq_zero

        valid_pos = [i for i, aa in enumerate(wt_sequence) if aa in AA_TO_IDX]
        if not valid_pos:
            seq_zero = np.zeros(n_cand, dtype=np.float64)
            if return_per_token:
                return seq_zero, np.zeros((n_cand, length), dtype=np.float64), np.zeros((n_cand, length), dtype=bool)
            return seq_zero

        rng = np.random.RandomState(int(seed))
        m_blk = max(1, int(num_blocks))
        if m_blk * float(mask_frac) >= 0.999:
            total_pick = len(valid_pos)
        else:
            blk_size = max(1, min(len(valid_pos), int(round(len(valid_pos) * float(mask_frac)))))
            total_pick = min(len(valid_pos), m_blk * blk_size)

        pocket_set = {int(p) for p in (pocket_positions or []) if 0 <= int(p) < length and wt_sequence[int(p)] in AA_TO_IDX}
        non_pocket = [p for p in valid_pos if p not in pocket_set]
        chosen = list(sorted(pocket_set))
        if len(chosen) > total_pick:
            chosen = rng.choice(chosen, size=total_pick, replace=False).tolist()
        elif len(chosen) < total_pick and non_pocket:
            need = min(len(non_pocket), total_pick - len(chosen))
            chosen.extend(rng.choice(non_pocket, size=need, replace=False).tolist())
        rng.shuffle(chosen)

        blocks = [np.sort(b).astype(np.int64) for b in np.array_split(chosen, m_blk) if b.size > 0]
        if not blocks:
            seq_zero = np.zeros(n_cand, dtype=np.float64)
            if return_per_token:
                return seq_zero, np.zeros((n_cand, length), dtype=np.float64), np.zeros((n_cand, length), dtype=bool)
            return seq_zero

        cls_id = int(self.tokenizer.cls_token_id)
        eos_id = int(self.tokenizer.eos_token_id)
        mask_id = int(self.tokenizer.mask_token_id)
        use_explicit_3di = bool(self.is_saprot and structure_mode == "explicit_3di")
        cand_ids = [
            np.asarray(
                self._encode_sequence_ids(seq, foldseek_3di=foldseek_3di, structure_mode=structure_mode),
                dtype=np.int64,
            )
            for seq in candidate_sequences
        ]
        cand_aa_idx = [
            np.asarray([AA_TO_IDX.get(aa, 0) for aa in seq], dtype=np.int64)
            for seq in candidate_sequences
        ]

        if use_explicit_3di:
            pos_mask_ids = np.empty(length, dtype=np.int64)
            struct_mask_hits = 0
            pos_aa20_ids = np.empty((length, 20), dtype=np.int64)
            for i, st in enumerate(foldseek_3di):
                mid, hit = self._saprot_mask_token_id_for_3di(st, mask_id)
                pos_mask_ids[i] = mid
                struct_mask_hits += int(hit)
                pos_aa20_ids[i] = self._saprot_aa_ids_for_3di(st)
            self.last_score_metadata["mask_token_strategy"] = (
                "hash_plus_3di" if struct_mask_hits > 0 else "mask_id_fallback"
            )
            self.last_score_metadata["struct_mask_token_fraction"] = round(
                struct_mask_hits / max(length, 1), 6
            )
        else:
            pos_mask_ids = np.full(length, mask_id, dtype=np.int64)
            pos_aa20_ids = np.tile(np.asarray(self._aa_id_list, dtype=np.int64)[None, :], (length, 1))

        # Split long enzymes (>max_window) into non-overlapping chunks so every masked position fits cleanly
        chunk_ranges = [(s0, min(length, s0 + max_window)) for s0 in range(0, length, max_window)]
        scores = np.zeros(n_cand, dtype=np.float64)
        counts = np.zeros(n_cand, dtype=np.float64)
        tok_lp = np.zeros((n_cand, length), dtype=np.float64) if return_per_token else None
        tok_mask = np.zeros((n_cand, length), dtype=bool) if return_per_token else None

        for s0, s1 in chunk_ranges:
            c_len = s1 - s0
            chunk_blocks = [b[(b >= s0) & (b < s1)] - s0 for b in blocks]
            chunk_blocks = [b for b in chunk_blocks if b.size > 0]
            if not chunk_blocks:
                continue

            # Build (cand_idx, block_idx, tgt_ids, tgt_aa_idx, global_blk, row) tasks
            tasks = []
            chunk_mask_ids = pos_mask_ids[s0:s1]
            for ci in range(n_cand):
                base_seq = cand_ids[ci][s0:s1]
                base_aa = cand_aa_idx[ci][s0:s1]
                for blk in chunk_blocks:
                    row = np.empty(c_len + 2, dtype=np.int64)
                    row[0] = cls_id
                    row[1 : 1 + c_len] = base_seq
                    row[1 + c_len] = eos_id
                    row[1 + blk] = chunk_mask_ids[blk]
                    tasks.append((ci, blk, base_seq[blk], base_aa[blk], s0 + blk, row))

            bs = max(1, int(batch_size))
            for b0 in range(0, len(tasks), bs):
                batch_tasks = tasks[b0 : b0 + bs]
                inp = torch.as_tensor(np.stack([t[5] for t in batch_tasks], axis=0), dtype=torch.long, device=self.device)
                logits = self.model(input_ids=inp).logits  # [B, c_len+2, V]
                for bi, (ci, blk, tgt_ids, tgt_aa, global_blk, _) in enumerate(batch_tasks):
                    pos_t = torch.as_tensor(blk + 1, dtype=torch.long, device=self.device)
                    if score_def == "aa_given_3di":
                        aa20_t = torch.as_tensor(pos_aa20_ids[global_blk], dtype=torch.long, device=self.device)
                        sub_logits = logits[bi, pos_t].float().gather(-1, aa20_t)  # [K, 20]
                        sub_lp = F.log_softmax(sub_logits, dim=-1)
                        aa_t = torch.as_tensor(tgt_aa, dtype=torch.long, device=self.device)
                        gathered = sub_lp.gather(-1, aa_t.unsqueeze(-1)).squeeze(-1)
                    else:
                        tgt_t = torch.as_tensor(tgt_ids, dtype=torch.long, device=self.device)
                        sub_lp = F.log_softmax(logits[bi, pos_t].float(), dim=-1)
                        gathered = sub_lp.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
                    scores[ci] += float(gathered.sum().item())
                    counts[ci] += float(blk.size)
                    if return_per_token:
                        tok_lp[ci, global_blk] = gathered.detach().cpu().numpy()
                        tok_mask[ci, global_blk] = True

        seq_scores = scores / np.maximum(counts, 1.0)
        if return_per_token:
            return seq_scores, tok_lp, tok_mask
        return seq_scores


def combine_mode_b_token_advantages(
    mode_b_tok_scores: Mapping[str, np.ndarray],
    mode_b_tok_masks: Mapping[str, np.ndarray] | None = None,
    *,
    stab_delta: np.ndarray | None = None,
    zs_weight: float = 0.88,
    stability_weight: float = 0.12,
    stability_cap: float = 0.20,
) -> np.ndarray | None:
    """Combine native Mode-B [G, L] nonlinear PLL matrices and optional hinge stability deltas.

    Standardizes each model per position across the candidate group so common-random-number
    mask difficulty cancels out and multiple PLM scorers share a unit scale.
    """
    zs_tok_accum: np.ndarray | None = None
    zs_tok_count = 0
    for name, raw in mode_b_tok_scores.items():
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            continue
        if zs_tok_accum is None:
            zs_tok_accum = np.zeros_like(arr, dtype=np.float64)
        std_j = arr.std(axis=0, keepdims=True)
        z_j = np.where(std_j > 1e-6, (arr - arr.mean(axis=0, keepdims=True)) / (std_j + 1e-6), 0.0)
        if mode_b_tok_masks is not None and name in mode_b_tok_masks:
            z_j = np.where(np.asarray(mode_b_tok_masks[name], dtype=bool), z_j, 0.0)
        zs_tok_accum += z_j
        zs_tok_count += 1

    stab_tok: np.ndarray | None = None
    if stab_delta is not None:
        sd = np.asarray(stab_delta, dtype=np.float64)
        if sd.ndim == 2 and sd.shape[0] > 0 and sd.shape[1] > 0:
            capped = np.minimum(sd, float(stability_cap))
            std_s = capped.std(axis=0, keepdims=True)
            stab_tok = np.where(std_s > 1e-6, (capped - capped.mean(axis=0, keepdims=True)) / (std_s + 1e-6), 0.0)

    if zs_tok_count == 0 and stab_tok is None:
        return None
    shape = zs_tok_accum.shape if zs_tok_accum is not None else stab_tok.shape
    num = np.zeros(shape, dtype=np.float64)
    den = 0.0
    if zs_tok_count > 0:
        num += float(zs_weight) * (zs_tok_accum / float(zs_tok_count))
        den += float(zs_weight)
    if stab_tok is not None:
        num += float(stability_weight) * stab_tok
        den += float(stability_weight)
    return (num / max(den, 1e-8)).astype(np.float32)


@dataclass
class RewardWeights:
    zero_shot_consensus: float = 0.45
    catalytic_site: float = 0.35
    ligand_structure: float = 0.20
    microenv_penalty: float = 0.10


@dataclass
class RewardBundle:
    total: np.ndarray
    gate: np.ndarray
    components: dict[str, np.ndarray] = field(default_factory=dict)


class CompositeEnzymeReward:
    """EnzyArena-grounded composite reward for fixed-backbone enzyme GRPO.

    Formula:
        R(x) = Gate_stability(x) * (
            w_zs * R_zeroshot_consensus(x)
            + w_cat * R_catalytic_site(x)
            + w_struct * R_ligand_structure_rank(x)
        ) - w_env * Pen_microenv(x)

    Each sub-component is returned in ``RewardBundle.components`` for transparent logging.
    """

    def __init__(
        self,
        *,
        weights: RewardWeights | None = None,
        consensus_weights: Mapping[str, float] | None = None,
        stability_gate: StabilityGate | None = None,
        catalytic_reward: CatalyticSiteReward | None = None,
        zero_shot_scorers: Mapping[str, Callable[[str, Sequence[str]], Sequence[float]]] | None = None,
        stability_scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        microenv_penalty_fn: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    ):
        self.weights = weights or RewardWeights()
        self.aggregator = ConsensusRankAggregator(consensus_weights)
        self.stability_gate = stability_gate or StabilityGate()
        self.catalytic_reward = catalytic_reward or CatalyticSiteReward()
        self.zero_shot_scorers = dict(zero_shot_scorers) if zero_shot_scorers else {}
        self.stability_scorer = stability_scorer
        self.microenv_penalty_fn = microenv_penalty_fn

    def score_group(
        self,
        *,
        candidates: torch.Tensor,
        native: torch.Tensor,
        target_mask: torch.Tensor,
        pocket_positions: Sequence[int],
        catalytic_positions: Sequence[int] | None = None,
        is_metal_site: bool = False,
        ref_model=None,
        feature_dict: Mapping[str, torch.Tensor] | None = None,
        precomputed_zero_shot: Mapping[str, Sequence[float]] | None = None,
        precomputed_stability: Sequence[float] | None = None,
    ) -> RewardBundle:
        g = candidates.shape[0]
        pos_idx = torch.nonzero(target_mask.bool(), as_tuple=False).flatten().detach().cpu().tolist()
        wt_target_seq = tokens_to_sequence(native[pos_idx])
        cand_target_seqs = [tokens_to_sequence(candidates[i, pos_idx]) for i in range(g)]

        components: dict[str, np.ndarray] = {}

        # 1. Catalytic site & active-site pocket retention
        cat_out = self.catalytic_reward.score_group(
            candidates,
            native,
            pocket_positions=pocket_positions,
            catalytic_positions=catalytic_positions,
            is_metal_site=is_metal_site,
        )
        components.update(cat_out)
        r_cat = cat_out["catalytic_score"]

        # 2. Consensus zero-shot fitness signal
        zs_map: dict[str, Sequence[float]] = {}
        if precomputed_zero_shot:
            zs_map.update(precomputed_zero_shot)
        for name, fn in self.zero_shot_scorers.items():
            if name not in zs_map:
                zs_map[name] = fn(wt_target_seq, cand_target_seqs)
        if zs_map:
            r_zs = self.aggregator.aggregate(zs_map)
            for name, vals in zs_map.items():
                components[f"zs_{name}"] = np.asarray(vals, dtype=np.float64)
            components["zs_consensus"] = r_zs
            w_zs = self.weights.zero_shot_consensus
        else:
            r_zs = np.zeros(g, dtype=np.float64)
            w_zs = 0.0

        # 3. Ligand-conditioned structural log-prob from frozen reference model
        if ref_model is not None and feature_dict is not None:
            raw_struct = structure_conditional_logp(ref_model, feature_dict, candidates, target_mask)
            r_struct = rank_percentiles(raw_struct)
            components["ligand_struct_logp"] = raw_struct
            components["ligand_struct_rank"] = r_struct
            w_struct = self.weights.ligand_structure
        else:
            r_struct = np.zeros(g, dtype=np.float64)
            w_struct = 0.0

        # Renormalize active positive weights so reward scale stays in [0, 1]
        active_w = w_zs + self.weights.catalytic_site + w_struct
        if active_w <= 0.0:
            raise ValueError("At least one positive reward term must be active")
        core = (w_zs * r_zs + self.weights.catalytic_site * r_cat + w_struct * r_struct) / active_w
        components["core_reward"] = core

        # 4. Hinge stability gate (higher = more stable; pass -ddG for ThermoMPNN/RaSP)
        if precomputed_stability is not None:
            stab_vals = np.asarray(precomputed_stability, dtype=np.float64)
        elif self.stability_scorer is not None:
            stab_vals = np.asarray(self.stability_scorer(wt_target_seq, cand_target_seqs), dtype=np.float64)
        else:
            stab_vals = None

        if stab_vals is not None:
            gate = self.stability_gate(stab_vals)
            components["stability_raw"] = stab_vals
        else:
            gate = np.ones(g, dtype=np.float64)

        # 5. Optional microenvironment penalty (e.g., PROPKA3 catalytic delta-pKa or EpHod pH drift)
        if self.microenv_penalty_fn is not None:
            pen = np.maximum(0.0, np.asarray(self.microenv_penalty_fn(wt_target_seq, cand_target_seqs), dtype=np.float64))
            components["microenv_penalty"] = pen
        else:
            pen = np.zeros(g, dtype=np.float64)

        total = gate * core - self.weights.microenv_penalty * pen
        return RewardBundle(total=total, gate=gate, components=components)
