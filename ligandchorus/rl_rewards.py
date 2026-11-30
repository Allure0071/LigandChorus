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


class ESMZeroShotScorer:
    """Lazy-loaded ESM-1v / ESM-2 / SaProt masked-marginal or pseudo-LL scorer.

    Optional dependency (requires ``transformers`` or ``esm`` only when instantiated).
    """

    def __init__(self, model_name: str = "facebook/esm1v_t33_650M_UR90S_1", device: str = "cpu"):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.model_name = model_name
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).to(self.device).eval()
        self.aa_token_ids = {aa: self.tokenizer.convert_tokens_to_ids(aa) for aa in AA_ALPHABET}

    @torch.inference_mode()
    def score_mutants_wt_marginal(self, wt_sequence: str, candidate_sequences: Sequence[str]) -> np.ndarray:
        """Fast wild-type marginal scoring: single forward pass on WT, sum log P(mut) - log P(wt)."""
        enc = self.tokenizer(wt_sequence, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits[0]  # [L+2, V]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        scores = np.zeros(len(candidate_sequences), dtype=np.float64)
        for i, seq in enumerate(candidate_sequences):
            if len(seq) != len(wt_sequence):
                raise ValueError(f"Sequence length mismatch: {len(seq)} != {len(wt_sequence)}")
            s = 0.0
            for pos, (wt_aa, mut_aa) in enumerate(zip(wt_sequence, seq)):
                if wt_aa == mut_aa or mut_aa not in self.aa_token_ids or wt_aa not in self.aa_token_ids:
                    continue
                # Offset +1 for BOS token
                s += float(log_probs[pos + 1, self.aa_token_ids[mut_aa]] - log_probs[pos + 1, self.aa_token_ids[wt_aa]])
            scores[i] = s
        return scores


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
