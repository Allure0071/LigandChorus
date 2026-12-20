"""Core validated primitives for V4.2-M5.1 post-training (P0/P1 fixes)."""
from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_SET = frozenset(AA20)
AA20_TO_IDX = {a: i for i, a in enumerate(AA20)}

MOD_LIMITS: dict[str, tuple[int, int]] = {
    "organic_small_mol": (8, 36),
    "catalytic_metal": (1, 22),
    "covalent": (6, 36),
    "multi_ligand": (6, 48),
    "short_peptide": (12, 65),
}
METALS_Z = frozenset({11, 12, 19, 20, 25, 26, 27, 28, 29, 30, 42})
ATOMIC_NUM_TO_SYM: dict[int, str] = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "NA", 12: "MG",
    14: "SI", 15: "P", 16: "S", 17: "CL", 19: "K", 20: "CA", 25: "MN",
    26: "FE", 27: "CO", 28: "NI", 29: "CU", 30: "ZN", 33: "AS", 34: "SE",
    35: "BR", 42: "MO", 53: "I",
}


def validate_schedule(total_steps: int, grad_accum: int, interleave_every: int) -> int:
    """Validate integer divisibility across accumulation and QM interleaving windows."""
    if total_steps <= 0 or grad_accum <= 0 or interleave_every <= 0:
        raise ValueError(f"Schedule params must be > 0: total={total_steps}, accum={grad_accum}, interleave={interleave_every}")
    if grad_accum % interleave_every != 0:
        raise ValueError(f"grad_accum ({grad_accum}) must be divisible by interleave_every ({interleave_every})")
    if total_steps % grad_accum != 0:
        raise ValueError(f"total_steps ({total_steps}) must be divisible by grad_accum ({grad_accum})")
    return total_steps // grad_accum


def _require_finite_float(row: dict[str, Any], key: str) -> float:
    if key not in row or row[key] is None:
        raise ValueError(f"Missing required field '{key}' in pair record")
    val = float(row[key])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value for field '{key}': {val}")
    return val


def strict_pareto_accepts(
    row: dict[str, Any],
    *,
    min_dg_gain: float = 4.0,
    max_dg_gain: float = 120.0,
    max_winner_dg: float = -5.0,
    min_dth_sum: float = -1.5,
    min_dvg: float = -0.25,
) -> bool:
    """Strictly require all Pareto fields present and finite before checking thresholds."""
    dg_gain = _require_finite_float(row, "dG_gain")
    winner_dg = _require_finite_float(row, "winner_dG")
    dth_sum = _require_finite_float(row, "pocket_dth_sum")
    dvg = _require_finite_float(row, "pocket_dvg")
    return (
        min_dg_gain <= dg_gain <= max_dg_gain
        and winner_dg <= max_winner_dg
        and dth_sum >= min_dth_sum
        and dvg >= min_dvg
    )


def validate_pair_record(row: dict[str, Any], expected_len: int) -> list[int]:
    """Validate winner/loser amino acids, length, 0-based pocket indices, and pocket diff."""
    w_seq = str(row.get("winner_seq") or "")
    l_seq = str(row.get("loser_seq") or "")
    if len(w_seq) != expected_len or len(l_seq) != expected_len:
        raise ValueError(f"Pair seq len mismatch for {row.get('key')}: {len(w_seq)}/{len(l_seq)} vs {expected_len}")
    if any(c not in AA20_SET for c in w_seq) or any(c not in AA20_SET for c in l_seq):
        raise ValueError(f"Non-standard amino acid in pair record for {row.get('key')}")
    raw_shell = row.get("shell_positions")
    if not isinstance(raw_shell, list) or not raw_shell:
        raise ValueError(f"Empty or invalid shell_positions for {row.get('key')}")
    shell = []
    seen = set()
    for p in raw_shell:
        pi = int(p)
        if not (0 <= pi < expected_len):
            raise ValueError(f"Out-of-bounds shell position {pi} for {row.get('key')} (L={expected_len})")
        if pi not in seen:
            seen.add(pi)
            shell.append(pi)
    if not any(w_seq[p] != l_seq[p] for p in shell):
        raise ValueError(f"Zero pocket sequence difference inside shell_positions for {row.get('key')}")
    return shell


def _encode_from_static(model, static_enc, X: torch.Tensor | None, ctx48):
    if hasattr(model, "encode_from_static"):
        return model.encode_from_static(static_enc, X, ctx48)
    return model.apply_vcb(static_enc)


def strict_pocket_qm_dpo_loss(
    policy,
    ref_policy,
    static_enc,
    mask: torch.Tensor,
    valid: torch.Tensor,
    y_winner: torch.Tensor,
    y_loser: torch.Tensor,
    shell_positions: Sequence[int],
    dg_gain: float,
    *,
    beta: float = 2.0,
    kl_weight: float = 0.20,
    pocket_only: bool = True,
    max_context_keep: float = 0.85,
    margin_norm: float = 20.0,
    min_margin_weight: float = 0.5,
    max_margin_weight: float = 2.0,
    generator: torch.Generator,
    X: torch.Tensor | None = None,
    ctx48=None,
) -> tuple[torch.Tensor | None, float | None, float | None]:
    """Pocket-masked margin-weighted QM-DPO + KL loss with NO fallback to full-chain diff."""
    device = valid.device
    if not math.isfinite(float(dg_gain)):
        return None, None, None
    if bool((y_winner < 0).any() | (y_winner >= 20).any() | (y_loser < 0).any() | (y_loser >= 20).any()):
        raise ValueError("Invalid token index outside [0, 19] in QM-DPO input")

    diff_mask = valid & (y_winner != y_loser)
    if pocket_only:
        L = int(valid.shape[-1])
        pkt_mask = torch.zeros_like(valid, dtype=torch.bool)
        idx = [int(p) for p in shell_positions if 0 <= int(p) < L]
        if not idx:
            return None, None, None
        pkt_mask[0, idx] = True
        diff_mask = diff_mask & pkt_mask
    if not bool(diff_mask.any()):
        return None, None, None

    t_frac = max_context_keep * float(torch.rand((), device=device, generator=generator).item())
    u = torch.rand(valid.shape, device=device, generator=generator)
    keep = valid & (~diff_mask) & (u < t_frac)
    masked = valid & (~keep)
    if not bool(masked.any()):
        return None, None, None
    noisy = y_winner.masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    with torch.no_grad():
        ref_enc = _encode_from_static(ref_policy, static_enc, X, ctx48)
        ref_logits = ref_policy.decode(ref_enc, mask, noisy, clock)[:, :, :20].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_prob = ref_logp.exp()

    pol_enc = _encode_from_static(policy, static_enc, X, ctx48)
    pol_logits = policy.decode(pol_enc, mask, noisy, clock)[:, :, :20].float()
    pol_logp = F.log_softmax(pol_logits, dim=-1)

    pol_w = pol_logp.gather(-1, y_winner.unsqueeze(-1)).squeeze(-1)[diff_mask]
    pol_l = pol_logp.gather(-1, y_loser.unsqueeze(-1)).squeeze(-1)[diff_mask]
    ref_w = ref_logp.gather(-1, y_winner.unsqueeze(-1)).squeeze(-1)[diff_mask]
    ref_l = ref_logp.gather(-1, y_loser.unsqueeze(-1)).squeeze(-1)[diff_mask]

    delta = ((pol_w - ref_w) - (pol_l - ref_l)).mean()
    w_margin = min(max(float(dg_gain) / margin_norm, min_margin_weight), max_margin_weight)
    loss_dpo = w_margin * (-F.logsigmoid(beta * delta))
    loss_kl = (ref_prob[masked] * (ref_logp[masked] - pol_logp[masked])).sum(dim=-1).mean()
    total = loss_dpo + kl_weight * loss_kl
    return total, float(loss_dpo.detach().item()), float(loss_kl.detach().item())


class EpochDeck:
    """Deterministic without-replacement epoch shuffle deck with resumable state."""

    def __init__(self, n_items: int, seed: int):
        if n_items <= 0:
            raise ValueError(f"EpochDeck requires n_items > 0, got {n_items}")
        self.n_items = int(n_items)
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0
        self.order = self._build_order(0)

    def _build_order(self, epoch: int) -> list[int]:
        rng = random.Random(self.seed + 1000003 * epoch)
        order = list(range(self.n_items))
        rng.shuffle(order)
        return order

    def next_index(self) -> tuple[int, int]:
        if self.cursor >= self.n_items:
            self.epoch += 1
            self.cursor = 0
            self.order = self._build_order(self.epoch)
        item_idx = self.order[self.cursor]
        cur_epoch = self.epoch
        self.cursor += 1
        return item_idx, cur_epoch

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": list(self.order),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["n_items"]) != self.n_items:
            raise ValueError(f"EpochDeck n_items mismatch: {state['n_items']} != {self.n_items}")
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.order = [int(x) for x in state["order"]]


class ClusterPairDeck:
    """Two-level equal-weight cluster/PDB without-replacement deck with pair rotation."""

    def __init__(self, pairs: Sequence[dict[str, Any]], seed: int, *, group_key: str = "pdb_id"):
        if not pairs:
            raise ValueError("ClusterPairDeck requires non-empty pairs")
        self.seed = int(seed)
        self.group_key = group_key
        grouped: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(pairs):
            gk = str(row.get(group_key) or row.get("key") or "")
            if not gk:
                raise ValueError(f"Pair row {i} missing group_key '{group_key}'")
            grouped[gk].append(i)
        self.groups = sorted(grouped.keys())
        self.group_members = {g: sorted(grouped[g]) for g in self.groups}
        self.group_deck = EpochDeck(len(self.groups), seed=seed)
        self.sub_decks = {
            g: EpochDeck(len(self.group_members[g]), seed=seed + 97 * (gi + 1))
            for gi, g in enumerate(self.groups)
        }

    def next_pair_index(self) -> tuple[int, str, int]:
        g_idx, g_epoch = self.group_deck.next_index()
        g_name = self.groups[g_idx]
        m_pos, _ = self.sub_decks[g_name].next_index()
        return self.group_members[g_name][m_pos], g_name, g_epoch

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "group_key": self.group_key,
            "groups": list(self.groups),
            "group_deck": self.group_deck.state_dict(),
            "sub_decks": {g: d.state_dict() for g, d in self.sub_decks.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if list(state["groups"]) != self.groups:
            raise ValueError("ClusterPairDeck groups mismatch on resume")
        self.group_deck.load_state_dict(state["group_deck"])
        for g in self.groups:
            self.sub_decks[g].load_state_dict(state["sub_decks"][g])


def select_best_checkpoint(
    val_rows: Sequence[dict[str, Any]],
    *,
    expected_n: int = 343,
    pocket_div_range: tuple[float, float] = (14.65, 15.65),
    full_div_range: tuple[float, float] = (19.50, 20.50),
    min_novel_pkt_rec: float = 54.71,
    min_in_family_pkt_rec: float = 58.25,
    min_full_rec: float = 52.47,
    tie_tol_pp: float = 0.10,
    k800_probe_kl: float | None = None,
    kl_probe_mult: float = 2.0,
    kl_probe_abs_slack: float = 0.005,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Select unique best checkpoint passing ALL hard guardrails, or None if none qualifies."""
    kl_limit = None
    if k800_probe_kl is not None:
        kl_limit = max(kl_probe_mult * float(k800_probe_kl), float(k800_probe_kl) + kl_probe_abs_slack)

    audited = []
    eligible = []
    for row in val_rows:
        reasons = []
        if int(row.get("n_val", -1)) != expected_n:
            reasons.append(f"n_val={row.get('n_val')}!={expected_n}")
        if not bool(row.get("encoder_frozen", False)):
            reasons.append("encoder_not_frozen")

        nums = {}
        for k in ("pkt_rec", "in_family_pkt_rec", "nov_pkt_rec", "chn_rec", "pkt_div", "chn_div"):
            v = row.get(k)
            if v is None or not math.isfinite(float(v)):
                reasons.append(f"invalid_{k}")
            else:
                nums[k] = float(v)

        if len(nums) == 6:
            lo_p, hi_p = pocket_div_range
            lo_f, hi_f = full_div_range
            if not (lo_p <= nums["pkt_div"] <= hi_p):
                reasons.append(f"pkt_div={nums['pkt_div']:.2f} out of [{lo_p},{hi_p}]")
            if not (lo_f <= nums["chn_div"] <= hi_f):
                reasons.append(f"chn_div={nums['chn_div']:.2f} out of [{lo_f},{hi_f}]")
            if nums["nov_pkt_rec"] < min_novel_pkt_rec:
                reasons.append(f"nov_pkt_rec={nums['nov_pkt_rec']:.2f}<{min_novel_pkt_rec}")
            if nums["in_family_pkt_rec"] < min_in_family_pkt_rec:
                reasons.append(f"in_fam={nums['in_family_pkt_rec']:.2f}<{min_in_family_pkt_rec}")
            if nums["chn_rec"] < min_full_rec:
                reasons.append(f"chn_rec={nums['chn_rec']:.2f}<{min_full_rec}")

        pkl = row.get("probe_kl_ref_to_policy")
        if kl_limit is not None:
            if pkl is None or not math.isfinite(float(pkl)):
                reasons.append("missing_probe_kl")
            elif float(pkl) > kl_limit:
                reasons.append(f"probe_kl={float(pkl):.5f}>{kl_limit:.5f}")

        ok = len(reasons) == 0
        rec_out = {**row, "guardrail_ok": ok, "reject_reasons": reasons}
        audited.append(rec_out)
        if ok:
            eligible.append(rec_out)

    if not eligible:
        return None, audited

    best_score = max(float(r["pkt_rec"]) for r in eligible)
    tied = [r for r in eligible if best_score - float(r["pkt_rec"]) <= tie_tol_pp + 1e-12]
    tied.sort(
        key=lambda r: (
            -float(r["nov_pkt_rec"]),
            float(r["probe_kl_ref_to_policy"]) if r.get("probe_kl_ref_to_policy") is not None else float("inf"),
            int(r.get("updates", 0)),
        )
    )
    return tied[0], audited
