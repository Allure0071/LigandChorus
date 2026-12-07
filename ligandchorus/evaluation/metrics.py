"""Standardized sequence, structural (Kabsch RMSD/TM-score), and paired bootstrap evaluation metrics."""

from typing import Sequence

import numpy as np


def sequence_recovery_and_diversity(
    tokens: np.ndarray,
    native: np.ndarray,
    pocket_positions: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute chain/pocket recovery and pairwise Hamming diversity across sampled sequences `[K, L]`."""
    if tokens.ndim != 2 or tokens.shape[0] < 2:
        raise ValueError("tokens must have shape [K, L] with K >= 2")
    K, L = tokens.shape
    pairs = np.triu_indices(K, k=1)
    matches = tokens == native[None, :]
    chain_rec = float(matches.mean())
    chain_div = float((tokens[pairs[0]] != tokens[pairs[1]]).mean())
    out = {"chain_recovery": chain_rec, "chain_diversity": chain_div}
    if pocket_positions:
        pkt = np.asarray(pocket_positions, dtype=np.int64)
        pkt_toks = tokens[:, pkt]
        out["pocket_recovery"] = float(matches[:, pkt].mean())
        out["pocket_diversity"] = float((pkt_toks[pairs[0]] != pkt_toks[pairs[1]]).mean())
    return out


def kabsch_rmsd_and_tm(coords_pred: np.ndarray, coords_true: np.ndarray) -> tuple[float, float]:
    """Compute optimal rigid-body C-alpha RMSD (Angstrom) and Zhang-Skolnick TM-score via Kabsch SVD."""
    P = np.asarray(coords_pred, dtype=np.float64)
    Q = np.asarray(coords_true, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or P.shape[0] == 0:
        raise ValueError(f"Expected matching [L, 3] coordinate arrays, got {P.shape} and {Q.shape}")
    L = P.shape[0]
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    P_aligned = Pc @ R.T
    sq_dist = ((P_aligned - Qc) ** 2).sum(axis=1)
    rmsd = float(np.sqrt(sq_dist.mean()))
    d0 = 1.24 * (max(L - 15, 1) ** (1.0 / 3.0)) - 1.8 if L > 21 else 0.5
    d0 = max(d0, 0.5)
    tm = float((1.0 / (1.0 + sq_dist / (d0 ** 2))).mean())
    return rmsd, tm


def paired_bootstrap_ci(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261206,
) -> dict:
    """10,000-resample paired bootstrap 95% confidence interval and W/T/L for `a - b`."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("values_a and values_b must be non-empty 1D sequences of identical length")
    diff = a - b
    n = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_delta": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sig_p05": bool(lo > 0.0 or hi < 0.0),
        "wins": int((diff > 1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
    }
