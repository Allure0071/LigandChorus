"""Vectorized feature construction for LigandChorus V1, V2, and V3 models."""

from pathlib import Path

import numpy as np
import torch

ADAPTER_CTX_ATOMS = 48


def vectorized_feature_dict(
    X: torch.Tensor,
    S: torch.Tensor,
    Y_global: torch.Tensor,
    Y_t_global: torch.Tensor,
    residue_mask: torch.Tensor,
    chain_labels: torch.Tensor,
    *,
    num_ligand_atoms: int = 25,
) -> dict:
    """Build LigandMPNN feature_dict on tensor device (empty-ligand safe, zero Python loops)."""
    device = X.device
    L = X.shape[0]
    Y = torch.zeros(L, num_ligand_atoms, 3, device=device, dtype=torch.float32)
    Y_t = torch.zeros(L, num_ligand_atoms, device=device, dtype=torch.long)
    Y_m = torch.zeros(L, num_ligand_atoms, device=device, dtype=torch.float32)

    if Y_global.shape[0] > 0:
        Ca = X[:, 1, :]
        distances = torch.cdist(Ca, Y_global)
        num_atoms = min(num_ligand_atoms, Y_global.shape[0])
        _, nearest_indices = torch.topk(distances, num_atoms, dim=1, largest=False)
        Y[:, :num_atoms] = Y_global[nearest_indices]
        Y_t[:, :num_atoms] = Y_t_global[nearest_indices]
        Y_m[:, :num_atoms] = 1.0

    X_b = X.unsqueeze(0)
    S_b = S.unsqueeze(0)
    mask = residue_mask.unsqueeze(0)
    chain_mask = torch.ones_like(mask)
    R_idx = torch.arange(L, device=device).unsqueeze(0)
    bias = torch.zeros(1, L, 21, device=device, dtype=torch.float32)

    xyz_37 = torch.zeros(1, L, 37, 3, device=device, dtype=torch.float32)
    xyz_37_m = torch.zeros(1, L, 37, device=device, dtype=torch.float32)
    xyz_37[:, :, :4, :] = X_b
    xyz_37_m[:, :, :4] = 1.0

    N_b, Ca_b, C_b = X_b[:, :, 0, :], X_b[:, :, 1, :], X_b[:, :, 2, :]
    b = Ca_b - N_b
    c = C_b - Ca_b
    a = torch.cross(b, c, dim=-1)
    xyz_37[:, :, 4, :] = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca_b
    xyz_37_m[:, :, 4] = 1.0

    return {
        "X": X_b,
        "S": S_b,
        "Y": Y.unsqueeze(0),
        "Y_t": Y_t.unsqueeze(0),
        "Y_m": Y_m.unsqueeze(0),
        "mask": mask,
        "chain_mask": chain_mask,
        "R_idx": R_idx,
        "chain_labels": chain_labels.unsqueeze(0),
        "bias": bias,
        "temperature": 0.1,
        "batch_size": 1,
        "symmetry_residues": [[]],
        "symmetry_weights": [[]],
        "xyz_37": xyz_37,
        "xyz_37_m": xyz_37_m,
    }


def extract_48_ligand_context(
    X_backbone: torch.Tensor,
    Y_global: torch.Tensor,
    Y_t_global: torch.Tensor,
    *,
    num_atoms: int = ADAPTER_CTX_ATOMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract nearest `num_atoms` (default 48) ligand atoms per residue for CatalyticShellAdapter."""
    device = X_backbone.device
    L = X_backbone.shape[1]
    Y48 = torch.zeros(1, L, num_atoms, 3, device=device, dtype=torch.float32)
    Yt48 = torch.zeros(1, L, num_atoms, device=device, dtype=torch.long)
    Ym48 = torch.zeros(1, L, num_atoms, device=device, dtype=torch.float32)
    if Y_global.shape[0] > 0:
        Ca = X_backbone[0, :, 1, :]
        d = torch.cdist(Ca, Y_global)
        k = min(num_atoms, Y_global.shape[0])
        _, idx = torch.topk(d, k, dim=1, largest=False)
        Y48[0, :, :k] = Y_global[idx]
        Yt48[0, :, :k] = Y_t_global[idx]
        Ym48[0, :, :k] = 1.0
    return Y48, Yt48, Ym48


def _filtered_ligand_tensors(structure: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    Y_g = torch.as_tensor(structure["Y"], dtype=torch.float32, device=device)
    Yt_g = torch.as_tensor(structure["Y_t"], dtype=torch.long, device=device)
    if "Y_m" in structure:
        ym_g = torch.as_tensor(structure["Y_m"], dtype=torch.float32, device=device) > 0.5
        Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
    return Y_g, Yt_g


def extract_ctx48_from_record(
    structure: dict,
    X_backbone: torch.Tensor,
    device,
    *,
    num_atoms: int = ADAPTER_CTX_ATOMS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience wrapper extracting 48-atom context directly from a structural record dict."""
    Y_g, Yt_g = _filtered_ligand_tensors(structure, device)
    return extract_48_ligand_context(X_backbone, Y_g, Yt_g, num_atoms=num_atoms)


def structure_to_feature_dict(
    structure: dict,
    device,
    num_ligand_atoms: int = 25,
    *,
    include_ctx48: bool = False,
) -> dict:
    """Convert a structural tensor record into a LigandMPNN/LigandChorus feature_dict."""
    X = torch.as_tensor(structure["X"], dtype=torch.float32, device=device)
    S = torch.as_tensor(structure["S"], dtype=torch.long, device=device)
    residue_mask = torch.as_tensor(structure["residue_mask"], dtype=torch.float32, device=device)
    chain_labels = torch.as_tensor(structure["chain_labels"], dtype=torch.long, device=device)
    Y_g, Yt_g = _filtered_ligand_tensors(structure, device)

    feat = vectorized_feature_dict(
        X, S, Y_g, Yt_g, residue_mask, chain_labels, num_ligand_atoms=num_ligand_atoms
    )
    if include_ctx48:
        feat["_ctx48"] = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
    return feat


def load_record(path: str | Path) -> dict:
    """Read and validate a structural NPZ record without loading pickled objects."""
    keys = ("X", "S", "Y", "Y_t", "residue_mask", "chain_labels")
    with np.load(path, allow_pickle=False) as archive:
        missing = set(keys) - set(archive.files)
        if missing:
            raise ValueError(f"Missing structural arrays in {path}: {', '.join(sorted(missing))}")
        record = {key: archive[key] for key in keys}
        if "Y_m" in archive.files:
            record["Y_m"] = archive["Y_m"]

    backbone, atoms = record["X"], record["Y"]
    if backbone.ndim != 3 or backbone.shape[1:] != (4, 3) or not backbone.shape[0]:
        raise ValueError("X must describe at least one residue with coordinates shaped [L, 4, 3]")
    if atoms.ndim != 2 or atoms.shape[1] != 3:
        raise ValueError("Y must have shape [A, 3]")
    for key in ("S", "residue_mask", "chain_labels"):
        if record[key].shape != (len(backbone),):
            raise ValueError(f"{key} must have shape [L]")
    if record["Y_t"].shape != (len(atoms),):
        raise ValueError("Y_t must have shape [A]")
    return record
