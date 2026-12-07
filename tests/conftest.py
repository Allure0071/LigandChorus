"""Deterministic synthetic structural fixtures for offline LigandChorus unit tests."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ligandchorus.models.v3 import CatalyticShellAdapter, LigandChorusV3, build_v3_stage1_model


def make_synthetic_record(
    length: int = 36,
    num_atoms: int = 32,
    *,
    seed: int = 42,
    include_ym: bool = False,
) -> dict[str, np.ndarray]:
    """Generate a well-conditioned helical backbone + active-site ligand cluster near residues 0..10."""
    rng = np.random.default_rng(seed)
    idx = np.arange(length, dtype=np.float32)

    # Smooth right-handed helix along z so residues 0..10 are pocket and residues >=22 are far (>15 A)
    theta = idx * (2.0 * np.pi / 3.6)
    r = 2.3
    ca = np.stack([r * np.cos(theta), r * np.sin(theta), idx * 1.5], axis=-1)
    n_atom = ca + np.array([-0.9, 0.8, -0.7], dtype=np.float32)
    c_atom = ca + np.array([0.9, -0.6, 0.8], dtype=np.float32)
    o_atom = c_atom + np.array([0.4, -0.9, 0.3], dtype=np.float32)
    X = np.stack([n_atom, ca, c_atom, o_atom], axis=1).astype(np.float32)

    S = rng.integers(0, 20, size=(length,), dtype=np.int64)
    residue_mask = np.ones((length,), dtype=np.float32)
    chain_labels = np.zeros((length,), dtype=np.int64)

    if num_atoms == 0:
        Y = np.zeros((0, 3), dtype=np.float32)
        Y_t = np.zeros((0,), dtype=np.int64)
    else:
        # Place ligand atoms near residues 2..6 (includes a close covalent-proximity atom and metals)
        center = ca[4] + np.array([2.2, 0.0, 0.0], dtype=np.float32)
        offsets = rng.normal(0.0, 1.6, size=(num_atoms, 3)).astype(np.float32)
        Y = center[None, :] + offsets
        # Force atom 0 very close to residue 4 virtual-Cb to trigger covalent proximity
        Y[0] = ca[4] + np.array([1.5, 0.0, 0.0], dtype=np.float32)
        elem_palette = np.array([6, 7, 8, 15, 16, 17, 30, 26], dtype=np.int64)
        Y_t = elem_palette[np.arange(num_atoms) % len(elem_palette)]

    rec: dict[str, np.ndarray] = {
        "X": X,
        "S": S,
        "Y": Y,
        "Y_t": Y_t,
        "residue_mask": residue_mask,
        "chain_labels": chain_labels,
    }
    if include_ym and num_atoms > 0:
        ym = np.ones((num_atoms,), dtype=np.float32)
        ym[-4:] = 0.0
        rec["Y_m"] = ym
    return rec


def save_record_npz(path: Path, record: dict[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **record)
    return path


def build_tiny_v3_stage2(device: torch.device | str = "cpu", *, seed: int = 7) -> LigandChorusV3:
    torch.manual_seed(seed)
    base = build_v3_stage1_model(
        device,
        encoder_weights_path=None,
        enc_dim=128,
        hidden_dim=64,
        num_decoder_layers=2,
        use_vcb=True,
        use_edge_update=True,
        decoder_dropout=0.0,
    )
    adapter = CatalyticShellAdapter(hidden_dim=64, n_heads=4).to(device)
    return LigandChorusV3(base, adapter).to(device)


@pytest.fixture
def synthetic_record() -> dict[str, np.ndarray]:
    return make_synthetic_record(length=36, num_atoms=32, seed=42)


@pytest.fixture
def empty_ligand_record() -> dict[str, np.ndarray]:
    return make_synthetic_record(length=28, num_atoms=0, seed=99)
