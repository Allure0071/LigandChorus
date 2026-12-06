"""Unit tests for vectorized feature construction, NPZ validation, and MmapPool."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ligandchorus.data import (
    ADAPTER_CTX_ATOMS,
    MmapPool,
    extract_48_ligand_context,
    extract_ctx48_from_record,
    load_record,
    structure_to_feature_dict,
    vectorized_feature_dict,
)
from tests.conftest import make_synthetic_record, save_record_npz


def _reference_loop_nearest(X: torch.Tensor, Y_g: torch.Tensor, Yt_g: torch.Tensor, k_max: int):
    L = X.shape[0]
    Y = torch.zeros(L, k_max, 3, dtype=torch.float32)
    Yt = torch.zeros(L, k_max, dtype=torch.long)
    Ym = torch.zeros(L, k_max, dtype=torch.float32)
    if Y_g.shape[0] == 0:
        return Y, Yt, Ym
    k = min(k_max, Y_g.shape[0])
    for i in range(L):
        d = torch.linalg.norm(Y_g - X[i, 1], dim=-1)
        idx = torch.argsort(d)[:k]
        Y[i, :k] = Y_g[idx]
        Yt[i, :k] = Yt_g[idx]
        Ym[i, :k] = 1.0
    return Y, Yt, Ym


def test_vectorized_feature_dict_matches_loop_reference(synthetic_record):
    device = torch.device("cpu")
    feat = structure_to_feature_dict(synthetic_record, device, num_ligand_atoms=25)

    X = torch.as_tensor(synthetic_record["X"], dtype=torch.float32)
    Y_g = torch.as_tensor(synthetic_record["Y"], dtype=torch.float32)
    Yt_g = torch.as_tensor(synthetic_record["Y_t"], dtype=torch.long)
    Y_ref, Yt_ref, Ym_ref = _reference_loop_nearest(X, Y_g, Yt_g, 25)

    # Compare sorted distance sets to avoid tie-order ambiguity while verifying exact coordinates
    d_vec = torch.linalg.norm(feat["Y"][0] - X[:, 1:2, :], dim=-1)
    d_ref = torch.linalg.norm(Y_ref - X[:, 1:2, :], dim=-1)
    assert torch.allclose(d_vec, d_ref, atol=1e-5)
    assert torch.equal(feat["Y_m"][0], Ym_ref)
    assert torch.equal(feat["Y_t"][0].sort(dim=-1).values, Yt_ref.sort(dim=-1).values)
    assert feat["xyz_37"].shape == (1, len(X), 37, 3)
    assert torch.equal(feat["xyz_37"][0, :, :4, :], X)
    assert torch.all(feat["xyz_37_m"][0, :, :5] == 1.0)
    assert torch.all(feat["xyz_37_m"][0, :, 5:] == 0.0)


def test_empty_ligand_apo_safe(empty_ligand_record):
    device = torch.device("cpu")
    feat = structure_to_feature_dict(empty_ligand_record, device, include_ctx48=True)
    L = empty_ligand_record["X"].shape[0]
    assert feat["Y"].shape == (1, L, 25, 3)
    assert float(feat["Y_m"].sum()) == 0.0
    Y48, Yt48, Ym48 = feat["_ctx48"]
    assert Y48.shape == (1, L, ADAPTER_CTX_ATOMS, 3)
    assert Yt48.shape == (1, L, ADAPTER_CTX_ATOMS)
    assert float(Ym48.sum()) == 0.0


def test_ym_filtering_and_ctx48():
    rec = make_synthetic_record(length=24, num_atoms=20, seed=11, include_ym=True)
    # 4 tail atoms have Y_m == 0, so only 16 valid ligand atoms should appear
    feat = structure_to_feature_dict(rec, torch.device("cpu"), num_ligand_atoms=25, include_ctx48=True)
    assert int(feat["Y_m"][0, 0].sum().item()) == 16
    Y48, Yt48, Ym48 = feat["_ctx48"]
    assert int(Ym48[0, 0].sum().item()) == 16
    Y48_alt, Yt48_alt, Ym48_alt = extract_ctx48_from_record(rec, feat["X"], torch.device("cpu"))
    assert torch.equal(Y48, Y48_alt)
    assert torch.equal(Yt48, Yt48_alt)
    assert torch.equal(Ym48, Ym48_alt)


def test_load_record_roundtrip_and_boundary_validation(tmp_path: Path, synthetic_record):
    npz_path = save_record_npz(tmp_path / "ok.npz", synthetic_record)
    loaded = load_record(npz_path)
    for key in ("X", "S", "Y", "Y_t", "residue_mask", "chain_labels"):
        assert np.array_equal(loaded[key], synthetic_record[key])

    bad_missing = tmp_path / "missing.npz"
    np.savez(bad_missing, X=synthetic_record["X"])
    with pytest.raises(ValueError, match="Missing structural arrays"):
        load_record(bad_missing)

    bad_shape = dict(synthetic_record)
    bad_shape["Y_t"] = synthetic_record["Y_t"][:-1]
    bad_path = save_record_npz(tmp_path / "bad_shape.npz", bad_shape)
    with pytest.raises(ValueError, match="Y_t must have shape"):
        load_record(bad_path)


def _write_test_mmap_pool(pool_dir: Path, records: list[tuple[dict, dict]]) -> Path:
    pool_dir.mkdir(parents=True, exist_ok=True)
    Xs, Ss, rms, cls, lms, Ys, Yts = [], [], [], [], [], [], []
    offsets = [[0, 0]]
    meta_lines = []
    cur_l, cur_a = 0, 0
    for rec, meta in records:
        L = rec["X"].shape[0]
        A = rec["Y"].shape[0]
        Xs.append(rec["X"].astype(np.float32))
        Ss.append(rec["S"].astype(np.int8))
        rms.append(rec["residue_mask"].astype(np.uint8))
        cls.append(rec["chain_labels"].astype(np.int16))
        lms.append(np.ones((L,), dtype=np.uint8))
        Ys.append(rec["Y"].astype(np.float32))
        Yts.append(rec["Y_t"].astype(np.uint8))
        cur_l += L
        cur_a += A
        offsets.append([cur_l, cur_a])
        meta_lines.append(json.dumps({**meta, "residues": L, "atoms": A}))

    np.concatenate(Xs, axis=0).tofile(pool_dir / "X.bin")
    np.concatenate(Ss, axis=0).tofile(pool_dir / "S.bin")
    np.concatenate(rms, axis=0).tofile(pool_dir / "residue_mask.bin")
    np.concatenate(cls, axis=0).tofile(pool_dir / "chain_labels.bin")
    np.concatenate(lms, axis=0).tofile(pool_dir / "loss_mask.bin")
    np.concatenate(Ys, axis=0).tofile(pool_dir / "Y.bin")
    np.concatenate(Yts, axis=0).tofile(pool_dir / "Y_t.bin")
    np.save(pool_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    (pool_dir / "header.json").write_text(json.dumps({"count": len(records)}), encoding="utf-8")
    (pool_dir / "meta.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    return pool_dir


def test_mmap_pool_date_filter_and_tier2_jitter(tmp_path: Path):
    r0 = make_synthetic_record(length=20, num_atoms=12, seed=1)
    r1 = make_synthetic_record(length=24, num_atoms=18, seed=2)
    r2 = make_synthetic_record(length=18, num_atoms=10, seed=3)
    pool_dir = _write_test_mmap_pool(
        tmp_path / "mmap",
        [
            (r0, {"key": "enz_tier1", "tier": 1, "release_date": "2024-06-01"}),
            (r1, {"key": "enz_tier2", "tier": 2, "release_date": "2025-07-31"}),
            (r2, {"key": "enz_blind_future", "tier": 1, "release_date": "2025-09-01"}),
        ],
    )

    pool = MmapPool(pool_dir, max_release_date="2025-07-31")
    assert len(pool) == 2
    assert [m["key"] for m in pool.meta] == ["enz_tier1", "enz_tier2"]

    device = torch.device("cpu")
    g1 = torch.Generator(device=device).manual_seed(123)
    g2 = torch.Generator(device=device).manual_seed(456)

    # Tier 1 must NOT receive coordinate jitter
    f_t1_a, lm_t1, _ = pool.fetch_on_device(0, device, jitter_sigma=0.15, generator=g1, include_ctx48=True)
    f_t1_b, _, _ = pool.fetch_on_device(0, device, jitter_sigma=0.0, include_ctx48=True)
    assert torch.equal(f_t1_a["Y"], f_t1_b["Y"])
    assert lm_t1.shape == (1, 20)
    assert f_t1_a["_ctx48"][0].shape == (1, 20, ADAPTER_CTX_ATOMS, 3)

    # Tier 2 MUST receive coordinate jitter when jitter_sigma > 0
    f_t2_jit, _, _ = pool.fetch_on_device(1, device, jitter_sigma=0.15, generator=g2)
    f_t2_raw, _, _ = pool.fetch_on_device(1, device, jitter_sigma=0.0)
    assert not torch.equal(f_t2_jit["Y"], f_t2_raw["Y"])
    # Verify vectorized_feature_dict direct call parity on same tensors
    direct = vectorized_feature_dict(
        torch.as_tensor(r0["X"], dtype=torch.float32),
        torch.as_tensor(r0["S"], dtype=torch.long),
        torch.as_tensor(r0["Y"], dtype=torch.float32),
        torch.as_tensor(r0["Y_t"], dtype=torch.long),
        torch.as_tensor(r0["residue_mask"], dtype=torch.float32),
        torch.as_tensor(r0["chain_labels"], dtype=torch.long),
    )
    assert torch.equal(direct["Y"], f_t1_b["Y"])
    assert extract_48_ligand_context(
        direct["X"],
        torch.as_tensor(r0["Y"], dtype=torch.float32),
        torch.as_tensor(r0["Y_t"], dtype=torch.long),
    )[0].shape == (1, 20, ADAPTER_CTX_ATOMS, 3)
