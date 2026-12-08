"""Unit & end-to-end tests for metrics, unified infer CLI, clean scripts, and legacy shims."""

import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from ligandchorus.evaluation import kabsch_rmsd_and_tm, paired_bootstrap_ci, sequence_recovery_and_diversity
from ligandchorus.infer import main as infer_main
from ligandchorus.model import build_model as build_v1_model
from ligandchorus.rl_rewards import tokens_to_sequence
from tests.conftest import build_tiny_v3_stage2, make_synthetic_record, save_record_npz

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sequence_recovery_and_diversity_exact():
    native = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    tokens = np.array(
        [
            [0, 1, 2, 3, 4],  # 100% recovery
            [0, 1, 2, 9, 9],  # 60% recovery; differs from row 0 at 2/5 positions
        ],
        dtype=np.int64,
    )
    m = sequence_recovery_and_diversity(tokens, native, pocket_positions=[0, 3])
    assert np.isclose(m["chain_recovery"], 0.8)
    assert np.isclose(m["chain_diversity"], 0.4)
    assert np.isclose(m["pocket_recovery"], 0.75)
    assert np.isclose(m["pocket_diversity"], 0.5)


def test_kabsch_rmsd_and_tm_se3_invariance_and_reflection_guard(synthetic_record):
    ca = synthetic_record["X"][:, 1, :].astype(np.float64)

    # Proper rotation (det = +1) + translation
    angle = 1.13
    R = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t = np.array([12.5, -7.2, 4.1], dtype=np.float64)
    ca_rot = ca @ R.T + t
    rmsd, tm = kabsch_rmsd_and_tm(ca_rot, ca)
    assert rmsd < 1e-6
    assert tm > 0.999999

    # Mirror reflection (det = -1) on a chiral helix cannot be superimposed by a proper rotation
    ca_mirror = ca.copy()
    ca_mirror[:, 0] *= -1.0
    rmsd_ref, tm_ref = kabsch_rmsd_and_tm(ca_mirror, ca)
    assert rmsd_ref > 0.5
    assert tm_ref < 0.99


def test_paired_bootstrap_ci_detects_shift():
    a = np.linspace(1.0, 2.0, 40)
    b = a - 0.5
    res = paired_bootstrap_ci(a, b, n_boot=2000, seed=1)
    assert res["sig_p05"] is True
    assert res["wins"] == 40 and res["losses"] == 0
    assert res["ci95"][0] > 0.0

    same = paired_bootstrap_ci(a, a, n_boot=500, seed=1)
    assert same["sig_p05"] is False
    assert same["ties"] == 40


def test_unified_infer_cli_end_to_end_v3_and_v1(tmp_path: Path, synthetic_record):
    npz_path = save_record_npz(tmp_path / "enzyme.npz", synthetic_record)
    L = synthetic_record["X"].shape[0]

    # V3 Stage 2 / M5 checkpoint with preset + FASTA export
    v3_ckpt = build_tiny_v3_stage2("cpu").save_checkpoint(tmp_path / "v3_s2.pt")
    out_npy = tmp_path / "v3_samples.npy"
    out_fa = tmp_path / "v3_samples.fasta"
    infer_main(
        [
            "--input", str(npz_path),
            "--weights", str(v3_ckpt),
            "--preset", "v3_m5_fast_3p1",
            "--device", "cpu",
            "--samples", "4",
            "--seed", "12",
            "--output", str(out_npy),
            "--fasta", str(out_fa),
        ]
    )
    arr = np.load(out_npy, allow_pickle=False)
    assert arr.shape == (4, L)
    assert int(arr.min()) >= 0 and int(arr.max()) < 20
    fa_lines = out_fa.read_text(encoding="utf-8").strip().splitlines()
    assert len(fa_lines) == 8
    assert fa_lines[0].startswith(">enzyme_sample_000")
    assert fa_lines[1] == tokens_to_sequence(arr[0])

    # Legacy V1 checkpoint without --preset (exact E18 flag compatibility)
    v1_ckpt = tmp_path / "v1.pt"
    torch.save(build_v1_model("cpu").state_dict(), v1_ckpt)
    out_v1 = tmp_path / "v1_samples.npy"
    infer_main(
        [
            "--input", str(npz_path),
            "--weights", str(v1_ckpt),
            "--device", "cpu",
            "--samples", "3",
            "--steps", "4",
            "--output", str(out_v1),
        ]
    )
    arr_v1 = np.load(out_v1, allow_pickle=False)
    assert arr_v1.shape == (3, L)


def test_eval_panel_and_train_v3_m5_scripts_smoke(tmp_path: Path):
    rec = make_synthetic_record(length=24, num_atoms=20, seed=55)
    npz_path = save_record_npz(tmp_path / "enz1.npz", rec)
    v3_model = build_tiny_v3_stage2("cpu")
    with torch.no_grad():
        v3_model.adapter.gate.fill_(0.1)
    ckpt = v3_model.save_checkpoint(tmp_path / "stage2.pt")

    # 1. scripts/eval_panel.py smoke test
    panel_file = tmp_path / "panel.jsonl"
    panel_file.write_text(
        json.dumps({"key": "enz1", "npz_path": str(npz_path), "pocket_positions": [2, 3, 4, 5]}) + "\n",
        encoding="utf-8",
    )
    eval_out = tmp_path / "eval_report.json"
    pred_out = tmp_path / "preds.jsonl"
    proc_eval = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_panel.py"),
            "--panel", str(panel_file),
            "--weights", str(ckpt),
            "--preset", "v3_m5_fast_3p1",
            "--device", "cpu",
            "--samples", "3",
            "--output", str(eval_out),
            "--save-predictions", str(pred_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert eval_out.is_file() and pred_out.is_file(), proc_eval.stderr
    report = json.loads(eval_out.read_text(encoding="utf-8"))
    assert report["model_kind"] == "v3_stage2"
    assert report["num_structures"] == 1
    assert "pocket_recovery" in report["summary"]

    # 2. scripts/train_v3_m5.py --smoke test (cached VespaG + ThermoMPNN mode on CPU)
    evo_cache = tmp_path / "evo_cache"
    evo_cache.mkdir()
    L = rec["X"].shape[0]
    rng = np.random.default_rng(7)
    np.savez(
        evo_cache / "enz1.npz",
        vespag_v2=rng.normal(0.0, 1.0, size=(L, 20)).astype(np.float32),
        thermompnn25=rng.normal(-0.2, 0.8, size=(L, 20)).astype(np.float32),
    )
    evo_pool = tmp_path / "evo_pool.jsonl"
    evo_pool.write_text(json.dumps({"key": "enz1", "npz_path": str(npz_path)}) + "\n", encoding="utf-8")

    wt_seq = tokens_to_sequence(rec["S"])
    loser_seq = tokens_to_sequence((rec["S"] + 1) % 20)
    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text(
        json.dumps(
            {
                "key": "enz1",
                "npz_path": str(npz_path),
                "winner_seq": wt_seq,
                "loser_seq": loser_seq,
                "shell_positions": [2, 3, 4, 5],
                "dG_gain": 6.5,
                "pocket_dth_sum": 0.4,
                "pocket_dvg": 0.1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Minimal 1-structure MmapPool for Plan A SFT replay
    mmap_dir = tmp_path / "planA_mmap"
    mmap_dir.mkdir()
    rec["X"].astype(np.float32).tofile(mmap_dir / "X.bin")
    rec["S"].astype(np.int8).tofile(mmap_dir / "S.bin")
    rec["residue_mask"].astype(np.uint8).tofile(mmap_dir / "residue_mask.bin")
    rec["chain_labels"].astype(np.int16).tofile(mmap_dir / "chain_labels.bin")
    np.ones((L,), dtype=np.uint8).tofile(mmap_dir / "loss_mask.bin")
    rec["Y"].astype(np.float32).tofile(mmap_dir / "Y.bin")
    rec["Y_t"].astype(np.uint8).tofile(mmap_dir / "Y_t.bin")
    np.save(mmap_dir / "offsets.npy", np.asarray([[0, 0], [L, rec["Y"].shape[0]]], dtype=np.int64))
    (mmap_dir / "header.json").write_text(json.dumps({"count": 1}), encoding="utf-8")
    (mmap_dir / "meta.jsonl").write_text(
        json.dumps({"key": "gen1", "tier": 1, "release_date": "2024-01-01", "residues": L, "atoms": int(rec["Y"].shape[0])}) + "\n",
        encoding="utf-8",
    )

    train_out = tmp_path / "m5_out"
    proc_train = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_v3_m5.py"),
            "--stage2-ckpt", str(ckpt),
            "--pairs-file", str(pairs_file),
            "--evo-pool", str(evo_pool),
            "--evo-cache-dir", str(evo_cache),
            "--general-mmap", str(mmap_dir),
            "--out-dir", str(train_out),
            "--device", "cpu",
            "--smoke",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_train.returncode == 0, f"STDOUT:\n{proc_train.stdout}\nSTDERR:\n{proc_train.stderr}"
    assert (train_out / "v3_stage2_m5_last.pt").is_file()
    proto = json.loads((train_out / "protocol.json").read_text(encoding="utf-8"))
    assert proto["encoder_bitwise_unchanged"] is True
    assert proto["updates"] == 2


def test_legacy_reproduction_import_shims():
    legacy_modules = [
        "ligandchorus",
        "ligandchorus.features",
        "ligandchorus.model",
        "ligandchorus.v2_model",
        "ligandchorus.records",
        "ligandchorus.sampling",
        "ligandchorus.grpo",
        "ligandchorus.rl_rewards",
        "ligandchorus.benchmark",
        "ligandchorus.validation",
        "ligandchorus.infer",
    ]
    for name in legacy_modules:
        mod = importlib.import_module(name)
        assert mod is not None


def test_v31_audit_covalent_component_splitting():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from eval_road_a_v31_audit import _split_covalent_components

    # Two disconnected organic molecules + 1 coordinated Mg2+ + 1 intact VO4 oxo-anion merged under one HETATM key
    elems = ["C", "C", "O", "N", "C", "MG", "V", "O", "O", "O", "O"]
    coords = np.array(
        [
            [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.7, 0.0, 0.0],          # mol A (3 atoms)
            [10.0, 0.0, 0.0], [11.4, 0.0, 0.0],                          # mol B (2 atoms)
            [2.7, 2.0, 0.0],                                             # Mg2+ 2.0A from O (must stay singleton)
            [20.0, 0.0, 0.0], [21.7, 0.0, 0.0], [18.3, 0.0, 0.0],        # VO4 oxo-anion (5 atoms, V-O=1.7A)
            [20.0, 1.7, 0.0], [20.0, -1.7, 0.0],
        ],
        dtype=np.float64,
    )
    ents = _split_covalent_components(elems, coords, "LIG", ("L", "1", "", "LIG"))
    sizes = sorted(len(e["elems"]) for e in ents)
    assert sizes == [1, 2, 3, 5], f"Unexpected split sizes: {sizes}"
    assert any(e["elems"] == ["MG"] for e in ents)
    assert any(sorted(e["elems"]) == ["O", "O", "O", "O", "V"] for e in ents)
