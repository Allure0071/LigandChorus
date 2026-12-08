"""Offline deterministic unit tests for Road B-1 catalytic-site inpainting benchmark."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_road_b1_inpainting import (
    adflip_fixed_sample_inpaint,
    build_anchor_entry,
    compute_motif_geometry_metrics,
    compute_second_shell_positions,
    sample_ar_inpaint,
    sample_v3_inpaint,
    score_inpainting_tokens,
    write_fixed_beta_backbone_pdb,
)
from ligandchorus._vendor.model_utils import ProteinMPNN
from ligandchorus.models import DecodingPreset
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from tests.conftest import build_tiny_v3_stage2


def test_anchor_and_second_shell_partition_disjoint(synthetic_record):
    L = len(synthetic_record["S"])
    # Make residue 4 a native HIS near metal (Z=30/26) and residue 6 an M-CSA anchor
    rec = {k: v.copy() for k, v in synthetic_record.items()}
    native_tok = rec["S"].copy()
    native_tok[4] = AA_TO_IDX["H"]
    native_tok[6] = AA_TO_IDX["D"]
    native_seq = tokens_to_sequence(native_tok)

    row = {"key": "syn1", "modality": "catalytic_metal", "ec1": "3", "family_id": "F1", "is_post_lmpnn": False}
    ref = {"native_sequence": native_seq, "pocket_positions": list(range(12))}
    mcsa = {"key": "syn1", "catalytic_positions_0based": [6]}
    ch_idx = np.arange(L, dtype=np.int64)

    anchor = build_anchor_entry(row, rec, ch_idx, ref, mcsa, second_shell_cutoff=6.5)
    assert anchor is not None
    fixed_set = set(anchor["fixed_positions_0based"])
    assert 6 in fixed_set
    assert len(anchor["second_shell_positions_0based"]) > 0
    assert fixed_set.isdisjoint(anchor["second_shell_positions_0based"])
    assert fixed_set.isdisjoint(anchor["unfixed_pocket_positions_0based"])
    assert fixed_set.isdisjoint(anchor["unfixed_chain_positions_0based"])
    assert len(fixed_set) + len(anchor["unfixed_chain_positions_0based"]) == L


def test_v3_and_ar_inpaint_100pct_locked_on_blinded_record(synthetic_record):
    device = torch.device("cpu")
    L = len(synthetic_record["S"])
    # Simulate sequence-blinded EnzBench-Dev record (all-GLY / all-MASK S)
    blind_rec = {k: v.copy() for k, v in synthetic_record.items()}
    blind_rec["S"] = np.full(L, AA_TO_IDX["G"], dtype=np.int64)

    fixed_pos = [3, 5, 9]
    fixed_map = {3: AA_TO_IDX["H"], 5: AA_TO_IDX["D"], 9: AA_TO_IDX["S"]}

    # 1. LigandChorus V3-M5
    v3 = build_tiny_v3_stage2(device).eval()
    preset = DecodingPreset(
        name="tiny_test",
        inside=0.25,
        outside=0.30,
        rounds=4,
        refine_rounds=1,
        remask_frac=0.25,
        shell_bonus=-0.15,
        use_bf16=False,
    )
    tok_v3 = sample_v3_inpaint(
        v3,
        "v3_stage2",
        blind_rec,
        device,
        preset,
        full_fixed_positions=fixed_pos,
        fixed_token_map=fixed_map,
        samples=4,
        seed=123,
    ).numpy()
    assert tok_v3.shape == (4, L)
    for p, aa_idx in fixed_map.items():
        assert np.all(tok_v3[:, p] == aa_idx)

    # 2. Official LigandMPNN (no sidechain context)
    ar_lig = ProteinMPNN(
        node_features=64,
        edge_features=64,
        hidden_dim=64,
        num_encoder_layers=1,
        num_decoder_layers=1,
        k_neighbors=16,
        device=device,
        atom_context_num=25,
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=False,
    ).eval()
    tok_ar = sample_ar_inpaint(
        ar_lig,
        blind_rec,
        device,
        full_fixed_positions=fixed_pos,
        fixed_token_map=fixed_map,
        samples=4,
        temperature=0.10,
        seed=123,
    ).numpy()
    assert tok_ar.shape == (4, L)
    for p, aa_idx in fixed_map.items():
        assert np.all(tok_ar[:, p] == aa_idx)

    # 3. Official ProteinMPNN (no ligand)
    pmpnn = ProteinMPNN(
        node_features=64,
        edge_features=64,
        hidden_dim=64,
        num_encoder_layers=1,
        num_decoder_layers=1,
        k_neighbors=16,
        device=device,
        model_type="protein_mpnn",
    ).eval()
    tok_p = sample_ar_inpaint(
        pmpnn,
        blind_rec,
        device,
        full_fixed_positions=fixed_pos,
        fixed_token_map=fixed_map,
        samples=4,
        temperature=0.10,
        seed=123,
    ).numpy()
    assert tok_p.shape == (4, L)
    for p, aa_idx in fixed_map.items():
        assert np.all(tok_p[:, p] == aa_idx)


def test_score_inpainting_strict_lock_and_unfixed_metrics():
    native = np.array([AA_TO_IDX[c] for c in "ACDEFGHIKL"], dtype=np.int64)
    anchor = {
        "key": "toy",
        "fixed_positions_0based": [1, 4],
        "second_shell_positions_0based": [0, 2, 3, 5],
        "unfixed_pocket_positions_0based": [0, 2, 3, 5],
        "unfixed_chain_positions_0based": [0, 2, 3, 5, 6, 7, 8, 9],
    }
    # All unfixed positions wrong, fixed positions exact -> unfixed recovery MUST be 0.0 (zero inflation!)
    tok = np.tile((native + 1) % 20, (3, 1))
    tok[:, [1, 4]] = native[[1, 4]]
    m = score_inpainting_tokens(tok, native, anchor, require_locked=True)
    assert m["anchor_lock_rate"] == 1.0
    assert m["second_shell_recovery"] == 0.0
    assert m["unfixed_pocket_recovery"] == 0.0
    assert m["unfixed_chain_recovery"] == 0.0

    # Corrupting one locked residue must raise AssertionError
    tok_bad = tok.copy()
    tok_bad[1, 4] = (native[4] + 3) % 20
    with pytest.raises(AssertionError, match="Fixed catalytic anchor violation"):
        score_inpainting_tokens(tok_bad, native, anchor, require_locked=True)


def test_write_fixed_beta_backbone_pdb_for_lasermpnn(tmp_path: Path):
    src = tmp_path / "backbone.pdb"
    dst = tmp_path / "backbone_fixbeta.pdb"
    src.write_text(
        "\n".join(
            [
                "ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00 20.00           N",
                "ATOM      2  CA  GLY A   1       1.000   0.000   0.000  1.00 20.00           C",
                "ATOM      3  N   GLY A   2       4.000   0.000   0.000  1.00 35.00           N",
                "ATOM      4  CA  GLY A   2       5.000   0.000   0.000  1.00 35.00           C",
                "HETATM    5 ZN    ZN B 101       5.500   2.000   0.000  1.00 10.00          ZN",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    matched = write_fixed_beta_backbone_pdb(src, dst, [(np.array([5.0, 0.0, 0.0]), "HIS")])
    assert matched == 1
    out_lines = dst.read_text(encoding="utf-8").splitlines()
    # Residue 1 stays GLY with B-factor 0.00
    assert out_lines[0][17:20] == "GLY" and out_lines[0][60:66].strip() == "0.00"
    assert out_lines[1][17:20] == "GLY" and out_lines[1][60:66].strip() == "0.00"
    # Residue 2 becomes HIS with B-factor 1.00 and NO extra sidechain atoms
    assert out_lines[2][17:20] == "HIS" and out_lines[2][60:66].strip() == "1.00"
    assert out_lines[3][17:20] == "HIS" and out_lines[3][60:66].strip() == "1.00"
    # HETATM preserved verbatim
    assert out_lines[4].startswith("HETATM") and "ZN" in out_lines[4]
    assert len(out_lines) == 6


def test_adflip_inpaint_pins_anchors_under_high_noise():
    seen_initial_samples = []

    class _DummyDenoiser(torch.nn.Module):
        def forward(self, noisy_data, t_tensor):
            # 22 classes (2..21 AAs, 0=<MASK>)
            L = noisy_data.shape[1]
            logits = torch.zeros((1, L, 22), dtype=torch.float32)
            # Strongly favor class 5 everywhere so only explicit pinning can protect fixed tokens
            logits[:, :, 5] = 8.0
            return logits, None

    class _DummyFlow:
        def __init__(self):
            self.model = _DummyDenoiser()

        def corrupt_data_by_sample(self, data, t, samples):
            seen_initial_samples.append(samples.clone())
            return t, samples

    flow = _DummyFlow()
    data = {
        "residue_token": torch.zeros(12, dtype=torch.long),
        "is_center": torch.ones(12, dtype=torch.bool),
        "is_protein": torch.ones(12, dtype=torch.bool),
    }
    res_tokens = {"<MASK>": 0}
    torch.manual_seed(0)
    out, _ = adflip_fixed_sample_inpaint(
        flow,
        data,
        res_tokens,
        fixed_indices=[2, 7],
        fixed_token_ids=[11, 17],
        dt=0.25,
        temp=0.1,
        noise=1.0,
    )
    # Fixed anchors must already be present at step 0 and survive every noisy CTMC step
    assert int(seen_initial_samples[0][0, 2]) == 11
    assert int(seen_initial_samples[0][0, 7]) == 17
    assert int(out[2]) == 11
    assert int(out[7]) == 17
    # Unfixed positions must be unmasked (not 0)
    unfixed = [i for i in range(12) if i not in (2, 7)]
    assert all(int(out[i]) != 0 for i in unfixed)


def test_motif_geometry_metrics_se3_invariant(synthetic_record):
    nat_bb = synthetic_record["X"].astype(np.float64)
    nat_y = synthetic_record["Y"].astype(np.float64)
    # Apply arbitrary rigid rotation + translation
    theta = 0.73
    R_true = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    shift = np.array([12.5, -4.2, 8.8], dtype=np.float64)
    pred_bb = nat_bb @ R_true.T + shift
    pred_y = nat_y @ R_true.T + shift

    # Recover alignment via Kabsch on CA
    from eval_enzbench_dev_3d import kabsch_full

    _, R_glb, t_p, t_q, _, _ = kabsch_full(pred_bb[:, 1, :], nat_bb[:, 1, :])
    g = compute_motif_geometry_metrics(pred_bb, nat_bb, pred_y, nat_y, [3, 4, 5], R_glb, t_p, t_q)
    assert g["motif_bb_global_rmsd"] == 0.0
    assert g["motif_bb_local_rmsd"] == 0.0
    assert g["motif_cb_global_rmsd"] == 0.0
    assert g["motif_lig_dist_mae"] == 0.0

    # Perturbing motif backbone must yield non-zero RMSD
    pred_bb_pert = pred_bb.copy()
    pred_bb_pert[[3, 4, 5]] += np.array([1.2, 0.0, 0.0])
    _, R2, t_p2, t_q2, _, _ = kabsch_full(pred_bb_pert[:, 1, :], nat_bb[:, 1, :])
    g2 = compute_motif_geometry_metrics(pred_bb_pert, nat_bb, pred_y, nat_y, [3, 4, 5], R2, t_p2, t_q2)
    assert g2["motif_bb_global_rmsd"] > 0.5


def test_attribution_did_and_paired_diff_bootstrap():
    from eval_road_b1_attribution import _did_boot, _paired_diff_boot

    # Construct 20 enzymes where model A improves by -0.20 under locking while model B worsens by +0.05
    a_free = {f"e{i}": {"pkt_global": 1.20 + 0.01 * i} for i in range(20)}
    a_lock = {f"e{i}": {"pkt_global": 1.00 + 0.01 * i} for i in range(20)}
    b_free = {f"e{i}": {"pkt_global": 1.10 + 0.01 * i} for i in range(20)}
    b_lock = {f"e{i}": {"pkt_global": 1.15 + 0.01 * i} for i in range(20)}

    diff_a = _paired_diff_boot(a_lock, a_free, ["pkt_global"])["pkt_global"]
    assert diff_a["mean_delta"] == pytest.approx(-0.20, abs=1e-4)
    assert diff_a["sig_p05"] is True

    did = _did_boot(a_lock, a_free, b_lock, b_free, ["pkt_global"])["pkt_global"]
    assert did["mean_delta"] == pytest.approx(-0.25, abs=1e-4)
    assert did["sig_p05"] is True
    assert did["losses"] == 20

