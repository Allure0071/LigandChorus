"""Unit tests for the SimpleFold2-850M dual-referee Road A evaluator."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "reproduction" / "v4_2_eval" / "eval_road_a_simplefold2.py"
spec = importlib.util.spec_from_file_location("eval_road_a_simplefold2", MODULE_PATH)
assert spec is not None and spec.loader is not None
sf2 = importlib.util.module_from_spec(spec)
sys.modules["eval_road_a_simplefold2"] = sf2
spec.loader.exec_module(sf2)


def _rotation_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_protenix_entry_to_of3_query_variants():
    entry = {
        "name": "test_complex",
        "sequences": [
            {"proteinChain": {"sequence": "ACDEFGHIK"}},
            {"proteinChain": {"sequence": "LMNPQRSTV"}},
            {"ligand": {"ligand": "CCD_ATP"}},
            {"ion": {"ion": "ZN"}},
        ],
    }
    q = sf2.protenix_entry_to_of3_query(entry)
    assert q["chains"] == [
        {"molecule_type": "protein", "chain_ids": ["A"], "sequence": "ACDEFGHIK"},
        {"molecule_type": "protein", "chain_ids": ["B"], "sequence": "LMNPQRSTV"},
        {"molecule_type": "ligand", "chain_ids": ["C"], "ccd_codes": ["ATP"]},
        {"molecule_type": "ligand", "chain_ids": ["D"], "ccd_codes": ["ZN"]},
    ]


def test_protenix_entry_to_of3_query_rejects_invalid():
    with pytest.raises(ValueError, match="sequences"):
        sf2.protenix_entry_to_of3_query({"name": "empty", "sequences": []})
    with pytest.raises(ValueError, match="Unsupported"):
        sf2.protenix_entry_to_of3_query({"name": "bad", "sequences": [{"rnaSequence": {"sequence": "AUG"}}]})


def test_score_structure_se3_invariance_and_ligand_gates():
    rng = np.random.default_rng(7)
    nat_ca = rng.normal(0.0, 10.0, size=(30, 3))
    nat_y = rng.normal(0.0, 2.0, size=(6, 3))
    pkt_idx = [0, 3, 5, 8, 12, 17]
    R = _rotation_z(1.1)
    shift = np.array([15.0, -7.0, 4.0])

    # Exact rigid transform -> perfect score
    sc_ok = sf2.score_structure_against_native(nat_ca @ R.T + shift, nat_y @ R.T + shift, nat_ca, pkt_idx, nat_y)
    assert sc_ok["scTM"] == 1.0
    assert sc_ok["scRMSD"] == 0.0
    assert sc_ok["pkt_global"] == 0.0
    assert sc_ok["ligC"] == 0.0
    assert sc_ok["n_lig_atoms"] == 6
    assert sc_ok["pass_phys_strict"] is True

    # Ligand shifted > 3.0 A -> backbone/pocket pass, ligand/phys fail
    lig_far = (nat_y + np.array([4.0, 0.0, 0.0])) @ R.T + shift
    sc_lig = sf2.score_structure_against_native(nat_ca @ R.T + shift, lig_far, nat_ca, pkt_idx, nat_y)
    assert sc_lig["pass_tm08"] is True
    assert sc_lig["pass_pktg2"] is True
    assert sc_lig["pass_lig3"] is False
    assert sc_lig["pass_phys_strict"] is False

    # Missing ligand atoms -> ligC is None, strict phys fails
    sc_nolig = sf2.score_structure_against_native(nat_ca, np.zeros((0, 3)), nat_ca, pkt_idx, nat_y)
    assert sc_nolig["ligC"] is None
    assert sc_nolig["n_lig_atoms"] == 0
    assert sc_nolig["pass_phys_strict"] is False

    # CA length mismatch raises
    with pytest.raises(ValueError, match="mismatch"):
        sf2.score_structure_against_native(nat_ca[:-1], nat_y, nat_ca, pkt_idx, nat_y)


def _mock_summary(model_key: str, rows: list[tuple[str, float, float, float]]) -> dict:
    return {
        "model_key": model_key,
        "per_enzyme": [
            {
                "key": k,
                "pass_phys_strict": phys,
                "pass_tm08": 100.0,
                "pass_pktg2": 100.0,
                "pass_lig3": phys,
                "scTM": tm,
                "scRMSD": 1.5,
                "pkt_global": pkt_g,
                "pkt_local": 0.6,
                "ligC": 2.0,
            }
            for k, phys, pkt_g, tm in rows
        ],
    }


def test_compare_dual_referee_verdicts_and_wt_both_split():
    keys = [f"p{i}" for i in range(10)]
    ptx_a = _mock_summary("base", [(k, 0.0, 2.0, 0.90) for k in keys])
    ptx_b = _mock_summary("m5_1", [(k, 100.0, 1.0, 0.95) for k in keys])
    # SimpleFold2 agrees on pass_phys_strict and pkt_global, disagrees on scTM
    sf2_a = _mock_summary("base", [(k, 0.0, 2.2, 0.96) for k in keys])
    sf2_b = _mock_summary("m5_1", [(k, 100.0, 1.1, 0.88) for k in keys])
    wt_sf2 = set(keys[:6])

    rep = sf2.compare_dual_referee(ptx_a, ptx_b, sf2_a, sf2_b, wt_sf2_keys=wt_sf2, n_boot=500, seed=42)
    assert rep["confidence_blending"] is False
    assert rep["coverage"]["n_common_all"] == 10
    assert rep["coverage"]["n_wt_both"] == 6

    m_all = rep["common_all"]["metrics"]
    assert m_all["pass_phys_strict"]["verdict"] == "consistent_improve"
    assert m_all["pkt_global"]["verdict"] == "consistent_improve"
    assert m_all["scTM"]["verdict"] == "referee_disagreement"
    assert rep["common_all"]["per_enzyme_agreement"]["scTM"]["opposite_direction"] == 10
    assert rep["wt_both"]["n"] == 6

    # Determinism check
    rep2 = sf2.compare_dual_referee(ptx_a, ptx_b, sf2_a, sf2_b, wt_sf2_keys=wt_sf2, n_boot=500, seed=42)
    assert rep["common_all"]["metrics"]["pkt_global"] == rep2["common_all"]["metrics"]["pkt_global"]

    md = sf2.render_comparison_markdown(rep)
    assert "consistent_improve" in md
    assert "referee_disagreement" in md


CLEAN64_PATH = Path(__file__).resolve().parents[1] / "reproduction" / "v4_2_eval" / "eval_clean64_simplefold2.py"
c64_spec = importlib.util.spec_from_file_location("eval_clean64_simplefold2", CLEAN64_PATH)
assert c64_spec is not None and c64_spec.loader is not None
c64 = importlib.util.module_from_spec(c64_spec)
sys.modules["eval_clean64_simplefold2"] = c64
c64_spec.loader.exec_module(c64)


def _mock_clean64_fam(key: str, *, passed: bool, passed_ma: bool, sctm: float, lig_rmsd: float, pred_atoms: int = 20) -> dict:
    return {
        "key": key,
        "panel": "dev" if key.startswith("dev_") else "cat",
        "raw_key": key.split("_", 1)[1],
        "samples": [
            {
                "clash_free": passed,
                "pass_tm08": sctm >= 0.80,
                "pass_motif15": passed,
                "pass_lig3": lig_rmsd <= 3.0,
                "pass_phys_strict": passed,
                "scTM": sctm,
                "scRMSD": 1.2,
                "pkt_global": 1.0,
                "motif_bb_global_rmsd": 0.9 if passed else 2.2,
                "motif_cb_global_rmsd": 1.0,
                "lig_rmsd_pkt": lig_rmsd,
                "trajectory_audit": [
                    {"passed": passed, "passed_metal_aware": passed_ma, "predicted_atoms": pred_atoms}
                ],
            }
        ],
    }


def test_clean64_summarize_aligned63_and_missing_ligand_atoms():
    fams = [
        _mock_clean64_fam("dev_4m7t", passed=False, passed_ma=False, sctm=0.85, lig_rmsd=4.0, pred_atoms=0),
        _mock_clean64_fam("dev_7r8p", passed=True, passed_ma=True, sctm=0.95, lig_rmsd=1.5, pred_atoms=28),
        _mock_clean64_fam("cat_1gsa", passed=True, passed_ma=True, sctm=0.92, lig_rmsd=1.8, pred_atoms=16),
    ]
    s = c64._summarize_condition(fams)
    assert s["n_families"] == 3
    assert s["n_samples_total"] == 3
    assert s["n_missing_ligand_atoms"] == 1
    assert s["cat_strict_pct"] == round(100.0 * 2.0 / 3.0, 2)
    assert s["cat_strict_aligned63_pct"] == 100.0


def test_compare_clean64_dual_verdicts_and_determinism():
    keys = ["dev_4m7t", "dev_a", "dev_b", "cat_c", "cat_d", "cat_e"]
    ptx_a = {"condition": "a", "per_enzyme": [_mock_clean64_fam(k, passed=False, passed_ma=False, sctm=0.88, lig_rmsd=3.5) for k in keys]}
    ptx_b = {"condition": "b", "per_enzyme": [_mock_clean64_fam(k, passed=True, passed_ma=True, sctm=0.95, lig_rmsd=1.5) for k in keys]}
    # SF2 agrees on cat_strict/cat_strict_ma, disagrees on lig_rmsd_pkt
    sf2_a = {"condition": "a", "per_enzyme": [_mock_clean64_fam(k, passed=False, passed_ma=False, sctm=0.90, lig_rmsd=1.2) for k in keys]}
    sf2_b = {"condition": "b", "per_enzyme": [_mock_clean64_fam(k, passed=True, passed_ma=True, sctm=0.94, lig_rmsd=3.2) for k in keys]}
    wt_sf2 = set(keys[:-1])

    r1 = c64.compare_clean64_dual(ptx_a, ptx_b, sf2_a, sf2_b, wt_sf2_keys=wt_sf2, n_boot=500, seed=42)
    r2 = c64.compare_clean64_dual(ptx_a, ptx_b, sf2_a, sf2_b, wt_sf2_keys=wt_sf2, n_boot=500, seed=42)
    assert r1["confidence_blending"] is False
    assert r1["all_64"]["n"] == 6
    assert r1["aligned_63"]["n"] == 5
    assert r1["wt_both"]["n"] == 5
    m = r1["all_64"]["metrics"]
    assert m["cat_strict_pct"]["verdict"] == "consistent_improve"
    assert m["cat_strict_ma_pct"]["verdict"] == "consistent_improve"
    assert m["lig_rmsd_pkt"]["verdict"] == "referee_disagreement"
    assert r1 == r2
