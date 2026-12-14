"""Offline regression tests for Step 3-4 post-training prep (zero PyTorch dependency)."""

import json
import random

import pytest

from scripts.mine_multiligand_pref_candidates import (
    has_genuine_multi_ligand,
    main as miner_main,
    select_candidates,
)
from scripts.preference_sampling import (
    PreferencePairSampler,
    effective_count,
    parse_modality_weights,
    validate_preference_pool_provenance,
)


def _skewed_pool():
    pairs = []
    # 5 organic sources x 6 pairs = 30 pairs
    for i in range(5):
        for j in range(6):
            pairs.append({
                "key": f"1or{i}",
                "modality": "organic_small_mol",
                "winner_seq": f"AAAA{i}{j}",
                "loser_seq": f"BBBB{i}{j}",
            })
    # 3 metal sources x 4 pairs = 12 pairs
    for i in range(3):
        for j in range(4):
            pairs.append({
                "key": f"2mt{i}",
                "modality": "catalytic_metal",
                "winner_seq": f"CCCC{i}{j}",
                "loser_seq": f"DDDD{i}{j}",
            })
    # 2 covalent sources (1 with 5 pairs, 1 with 1 pair) = 6 pairs
    for j in range(5):
        pairs.append({"key": "3cv0", "modality": "covalent", "winner_seq": f"E{j}", "loser_seq": f"F{j}"})
    pairs.append({"key": "3cv1", "modality": "covalent", "winner_seq": "E9", "loser_seq": "F9"})
    # 1 multi_ligand source x 2 pairs = 2 pairs (4% raw share)
    for j in range(2):
        pairs.append({"key": "4ml0", "modality": "multi_ligand", "winner_seq": f"G{j}", "loser_seq": f"H{j}"})
    # 1 short_peptide source x 2 pairs = 2 pairs
    for j in range(2):
        pairs.append({"key": "5sp0", "modality": "short_peptide", "winner_seq": f"I{j}", "loser_seq": f"J{j}"})
    return pairs


def test_preference_sampler_uniform_source_and_modality_balanced():
    pool = _skewed_pool()
    assert len(pool) == 52

    # 1. Uniform reflects raw skewed pair share (organic ~57.7%, multi_ligand ~3.8%)
    u_sampler = PreferencePairSampler(pool, mode="uniform")
    rng = random.Random(20261214)
    for _ in range(4000):
        u_sampler.sample(rng)
    u_draw = u_sampler.draw_summary()
    assert u_draw["total_draws"] == 4000
    assert u_draw["per_modality"]["organic_small_mol"]["share_pct"] > 50.0
    assert u_draw["per_modality"]["multi_ligand"]["share_pct"] < 6.0

    # 2. Source-balanced equalizes 5-pair vs 1-pair covalent sources
    s_sampler = PreferencePairSampler(pool, mode="source_balanced", max_pairs_per_source=4)
    assert len(s_sampler.by_source["3cv0"]) == 4
    assert len(s_sampler.by_source["1or0"]) == 4
    rng = random.Random(20261214)
    for _ in range(6000):
        s_sampler.sample(rng)
    c0 = s_sampler.draws_by_source["3cv0"]
    c1 = s_sampler.draws_by_source["3cv1"]
    assert abs(c0 - c1) / max(c0, c1) < 0.15

    # 3. Modality-balanced lifts multi_ligand to target 15% and organic down to 25%
    m_sampler = PreferencePairSampler(pool, mode="modality_balanced", modality_weights="default")
    rng = random.Random(20261214)
    for _ in range(5000):
        m_sampler.sample(rng)
    m_draw = m_sampler.draw_summary()
    assert 12.5 <= m_draw["per_modality"]["multi_ligand"]["share_pct"] <= 17.5
    assert 22.5 <= m_draw["per_modality"]["organic_small_mol"]["share_pct"] <= 27.5
    assert m_draw["source_coverage_pct"] == 100.0
    assert m_sampler.pool_summary()["target_modality_probs"]["multi_ligand"] == 0.15

    # Equal weights mode
    eq_sampler = PreferencePairSampler(pool, mode="modality_balanced", modality_weights="equal")
    assert eq_sampler.modality_probs["multi_ligand"] == pytest.approx(0.20)
    assert parse_modality_weights('{"multi_ligand": 0.4, "covalent": 0.6}') == {
        "multi_ligand": 0.4,
        "covalent": 0.6,
    }
    assert effective_count([10, 10, 10, 10]) == 4.0


def test_preference_pool_provenance_detects_duplicates_and_blocked_pdbs():
    pool = [
        {"key": "1u3g_A", "modality": "multi_ligand", "winner_seq": "MAAA", "loser_seq": "MBBB"},
        {"key": "1u3g_A", "modality": "multi_ligand", "winner_seq": "MAAA", "loser_seq": "MBBB"},
        {"key": "7xyz_B", "modality": "covalent", "winner_seq": "MCCC", "loser_seq": "MDDD"},
    ]
    audit = validate_preference_pool_provenance(pool, blocked_pdbs=["1U3G", "4M7T"])
    assert audit["duplicate_ordered_pairs"] == 1
    assert audit["blocked_pdb_overlap"] == ["1u3g"]
    assert audit["n_unique_sources"] == 2


def test_multiligand_candidate_miner_filters_dedup_and_non_destructive(tmp_path):
    assert has_genuine_multi_ligand({"ligand_component": "GOL+SO4"}) is False
    assert has_genuine_multi_ligand({"ligand_component": "ADP+MG"}) is True
    assert has_genuine_multi_ligand({"ligand_instances": [{"ccd": "ZN", "atoms": 1}, {"ccd": "ZN", "atoms": 1}]}) is True

    records = [
        # Good novel multi-ligand crystal (best resolution)
        {"key": "1ml1_A", "pdb_id": "1ml1", "modality": "multi_ligand", "release_date": "2024-06-01",
         "resolution": 1.6, "tier": "tier1", "ligand_component": "NAD+ZN", "c30_cluster": "cl_1"},
        # Same c30 cluster -> should be deduplicated
        {"key": "1ml2_A", "pdb_id": "1ml2", "modality": "multi_ligand", "release_date": "2024-05-01",
         "resolution": 1.8, "tier": "tier1", "ligand_component": "NAD+ZN", "c30_cluster": "cl_1"},
        # Post-cutoff date -> MUST be dropped
        {"key": "9new_A", "pdb_id": "9new", "modality": "multi_ligand", "release_date": "2025-08-01",
         "resolution": 1.2, "tier": "tier1", "ligand_component": "ATP+MG", "c30_cluster": "cl_new"},
        # Artifact-only pseudo multi-ligand -> MUST be dropped
        {"key": "2art_A", "pdb_id": "2art", "modality": "multi_ligand", "release_date": "2023-01-10",
         "resolution": 1.5, "tier": "tier1", "ligand_component": "GOL+EDO+SO4", "c30_cluster": "cl_art"},
        # AFDB Tier-2 -> MUST be dropped when require_crystal=True
        {"key": "3afd_A", "pdb_id": "3afd", "modality": "multi_ligand", "release_date": "2023-01-10",
         "resolution": 1.5, "tier": "tier2_afdb", "ligand_component": "ADP+MG", "c30_cluster": "cl_afdb"},
        # Blocked eval PDB -> MUST be dropped
        {"key": "4m7t_A", "pdb_id": "4m7t", "modality": "multi_ligand", "release_date": "2020-01-01",
         "resolution": 1.9, "tier": "tier1", "ligand_component": "SAM+SF4+25W", "c30_cluster": "cl_blk"},
        # Valid short peptide
        {"key": "5pep_A", "pdb_id": "5pep", "modality": "short_peptide", "release_date": "2022-03-15",
         "resolution": 2.0, "tier": "tier1", "ligand_component": "ALA-GLY-SER", "c30_cluster": "cl_pep"},
    ]

    selected, manifest = select_candidates(
        records,
        target_counts={"multi_ligand": 5, "short_peptide": 5},
        blocked_pdbs=["4M7T"],
    )
    assert [r["key"] for r in selected] == ["1ml1_A", "5pep_A"]
    assert manifest["drop_reasons"]["release_date_blocked"] == 1
    assert manifest["drop_reasons"]["artifact_only_multiligand"] == 1
    assert manifest["drop_reasons"]["non_crystal_tier"] == 1
    assert manifest["drop_reasons"]["blocked_pdb"] == 1
    assert manifest["per_modality"]["multi_ligand"]["skipped_duplicate_cluster"] == 1

    # End-to-end CLI test + non-destructive output directory guard
    meta_p = tmp_path / "meta.jsonl"
    meta_p.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    blk_p = tmp_path / "blocked.txt"
    blk_p.write_text("4m7t\n", encoding="utf-8")
    out_dir = tmp_path / "mined_v2"
    miner_main([
        "--metadata-jsonl", str(meta_p),
        "--out-dir", str(out_dir),
        "--target-multiligand", "5",
        "--target-short-peptide", "5",
        "--blocked-panel", str(blk_p),
    ])
    assert (out_dir / "candidates_expanded.jsonl").is_file()
    out_manifest = json.loads((out_dir / "mining_manifest.json").read_text(encoding="utf-8"))
    assert out_manifest["selected_keys"] == ["1ml1_A", "5pep_A"]
    with pytest.raises(FileExistsError):
        miner_main(["--metadata-jsonl", str(meta_p), "--out-dir", str(out_dir)])
