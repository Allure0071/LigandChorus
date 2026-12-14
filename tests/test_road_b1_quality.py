"""Regression tests for missing data, coverage, and shared denominators."""

import json
from pathlib import Path

import pytest

from scripts.ligand_inventory import component_counts, check_cached_context, check_cached_inputs, save_context, save_context_keys
from scripts.replay_road_b1_quality import preference_counts, replay, source_overlap

from scripts.road_b1_quality import (
    compute_clashes_detailed, coverage, entity_count, family_status, index_families, inventory, protein_elements_from_res_heavy, quality_report, summary_with_quality,
)


def family(key, status="aligned"):
    rows = [
        {"index": i, "rank_available": True, "coverage": status, "passed": i == 0}
        for i in range(5)
    ]
    sample = {"sample_idx": 0, "trajectory_audit": rows, "pass_catalytic_strict": True}
    return {"key": key, "samples": [sample]}


def test_inventory_preserves_copies_and_entity_boundaries():
    job = {"sequences": [{"proteinChain": {}}, {"ion": {"count": 2}}, {"ligand": {}}]}
    assert entity_count(job) == 3
    ref = inventory([{"elems": ["A", "B"]}, {"elems": ["C"]}])
    assert coverage(ref, inventory([{"elems": ["C"]}, {"elems": ["B", "A"]}]), 2) == "aligned"
    assert coverage(ref, inventory([{"elems": ["A"]}, {"elems": ["B", "C"]}]), 2) == "atom_inventory"
    assert coverage(ref, ref[:1], 1) == "entity_count"
    assert coverage(ref, ref[:1], 2) == "output_count"
    assert coverage([], [], 0) != "aligned"


def test_common_strata_and_sampling():
    a = index_families([family("one"), family("two"), family("three")])
    b = index_families([family("one"), family("two", "entity_count")])
    result = quality_report({"a": a, "b": b}, 1, 5)
    assert result["family_keys"]["mismatch"] == ["two"]
    assert result["family_keys"]["incomplete"] == ["three"]
    assert result["strata"]["aligned"]["a"] == {
        "n_families": 1, "top1_pct": 100, "equal_pct": 20, "majority_pct": 0,
    }
    assert result["strata"]["all_observed"]["b"]["n_families"] == 2
    with pytest.raises(ValueError):
        index_families([family("one"), family("one")])


def test_bad_trajectory_not_counted_as_loss():
    samples = family("x")["samples"]
    rows = samples[0]["trajectory_audit"]
    rows[1]["rank_available"] = False
    assert family_status(samples, 1, 5) == "incomplete"
    rows[1]["rank_available"] = True
    rows[-1]["index"] = 0
    assert family_status(samples, 1, 5) == "incomplete"
    assert family_status(samples * 2, 2, 5) == "incomplete"


def test_legacy_summary_has_no_invented_coverage():
    summary = {"name": "old", "k_per_enzyme": 1, "ode_samples": 5}
    data = {"summary": summary, "per_enzyme": [{"key": "x", "samples": [{"sample_idx": 0}]}]}
    report = summary_with_quality(data)
    assert report["quality"]["family_keys"]["unknown"] == ["x"]
    assert report["quality"]["strata"] == {}
    assert "quality" not in summary


def test_instance_counts_survive_flattened_export(tmp_path):
    path = tmp_path / "legacy.pdb"
    rows = [
        f"HETATM{i:5d}   XX LIG L   1    {i:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00          XX"
        for i in (1, 2)
    ]
    path.write_text("\n".join(rows))
    assert component_counts(path, ["XX"], None, {"XX"}) == {"XX": 2}
    assert component_counts(path, ["LIG"], [{"ccd": "LIG", "atoms": 2}], set()) == {"LIG": 1}
    with pytest.raises(ValueError):
        component_counts(path, ["LIG"], [{"ccd": "LIG", "atoms": 1}], set())
    path.write_text("\n".join([rows[0], rows[0]]))
    with pytest.raises(ValueError):
        component_counts(path, ["XX"], None, {"XX"})


def test_changed_context_rejects_stale_outputs(tmp_path):
    first = {"name": "entry", "sequences": [{}, {"ion": {"count": 1}}]}
    changed = {"name": "entry", "sequences": [{}, {"ion": {"count": 2}}]}
    path = tmp_path / "wt.json"
    path.write_text(json.dumps([first]))
    check_cached_inputs(path, [first])
    with pytest.raises(ValueError):
        check_cached_inputs(path, [changed])
    save_context(tmp_path, {"entry": first}, [({"anchor": {"key": "entry"}}, 0, "entry__s0")])
    check_cached_context(tmp_path, {"entry": first})
    with pytest.raises(ValueError):
        check_cached_context(tmp_path, {"entry": changed})


def test_archived_quality_snapshot():
    root = Path(__file__).resolve().parents[1] / "reproduction/enzbench_catinpaint/quality_20261214"
    report = replay(root / "p0table", 4, 5)
    assert report["strata"]["all_observed"]["3+1"]["top1_pct"] == 55.0
    assert report["strata"]["aligned"]["3+1"]["n_families"] == 48
    assert len(report["inventory_review"]["multiplicity_changed"]) == 12
    assert len(report["zero_design_and_wt_passes"]) == 6
    assert sum(report["metal_flags_evidence"]["3+1"].values()) == 43
    crystal = report["crystal_review"]
    assert len(crystal["inventory_findings"]) == 10
    assert sum(sum(x.values()) for x in crystal["contact_evidence"].values()) == 343
    assert crystal["contact_evidence"]["3+1"] == {
        "fully_supported": 1, "mixed": 1, "link_only": 17, "no_matching_link": 11, "uncertain": 13,
    }
    assert crystal["uncertain_reasons"]["3+1"] == {
        "copies_none_short": 6, "copies_disagree": 3, "partial_not_short": 2, "different_residue": 2,
    }
    tables = root / "stat_tables"
    shared = source_overlap(tables / "paired_sources.csv", preference_counts(tables))
    assert sum(row["common_scored"] for row in shared.values()) == 232
    assert sum(row["common_retained"] for row in shared.values()) == 148
    assert shared["multi_ligand"]["common_retained"] == 3


def test_lock_interaction():
    from scripts.replay_lock_interaction import audit

    folder = Path(__file__).resolve().parents[1] / "reproduction/enzbench_catinpaint/quality_20261214/p0table"
    rows = list(audit(folder))
    assert len(rows) == 63
    values = {(r["group"], r["metric"], r["contrast"]): r["pp"] for r in rows}
    assert values["all", "top1", "gap_locked"] == pytest.approx(-650 / 70)
    assert values["all", "mean5", "interaction"] == pytest.approx(-550 / 70)
    assert values["aligned", "majority", "gap_locked"] == pytest.approx(25 / 48)


def test_impossible_votes(tmp_path):
    from scripts.replay_lock_interaction import paired_data

    keys = [f"A,{model},{k}" for model in ("S2", "3+1", "31", "31M5") for k in range(4)]
    (tmp_path / "trajectory.csv").write_text(
        "id,model,sample,j,best,fail\n" + "".join(key + ",0,0,C\n" for key in keys)
    )
    (tmp_path / "unlocked_votes.csv").write_text("id,model,sample,passes,top1\nA,S2,0,0,1\n")
    with pytest.raises(ValueError, match="Inconsistent unlocked votes"):
        paired_data(tmp_path, ["A"])


def test_wt_archive_separation():
    folder = Path(__file__).resolve().parents[1] / "reproduction/enzbench_catinpaint/quality_20261214/p0table"
    result = replay(folder, 4, 5)
    rows = result["wt_family_review"]
    assert result["wt_observations_per_family"] == {1: 30, 5: 40}
    assert len(result["wt_zero_observed_passes"]) == 27
    assert sum(r["supplement_passes"] is not None for r in rows.values()) == 8
    assert rows["D18"]["primary_passes"] == 0 and rows["D18"]["supplement_passes"] == 4
    assert rows["C34"]["supplement_passes"] is None
    assert rows["D29"]["supplement_passes"] == 0
    aligned = {k for k, v in rows.items() if v["zero_design_and_wt"] and v["design_coverage"] == "aligned"}
    assert aligned == {"C34", "D29"}


def test_bad_wt_supplement(tmp_path):
    from scripts.replay_road_b1_quality import wt_review

    header = "id,fail_0,fail_1,fail_2,fail_3,fail_4\n"
    for body in ("D01,L,X,,,\n", "D01,,,,,\nD01,,,,,\n", "D02,,,,,\n"):
        (tmp_path / "wt_supplement.csv").write_text(header + body)
        with pytest.raises(ValueError):
            wt_review(tmp_path, {"D01": {0: "L"}}, {})


def test_reconciled_tables(tmp_path):
    from scripts.reconcile_archive import build, export

    root = Path(__file__).resolve().parents[1] / "reproduction/enzbench_catinpaint/quality_20261214"
    tables = build(root)
    assert len(tables["aligned"]) == 48
    data = {r["id"]: r for r in tables["inventory"]}
    assert len(data) == 70
    assert sum(r["reconciled_count"] is None for r in data.values()) == 10
    assert data["C36"]["reconciled_count"] == 3 and data["C36"]["archive_count"] == 1
    assert data["D18"]["reconciled_count"] is None
    assert len(tables["paired_scored"]) == 232
    assert sum(r["neither"] for r in tables["retention"]) == 34
    assert sum(r["both"] for r in tables["retention"]) == 148
    assert sum(r["only_v31"] for r in tables["retention"]) == 29
    export(tables, tmp_path / "tables")
    with pytest.raises(FileExistsError):
        export(tables, tmp_path / "tables")


def test_joint_counts_preserve_distribution(tmp_path):
    from scripts.reconcile_archive import paired_tables

    (tmp_path / "Preference_pool.csv").write_text("pool,id,mod,kept\nM5,1,x,1\nM5,2,x,3\n")
    (tmp_path / "Preference_pairs.csv").write_text("pool,id\nM5,1\nM5,2\nM5,2\nM5,2\n")
    (tmp_path / "paired_sources.csv").write_text("source,category,V3,V31\n1,x,2,\n2,x,2,\n")
    with pytest.raises(ValueError, match="distribution"):
        paired_tables(tmp_path)


def test_reject_orphaned_cache(tmp_path):
    from scripts.ligand_inventory import check_wt_cache

    job = {"name": "A", "sequences": [{}, {"value": 1}]}
    folder = tmp_path / "run"
    folder.mkdir()
    (tmp_path / "run.json").write_text(json.dumps({
        "per_enzyme": [{"key": "A", "samples": [{"sample_idx": 0}, {"sample_idx": 1}]}]
    }))
    with pytest.raises(ValueError, match="Missing input provenance"):
        check_cached_context(folder, {"A": job})
    (folder / "protenix_inputs.json").write_text(json.dumps([dict(job, name="A__s0")]))
    with pytest.raises(ValueError, match="Missing input provenance"):
        check_cached_context(folder, {"A": job})
    (folder / "contexts.json").write_text(json.dumps({"A": job["sequences"][1:]}))
    check_cached_context(folder, {"A": job})
    path = folder / "preds" / "A"
    path.mkdir(parents=True)
    (path / "cached.cif").touch()
    with pytest.raises(ValueError, match="Missing WT input"):
        check_wt_cache(folder, [job])
    (folder / "protenix_inputs_todo.json").write_text(json.dumps([job]))
    check_wt_cache(folder, [job])
    with pytest.raises(ValueError, match="Duplicate"):
        check_wt_cache(folder, [job, job])


def test_swapped_source_ids_rejected_even_if_histogram_matches(tmp_path):
    from scripts.reconcile_archive import paired_tables

    (tmp_path / "Preference_pool.csv").write_text("pool,id,mod,kept\nM5,1,x,0\nM5,2,x,1\n31M5,1,x,0\n")
    (tmp_path / "Preference_pairs.csv").write_text("pool,id\nM5,2\n")
    (tmp_path / "paired_sources.csv").write_text("source,category,V3,V31\n1,x,0,0\n2,x,1,\n")
    links = tmp_path / "source_links.csv"
    links.write_text("source,M5,31M5\n1,2,1\n2,1,\n")
    with pytest.raises(ValueError, match="Source link mismatch"):
        paired_tables(tmp_path)
    links.write_text("source,M5,31M5\n1,1,1\n2,2,\n")
    assert len(paired_tables(tmp_path)[0]) == 1


def test_save_context_keys_and_road_a_cache_guard(tmp_path):
    first = {"name": "1abc", "sequences": [{"proteinChain": {"sequence": "AAA"}}, {"ion": {"ion": "ZN", "count": 1}}]}
    changed = {"name": "1abc", "sequences": [{"proteinChain": {"sequence": "AAA"}}, {"ion": {"ion": "ZN", "count": 2}}]}
    work = tmp_path / "m5"
    (tmp_path / "m5.json").write_text(json.dumps({
        "per_enzyme": [{"key": "1abc", "samples": [{"sample_idx": 0}, {"sample_idx": 1}]}]
    }))
    with pytest.raises(ValueError, match="Missing input provenance"):
        check_cached_context(work, {"1abc": first})
    save_context_keys(work, {"1abc": first}, ["1abc"])
    check_cached_context(work, {"1abc": first})
    with pytest.raises(ValueError, match="Inventory changed"):
        check_cached_context(work, {"1abc": changed})


def test_metal_aware_clash_sensitivity_preserves_primary_rule():
    import numpy as np

    res_heavy = [{"NE2": np.array([0.0, 0.0, 0.0]), "CB": np.array([5.0, 0.0, 0.0]), "SE": np.array([9.0, 0.0, 0.0])}]
    elems = protein_elements_from_res_heavy(res_heavy)
    assert elems == ["N", "C", "SE"]
    prot = np.array([res_heavy[0]["NE2"], res_heavy[0]["CB"], res_heavy[0]["SE"]], dtype=np.float64)

    # 1. Zn-NE2 at 1.92 A: primary still flags clash (<2.0 A), metal-aware separates coordination band [1.75, 2.00)
    zn_coord = [{"elems": ["ZN"], "coords": np.array([[1.92, 0.0, 0.0]])}]
    d1 = compute_clashes_detailed(prot, zn_coord, "catalytic_metal", prot_elems=elems)
    assert d1 == {
        "raw_clashes": 1,
        "noncov_clashes": 1,
        "non_metal_clashes": 0,
        "metal_severe_clashes": 0,
        "metal_coord_near": 1,
        "metal_aware_clashes": 0,
    }

    # 2. Severe Zn-NE2 overlap at 1.60 A (<1.75 A): flagged by both primary and metal-aware
    zn_severe = [{"elems": ["ZN"], "coords": np.array([[1.60, 0.0, 0.0]])}]
    d2 = compute_clashes_detailed(prot, zn_severe, "catalytic_metal", prot_elems=elems)
    assert d2["noncov_clashes"] == 1 and d2["metal_severe_clashes"] == 1 and d2["metal_aware_clashes"] == 1

    # 3. Zn-CB (metal-carbon) at 1.90 A: NOT a donor atom -> still flagged as severe/clash
    zn_carbon = [{"elems": ["ZN"], "coords": np.array([[6.90, 0.0, 0.0]])}]
    d3 = compute_clashes_detailed(prot, zn_carbon, "catalytic_metal", prot_elems=elems)
    assert d3["noncov_clashes"] == 1 and d3["metal_coord_near"] == 0 and d3["metal_aware_clashes"] == 1

    # 4. Covalent ligand junction (1.55 A + 1.90 A non-metal) excluded consistently
    cov_lig = [{"elems": ["C", "O"], "coords": np.array([[1.55, 0.0, 0.0], [1.90, 0.0, 0.0]])}]
    d4 = compute_clashes_detailed(prot, cov_lig, "covalent", prot_elems=elems)
    assert d4["raw_clashes"] == 2 and d4["noncov_clashes"] == 0 and d4["metal_aware_clashes"] == 0


def test_dev_v2_input_builder_fail_closed_and_non_destructive(tmp_path):
    from scripts.build_dev_protenix_inputs_v2 import DEFAULT_ADJUDICATION, write_clean_dev_inputs

    adj = json.loads(DEFAULT_ADJUDICATION.read_text(encoding="utf-8"))
    assert len(adj["copy_count_fixes"]) == 2
    assert len(adj["disputed_10"]) == 10
    assert all(r["status"] == "approved" for r in adj["copy_count_fixes"] + adj["disputed_10"])

    def job(name, extra):
        return {"name": name, "sequences": [{"proteinChain": {"sequence": "MAAA", "count": 1}}] + extra}

    legacy = [
        job("1jgt", [{"ligand": {"ligand": "CCD_APC", "count": 1}}]),
        job("4zvf", [{"ligand": {"ligand": "CCD_GAV", "count": 1}}, {"ion": {"ion": "CA", "count": 1}}]),
        job("5cxl", [{"ion": {"ion": "CA", "count": 1}}]),
        job("2pbj", [{"ligand": {"ligand": "CCD_GSH", "count": 1}}, {"ligand": {"ligand": "CCD_HEM", "count": 1}}, {"ion": {"ion": "FE", "count": 1}}]),
        job("9uyc", [{"ligand": {"ligand": "CCD_HEM", "count": 1}}, {"ion": {"ion": "FE", "count": 1}}]),
        job("4m7t", [{"ligand": {"ligand": "CCD_25W", "count": 1}}, {"ligand": {"ligand": "CCD_SAM", "count": 1}}, {"ion": {"ion": "FE", "count": 1}}]),
        job("1u3g", [{"ligand": {"ligand": "CCD_PO4", "count": 1}}, {"ligand": {"ligand": "CCD_ADP", "count": 1}}, {"ligand": {"ligand": "CCD_THF", "count": 1}}]),
        job("2ddx", [{"ligand": {"ligand": "CCD_GOL", "count": 1}}, {"ion": {"ion": "MG", "count": 1}}]),
        job("4ytb", [{"ligand": {"ligand": "CCD_AZI", "count": 1}}, {"ligand": {"ligand": "CCD_GLN", "count": 1}}, {"ligand": {"ligand": "CCD_ASP", "count": 1}}]),
        job("2z8p", [{"proteinChain": {"sequence": "GEATVYA", "count": 1}}]),
        job("3hds", [{"proteinChain": {"sequence": "ASWSA", "count": 1}}]),
        job("3wwc", [{"ligand": {"ligand": "CCD_BUA", "count": 1}}]),
        job("4i9j", [{"ligand": {"ligand": "CCD_XP5", "count": 1}}]),
    ]
    src_dir = tmp_path / "legacy"
    src_dir.mkdir()
    src_file = src_dir / "protenix_inputs.json"
    src_file.write_text(json.dumps(legacy), encoding="utf-8")

    # Must refuse writing into legacy source directory
    with pytest.raises(ValueError, match="distinct from legacy"):
        write_clean_dev_inputs(src_file, DEFAULT_ADJUDICATION, src_dir)

    # Must fail closed if any disputed family is pending_signoff
    pending_adj = json.loads(DEFAULT_ADJUDICATION.read_text(encoding="utf-8"))
    pending_adj["disputed_10"][3]["status"] = "pending_signoff"
    pending_path = tmp_path / "pending_adj.json"
    pending_path.write_text(json.dumps(pending_adj), encoding="utf-8")
    with pytest.raises(ValueError, match="pending_signoff"):
        write_clean_dev_inputs(src_file, pending_path, tmp_path / "v2_strict", use_recommended=False)

    # Approved build succeeds cleanly without --use-recommended and verifies Option A fixes
    out_dir = tmp_path / "v2_final"
    manifest = write_clean_dev_inputs(src_file, DEFAULT_ADJUDICATION, out_dir)
    assert manifest["mode"] == "approved_final"
    assert manifest["n_legacy_entries"] == 13
    assert manifest["n_v2_entries"] == 7
    assert set(manifest["changed_keys"]) == {"4zvf", "5cxl", "2pbj", "9uyc", "4m7t", "1u3g"}
    assert set(manifest["excluded_keys"]) == {"2ddx", "4ytb", "2z8p", "3hds", "3wwc", "4i9j"}

    v2 = {e["name"]: e for e in json.loads((out_dir / "protenix_inputs_v2.json").read_text(encoding="utf-8"))}
    assert v2["4zvf"]["sequences"][2] == {"ion": {"ion": "CA", "count": 2}}
    assert v2["5cxl"]["sequences"][1] == {"ion": {"ion": "CA", "count": 2}}
    assert len(v2["2pbj"]["sequences"]) == 3
    assert len(v2["9uyc"]["sequences"]) == 2
    assert v2["4m7t"]["sequences"][3] == {"ligand": {"ligand": "CCD_SF4", "count": 1}}
    assert len(v2["1u3g"]["sequences"]) == 3

    # Must refuse overwriting an existing output directory
    with pytest.raises(FileExistsError):
        write_clean_dev_inputs(src_file, DEFAULT_ADJUDICATION, out_dir)
