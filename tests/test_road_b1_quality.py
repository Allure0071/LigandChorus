"""Regression tests for missing data, coverage, and shared denominators."""

import json
from pathlib import Path

import pytest

from scripts.ligand_inventory import component_counts, check_cached_context, check_cached_inputs, save_context
from scripts.replay_road_b1_quality import preference_counts, replay, source_overlap

from scripts.road_b1_quality import (
    coverage, entity_count, family_status, index_families, inventory, quality_report, summary_with_quality,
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
    tables = root / "stat_tables"
    shared = source_overlap(tables / "paired_sources.csv", preference_counts(tables))
    assert sum(row["common_scored"] for row in shared.values()) == 232
    assert sum(row["common_retained"] for row in shared.values()) == 148
    assert shared["multi_ligand"]["common_retained"] == 3
