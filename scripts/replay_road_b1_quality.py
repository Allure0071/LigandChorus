"""Audit anonymized P0 and preference exports. Prints a JSON report to stdout."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

if __package__:
    from .road_b1_quality import quality_report
else:
    from road_b1_quality import quality_report


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def validate_source_links(path):
    """Require a bijection between joint source rows and observed pool entries."""
    links = {}
    for r in read_csv(path.with_name("source_links.csv")):
        if not r["source"] or r["source"] in links or not (r["M5"] or r["31M5"]):
            raise ValueError("Invalid source link")
        links[r["source"]] = r
    remaining = {}
    for r in read_csv(path.with_name("Preference_pool.csv")):
        key = r["pool"], r["id"]
        if not key[1] or key in remaining:
            raise ValueError("Invalid pool ID")
        remaining[key] = r["mod"], r["kept"]
    for row in read_csv(path):
        link = links.pop(row["source"], None)
        if link is None:
            raise ValueError("Missing source link")
        for pool, column in (("M5", "V3"), ("31M5", "V31")):
            local = link[pool]
            if local == "" and row[column] == "":
                continue
            expected = remaining.pop((pool, local), None)
            if expected != (row["category"], row[column]):
                raise ValueError(f"Source link mismatch: {pool}, {row['source']}")
    if links or remaining:
        raise ValueError("Incomplete source link coverage")


def source_overlap(path, totals):
    """Only the jointly anonymized export has stable IDs across both pools."""
    seen = set()
    counts = defaultdict(Counter)
    check = defaultdict(Counter)
    for row in read_csv(path):
        key = row["source"]
        if not key or key in seen:
            raise ValueError(f"Invalid shared source ID: {key}")
        seen.add(key)
        category = row["category"]
        both = bool(row["V3"] and row["V31"])
        retained = both and int(row["V3"]) > 0 and int(row["V31"]) > 0
        counts[category].update(common_scored=int(both), common_retained=int(retained))
        for name, pool in (("V3", "M5"), ("V31", "31M5")):
            if row[name] == "":
                continue
            n = int(row[name])
            check[pool, category].update(sources=1, retained=int(n > 0), pairs=n)
            if retained:
                counts[category][pool + "_shared_pairs"] += n
    expected = {(pool, category): values for pool, categories in totals.items()
                for category, values in categories.items()}
    if check != expected:
        raise ValueError("Joint source table disagrees with pool totals")
    validate_source_links(path)
    return counts


def inventory_review(path, references, mismatches):
    reasons = defaultdict(list)
    seen = set()
    for row in read_csv(path):
        key = row["id"]
        if key in seen or key not in references:
            raise ValueError(f"Invalid inventory ID: {key}")
        seen.add(key)
        ref = references[key]
        if (int(row["archive_count"]) != int(ref["wanted"]) or
                int(row["atoms"]) != int(ref["aref"]) or row["meta_match"].lower() != "true"):
            raise ValueError(f"Inventory and reference disagree: {key}")
        if key not in mismatches:
            continue
        reason = "unclassified"
        for flag in ("label_diff", "peptide", "multiplicity_changed", "repeated_block"):
            if row[flag].lower() == "true":
                reason = flag
                break
        if reason == "multiplicity_changed" and int(row["source_count"]) != int(ref["nref"]):
            reason = "unclassified"
        reasons[reason].append(key)
    if seen != set(references):
        raise ValueError("Missing inventory records")
    return reasons


def crystal_review(folder, references, flagged, top_indices):
    """Cross-check sidecars against the exact archived Top-1 selection."""
    expected = {(r["id"], r["model"], int(r["sample"])) for r in flagged}
    evidence = defaultdict(Counter)
    pending = {}
    for row in read_csv(folder / "crystal_contacts.csv"):
        key = row["id"], row["model"], int(row["sample"])
        if key not in expected or int(row["j"]) != top_indices[key]:
            raise ValueError(f"Unexpected or stale contact evidence: {key}")
        expected.remove(key)
        pairs, supported = int(row["pair_count"]), int(row["supported_pairs"])
        status = row["evidence"]
        if not 0 <= supported <= pairs or pairs == 0:
            raise ValueError(f"Invalid contact counts: {key}")
        if supported == pairs:
            allowed = {"fully_supported"}
        elif supported:
            allowed = {"mixed"}
        else:
            allowed = {"link_only", "no_matching_link", "uncertain"}
        if status not in allowed:
            raise ValueError(f"Inconsistent contact evidence: {key}")
        evidence[row["model"]][status] += 1
        if status == "uncertain":
            pending[key] = pairs
    if expected:
        raise ValueError("Missing crystal contact evidence")

    findings = {}
    for row in read_csv(folder / "reference_review.csv"):
        key = row["id"]
        if key in findings or key not in references:
            raise ValueError(f"Invalid crystal review ID: {key}")
        if not (int(row["matched_atoms"]) == int(row["reference_atoms"]) == int(references[key]["aref"])):
            raise ValueError(f"Reference coverage changed: {key}")
        findings[key] = row["finding"]
    result = {"inventory_findings": findings, "contact_evidence": evidence}
    if (folder / "contact_audit.csv").is_file():
        reasons = defaultdict(Counter)
        fields = ("different_residue", "copies_disagree", "partial_short",
                  "partial_not_short", "copies_none_short", "not_short_link", "not_short_no_link")
        for row in read_csv(folder / "contact_audit.csv"):
            key = row["id"], row["model"], int(row["sample"])
            counts = {field: int(row[field]) for field in fields}
            if (min(counts.values()) < 0 or pending.pop(key, None) != sum(counts.values())
                    or int(row["j"]) != top_indices[key]):
                raise ValueError(f"Inconsistent contact audit: {key}")
            reason = next((f for f in fields[:5] if counts[f]), "mixed_annotations")
            reasons[row["model"]][reason] += 1
        if pending:
            raise ValueError("Incomplete contact audit")
        result["uncertain_reasons"] = reasons
    return result


def preference_counts(folder):
    # Anonymous source numbers are local to each pool.
    pair_counts = Counter((r["pool"], r["id"]) for r in read_csv(folder / "Preference_pairs.csv"))
    totals = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for row in read_csv(folder / "Preference_pool.csv"):
        key = row["pool"], row["id"]
        if key in seen:
            raise ValueError(f"Duplicate source: {key}")
        seen.add(key)
        kept = int(row["kept"])
        if pair_counts.pop(key, 0) != kept:
            raise ValueError(f"Preference count mismatch: {key}")
        counts = totals[row["pool"]][row["mod"]]
        counts.update(sources=1, retained=int(kept > 0), pairs=kept)
    if pair_counts:
        raise ValueError("Pairs reference missing sources")
    return totals


def wt_review(folder, primary, report):
    """Keep the supplemental replay separate from the primary denominator."""
    extra = {}
    path = folder / "wt_supplement.csv"
    if path.exists():
        for row in read_csv(path):
            key = row["id"]
            failures = [row[f"fail_{i}"] for i in range(5)]
            if None in row or key in extra or len(primary.get(key, {})) != 1:
                raise ValueError(f"Unknown, duplicate or non-singleton WT family: {key}")
            if any(f is None or f != "".join(c for c in "TMLC" if c in f) for f in failures):
                raise ValueError(f"Invalid supplemental WT flags: {key}")
            extra[key] = failures
    zero = set(report["zero_design_and_wt_passes"])
    result = {}
    for key, records in sorted(primary.items()):
        rows = [records[i] for i in range(len(records))]
        result[key] = {
            "primary_failures": rows,
            "primary_passes": rows.count(""),
            "supplement_failures": extra.get(key),
            "supplement_passes": extra[key].count("") if key in extra else None,
            "design_coverage": next(g for g, ids in report["family_keys"].items() if key in ids),
            "zero_design_and_wt": key in zero,
        }
    return result


def replay(folder, k, trajectories):
    references = {}
    for row in read_csv(folder / "reference.csv"):
        key = row["id"]
        if key in references:
            raise ValueError(f"Duplicate reference: {key}")
        references[key] = row

    designs = defaultdict(list)
    wild_type = defaultdict(Counter)
    primary = defaultdict(dict)
    seen = set()
    for row in read_csv(folder / "trajectory.csv"):
        key = row["id"]
        identity = (key, row["model"], int(row["sample"]), int(row["j"]))
        if identity in seen or key not in references:
            raise ValueError(f"Duplicate or unknown trajectory: {identity}")
        seen.add(identity)
        if row["model"] == "WT":
            if identity[2] != 0 or identity[3] < 0:
                raise ValueError(f"Invalid WT index: {identity}")
            primary[key][identity[3]] = row["fail"]
            wild_type[key].update(observed=1, passed=int(not row["fail"]))
        else:
            designs[identity[:3]].append(row)

    conditions = defaultdict(dict)
    pending = Counter()
    flagged = []
    selected_failures = {}
    top_indices = {}
    for (key, model, sample), rows in designs.items():
        ref = references[key]
        selected = [r for r in rows if r["j"] == r["best"]]
        if len(selected) != 1 or len({r["best"] for r in rows}) != 1:
            raise ValueError(f"Invalid Top-1 index: {key}, {model}, {sample}")
        top = selected[0]
        scores = [float(r["score"]) for r in rows]
        if not all(map(math.isfinite, scores)) or float(top["score"]) != max(scores):
            raise ValueError(f"Top-1 rank mismatch: {key}, {model}, {sample}")
        selected_failures[key, model, sample] = top["fail"]
        top_indices[key, model, sample] = int(top["j"])
        audit = []
        for row in rows:
            aligned = (
                int(ref["nref"]) == int(ref["wanted"]) == int(row["npred"]) > 0
                and int(ref["aref"]) == int(row["apred"]) == int(row["paired"]) == int(row["same"]) > 0
                and int(row["allpairs"]) == 1
            )
            audit.append({
                "index": int(row["j"]), "coverage": "aligned" if aligned else "mismatch",
                "rank_available": True, "passed": not row["fail"],
            })
        family = conditions[model].setdefault(key, {"samples": []})
        family["samples"].append({
            "sample_idx": sample, "pass_catalytic_strict": not top["fail"], "trajectory_audit": audit,
        })

    for row in read_csv(folder / "flags.csv"):
        identity = row["id"], row["model"], int(row["sample"])
        if selected_failures.pop(identity, None) != row["fail"]:
            raise ValueError(f"Unknown, duplicate or inconsistent flag: {identity}")
        if row["metal_c"] == "True":
            pending[row["model"]] += 1
            flagged.append(row)
    if selected_failures:
        raise ValueError("Missing flags for one or more designs")
    report = quality_report(conditions, k, trajectories, references)
    for key in references:
        expected = 5 if key.startswith("C") else 1
        if set(primary[key]) != set(range(expected)):
            raise ValueError(f"Incomplete WT archive: {key}")
    report["wt_observations_per_family"] = Counter(wild_type[key]["observed"] for key in references)
    report["wt_zero_observed_passes"] = sorted(
        key for key in references if wild_type[key]["observed"] and not wild_type[key]["passed"]
    )
    observed = report["family_keys"]["aligned"] + report["family_keys"]["mismatch"]
    report["zero_design_and_wt_passes"] = [
        key for key in report["wt_zero_observed_passes"]
        if key in observed and not any(
            row["passed"] for records in conditions.values()
            for sample in records[key]["samples"] for row in sample["trajectory_audit"]
        )
    ]
    report["wt_family_review"] = wt_review(folder, primary, report)
    report["metal_flags_before_review"] = pending
    mismatches = set(report["family_keys"]["mismatch"])
    evidence = defaultdict(Counter)
    for row in flagged:
        if row["id"] in mismatches:
            status = "inventory_mismatch"
        elif row["contact_identical"] == "True":
            status = "same_wt_set"
        elif row["contact_recurs"] == "True":
            status = "partial_wt_overlap"
        else:
            status = "no_wt_overlap"
        evidence[row["model"]][status] += 1
    report["metal_flags_evidence"] = evidence
    if (folder / "inventory.csv").is_file():
        report["inventory_review"] = inventory_review(folder / "inventory.csv", references, mismatches)
    if (folder / "crystal_contacts.csv").is_file() or (folder / "reference_review.csv").is_file():
        review = crystal_review(folder, references, flagged, top_indices)
        pending = mismatches.difference(report.get("inventory_review", {}).get("multiplicity_changed", []))
        if set(review["inventory_findings"]) != pending:
            raise ValueError("Crystal review does not cover the unresolved inventory set")
        report["crystal_review"] = review
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Directory with p0table and stat_tables exports")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--trajectories", type=int, default=5)
    args = parser.parse_args()
    result = replay(args.work / "p0table", args.k, args.trajectories)
    result["preference_sources"] = preference_counts(args.work / "stat_tables")
    joint = args.work / "stat_tables" / "paired_sources.csv"
    if joint.is_file():
        result["source_overlap"] = source_overlap(joint, result["preference_sources"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
