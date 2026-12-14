"""Coverage and sampling diagnostics for Road B-1. No dependency on model code."""

from collections import defaultdict
from statistics import mean


def entity_count(job):
    """The first entry is the receptor. Count copies in the remaining entries."""
    return sum(int(next(iter(entry.values())).get("count", 1)) for entry in job["sequences"][1:])


def inventory(entities):
    # Retain entity boundaries. Equal global atom counts can mask a split or merge.
    return sorted(tuple(sorted(entity["elems"])) for entity in entities)


def coverage(reference, prediction, expected):
    if expected is not None and len(prediction) != expected:
        return "output_count"
    if len(prediction) != len(reference):
        return "entity_count"
    if not reference or not all(reference) or prediction != reference:
        return "atom_inventory"
    return "aligned"


def family_status(samples, k, trajectories):
    if len(samples) != k or {s.get("sample_idx") for s in samples} != set(range(k)):
        return "incomplete"
    if any("trajectory_audit" not in s for s in samples):
        return "unknown"
    for sample in samples:
        rows = sample["trajectory_audit"]
        if len(rows) != trajectories or {row["index"] for row in rows} != set(range(trajectories)):
            return "incomplete"
        if any(not row["rank_available"] for row in rows):
            return "incomplete"
    if any(row["coverage"] != "aligned" for s in samples for row in s["trajectory_audit"]):
        return "mismatch"
    return "aligned"


def rates(families):
    """Equal family weights. Only called for families with complete trajectories."""
    top, equal, majority = [], [], []
    for family in families:
        samples = family["samples"]
        shares = [mean(row["passed"] for row in s["trajectory_audit"]) for s in samples]
        top.append(mean(s["pass_catalytic_strict"] for s in samples))
        equal.append(mean(shares))
        majority.append(mean(share > 0.5 for share in shares))
    return {
        "n_families": len(families),
        "top1_pct": round(100 * mean(top), 4),
        "equal_pct": round(100 * mean(equal), 4),
        "majority_pct": round(100 * mean(majority), 4),
    }


def quality_report(conditions, k, trajectories, expected_keys=()):
    """Use the same families across all conditions. Never infer coverage from Top-1 alone."""
    if not conditions or k < 1 or trajectories < 1:
        raise ValueError("Expected at least one condition, design and trajectory")
    keys = set(expected_keys)
    for records in conditions.values():
        keys.update(records)
    groups = defaultdict(list)
    for key in sorted(keys):
        statuses = {
            family_status(records[key]["samples"], k, trajectories) if key in records else "incomplete"
            for records in conditions.values()
        }
        for status in ("incomplete", "unknown", "mismatch", "aligned"):
            if status in statuses:
                groups[status].append(key)
                break

    strata = {}
    for status in ("incomplete", "unknown", "mismatch", "aligned"):
        groups.setdefault(status, [])
    for group in ("aligned", "mismatch", "all_observed"):
        ids = groups["aligned"] + groups["mismatch"] if group == "all_observed" else groups[group]
        if ids:
            strata[group] = {
                name: rates([records[key] for key in ids]) for name, records in conditions.items()
            }
    return {
        "n_families": len(keys),
        "family_keys": dict(groups),
        "strata": strata,
        "k": k,
        "trajectories": trajectories,
    }


def index_families(entries, prefix=""):
    records = {}
    for entry in entries:
        key = prefix + entry["key"]
        if key in records:
            raise ValueError(f"Duplicate family key: {key}")
        records[key] = entry
    return records


def summary_with_quality(result):
    summary = result["summary"].copy()
    if "quality" not in summary:
        records = index_families(result["per_enzyme"])
        summary["quality"] = quality_report(
            {summary["name"]: records}, summary["k_per_enzyme"], summary["ode_samples"]
        )
    return summary
