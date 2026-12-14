"""Coverage and sampling diagnostics for Road B-1. No dependency on model code."""

from collections import defaultdict
from statistics import mean

METAL_ELEMENTS = frozenset({
    "MG", "CA", "MN", "ZN", "NA", "K", "NI", "CU", "CO",
    "CD", "HG", "SR", "BA", "LI", "RB", "CS",
    "FE", "MO", "W", "V", "CR",
})
METAL_DONOR_ELEMENTS = frozenset({"N", "O", "S"})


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


def protein_elements_from_res_heavy(res_heavy) -> list:
    """Infer heavy-atom element symbols matching `prot_heavy` iteration order."""
    elems = []
    for rmap in res_heavy:
        for atom_name in rmap:
            name = atom_name.strip().upper()
            if name.startswith("SE"):
                elems.append("SE")
            else:
                el = next((ch for ch in name if ch.isalpha()), "C")
                elems.append(el)
    return elems


def compute_clashes_detailed(
    prot_heavy,
    lig_entities,
    modality: str,
    *,
    prot_elems=None,
    cutoff: float = 2.0,
    metal_coord_min: float = 1.75,
) -> dict:
    """Primary steric clash count (unchanged <2.0A rule) plus metal-coordination sensitivity.

    Primary `raw_clashes` and `noncov_clashes` match `eval_road_a_v31_audit.compute_clashes`.
    Secondary `metal_aware_clashes` separates plausible inner-sphere metal-donor (N/O/S)
    contacts in `[metal_coord_min, cutoff)` from non-metal clashes, metal-carbon clashes
    (`< cutoff`), and severe metal overlaps (`< metal_coord_min`).
    """
    import numpy as np

    zero = {
        "raw_clashes": 0,
        "noncov_clashes": 0,
        "non_metal_clashes": 0,
        "metal_severe_clashes": 0,
        "metal_coord_near": 0,
        "metal_aware_clashes": 0,
    }
    if len(prot_heavy) == 0 or not lig_entities:
        return zero

    prot_arr = np.asarray(prot_heavy, dtype=np.float64)
    lig_coords = []
    lig_elems = []
    for ent in lig_entities:
        coords = np.asarray(ent["coords"], dtype=np.float64)
        if len(coords) == 0:
            continue
        lig_coords.append(coords)
        elems = ent.get("elems")
        if elems is not None and len(elems) == len(coords):
            lig_elems.extend(str(e).strip().upper() for e in elems)
        else:
            lig_elems.extend(["C"] * len(coords))
    if not lig_coords:
        return zero

    lig_all = np.concatenate(lig_coords, axis=0)
    d2 = np.sum((prot_arr[:, None, :] - lig_all[None, :, :]) ** 2, axis=-1)
    lt = d2 < (cutoff * cutoff)
    raw_c = int(lt.sum())
    if modality == "covalent" and raw_c > 0:
        flat = np.sort(np.sqrt(d2[lt]))
        noncov_c = max(0, raw_c - 2) if flat[0] >= 1.15 else raw_c
    else:
        noncov_c = raw_c

    if raw_c == 0:
        return zero

    lig_is_metal = np.array([e in METAL_ELEMENTS for e in lig_elems], dtype=bool)
    if prot_elems is not None and len(prot_elems) == len(prot_arr):
        prot_is_donor = np.array([str(e).strip().upper() in METAL_DONOR_ELEMENTS for e in prot_elems], dtype=bool)
    else:
        prot_is_donor = np.zeros(len(prot_arr), dtype=bool)

    pi, li = np.where(lt)
    dists = np.sqrt(d2[pi, li])
    is_metal_pair = lig_is_metal[li]
    is_coord_near = is_metal_pair & prot_is_donor[pi] & (dists >= metal_coord_min)

    non_metal_c = int((~is_metal_pair).sum())
    metal_coord_near = int(is_coord_near.sum())
    metal_severe_c = int((is_metal_pair & (~is_coord_near)).sum())

    if modality == "covalent" and non_metal_c > 0:
        nm_dists = np.sort(dists[~is_metal_pair])
        non_metal_adj = max(0, non_metal_c - 2) if nm_dists[0] >= 1.15 else non_metal_c
        metal_aware_c = non_metal_adj + metal_severe_c
    else:
        metal_aware_c = non_metal_c + metal_severe_c

    return {
        "raw_clashes": raw_c,
        "noncov_clashes": noncov_c,
        "non_metal_clashes": non_metal_c,
        "metal_severe_clashes": metal_severe_c,
        "metal_coord_near": metal_coord_near,
        "metal_aware_clashes": metal_aware_c,
    }
