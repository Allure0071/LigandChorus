"""Create comparable, anonymized analysis tables without rewriting historical observations."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .replay_road_b1_quality import preference_counts, read_csv, replay, source_overlap
else:
    from replay_road_b1_quality import preference_counts, read_csv, replay, source_overlap


def reconcile(folder, report):
    refs = {r["id"]: r for r in read_csv(folder / "reference.csv")}
    matched = set(report["family_keys"]["aligned"])
    failed = set(report["family_keys"]["mismatch"])
    if matched | failed != set(refs):
        raise ValueError("Incomplete comparison panel")
    wt = defaultdict(list)
    for r in read_csv(folder / "trajectory.csv"):
        if r["model"] == "WT":
            ref = refs[r["id"]]
            wt[r["id"]].append(
                int(r["npred"]) == int(ref["wanted"]) == int(ref["nref"]) > 0
                and int(r["apred"]) == int(r["paired"]) == int(r["same"]) == int(ref["aref"]) > 0
                and int(r["allpairs"]) == 1
            )
    reasons = report["crystal_review"]["inventory_findings"]
    copies = set(report["inventory_review"]["multiplicity_changed"])
    rows = []
    for r in read_csv(folder / "inventory.csv"):
        key = r["id"]
        old, source = int(r["archive_count"]), int(r["source_count"])
        ref = int(refs[key]["nref"])
        if not wt[key] or all(wt[key]) != (key in matched):
            raise ValueError(f"WT/design coverage conflict: {key}")
        if key in copies:
            if source != ref or source == old or r["label_diff"] != "false":
                raise ValueError(f"Unsupported count change: {key}")
            status, count = "count_changed_requires_new_predictions", source
        elif key in reasons:
            status, count = "unresolved", None
        else:
            if key not in matched or source != old or old != ref or r["label_diff"] != "false":
                raise ValueError(f"Conflicting source inventory: {key}")
            status, count = "aligned", old
        rows.append(dict(id=key, archive_count=old, source_count=source, reference_count=ref,
                         reconciled_count=count, status=status, finding=reasons.get(key, "")))
    return rows


def paired_tables(folder):
    path = folder / "paired_sources.csv"
    expected = Counter((r["pool"], r["mod"], int(r["kept"]))
                       for r in read_csv(folder / "Preference_pool.csv"))
    actual = Counter((pool, r["category"], int(r[col])) for r in read_csv(path)
                     for pool, col in (("M5", "V3"), ("31M5", "V31")) if r[col])
    if actual != expected:
        raise ValueError("Joint table changed the per-source count distribution")
    source_overlap(path, preference_counts(folder))
    rows, groups = [], defaultdict(list)
    for row in read_csv(path):
        if not row["category"] or not (row["V3"] or row["V31"]):
            raise ValueError("Missing category or both source observations")
        if not row["V3"] or not row["V31"]:
            continue
        a, b = int(row["V3"]), int(row["V31"])
        if min(a, b) < 0:
            raise ValueError("Negative pair count")
        rows.append(dict(row, retained_v3=int(a > 0), retained_v31=int(b > 0)))
        groups[row["category"]].append((a > 0, b > 0))
    if not rows:
        raise ValueError("No jointly scored sources")
    summary = []
    for category, entries in sorted(groups.items()):
        n = len(entries)
        x, y = map(sum, zip(*entries))
        common = sum(a and b for a, b in entries)
        summary.append(dict(category=category, scored=n, both=common, only_v3=x-common,
                            only_v31=y-common, neither=n-x-y+common,
                            v3_pct=100*x/n, v31_pct=100*y/n, delta_pp=100*(y-x)/n))
    return rows, summary


def build(work):
    report = replay(work / "p0table", 4, 5)
    inventory = reconcile(work / "p0table", report)
    paired, summary = paired_tables(work / "stat_tables")
    return {"inventory": inventory, "aligned": [r for r in inventory if r["status"] == "aligned"],
            "paired_scored": paired, "retention": summary}


def export(tables, out):
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, help="New directory for the four derived CSV tables")
    args = parser.parse_args()
    tables = build(args.work)
    if args.out:
        export(tables, args.out)
    print(json.dumps({"inventory": Counter(r["status"] for r in tables["inventory"]),
                      "jointly_scored": len(tables["paired_scored"]),
                      "retention": tables["retention"]}, indent=2))
