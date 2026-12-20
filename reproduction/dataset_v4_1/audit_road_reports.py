"""Check archived per_enzyme report coverage against the frozen public panels."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PANELS = {
    "A": ("General-93", "test/general93.tsv", {"Dev-81": 81, "Rare-12": 12}),
    "B-1": ("Clean-64", "test/clean64.tsv", {"cat": 40, "dev": 24}),
}


def read_panel(road):
    name, filename, groups = PANELS[road]
    entries = (line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines())
    checksums = {path: digest for digest, path in entries}
    data = (ROOT / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != checksums[filename]:
        raise ValueError(f"{filename}: SHA-256 mismatch")
    rows = list(csv.DictReader(data.decode("utf-8").splitlines(), delimiter="\t"))
    panel = {r["pdb_id"].lower(): r["source"] for r in rows}
    if len(panel) != len(rows) or Counter(panel.values()) != groups:
        raise ValueError(f"{name}: duplicate IDs or unexpected composition")
    return panel


def audit_report(road, panel, report):
    seen = Counter()
    covered = set()
    wrong_source = 0
    for row in report["per_enzyme"]:
        pdb = (row.get("raw_key") or row["key"]).lower()
        seen[pdb] += 1
        if pdb in panel:
            if road == "B-1" and row.get("panel", panel[pdb]) != panel[pdb]:
                wrong_source += 1
            if isinstance(row.get("samples"), list) and row["samples"]:
                covered.add(pdb)
    total = sum(seen.values())
    return {
        "panel": PANELS[road][0],
        "expected": len(panel),
        "with_samples": len(covered),
        "by_source": dict(Counter(panel[p] for p in sorted(covered))),
        "missing": len(panel.keys() - seen.keys()),
        "empty": len((panel.keys() & seen.keys()) - covered),
        "unexpected": len(seen.keys() - panel.keys()),
        "duplicates": total - len(seen),
        "wrong_source": wrong_source,
        "coverage_ok": covered == panel.keys() and len(panel) == total and not wrong_source,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("road", choices=PANELS)
    parser.add_argument("reports", type=Path, nargs="+", help="One condition per JSON file")
    args = parser.parse_args()
    panel = read_panel(args.road)
    ok = True
    for path in args.reports:
        result = audit_report(args.road, panel, json.loads(path.read_bytes()))
        print(json.dumps({"file": path.name, **result}))
        ok &= result["coverage_ok"]
    raise SystemExit(0 if ok else 1)
