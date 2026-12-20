"""Check the published split without accessing any sealed records."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .audit_road_reports import read_panel
else:
    from audit_road_reports import read_panel

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name


def table(name):
    with (root / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


general = table("general/selection.tsv")
assert len(general) == len({r["key"] for r in general}) == 62166
pdb = {r["pdb_id"] for r in general}
assert len(pdb) == 46865
with (root / "general/manifest.jsonl").open(encoding="utf-8") as f:
    for i, (row, line) in enumerate(zip(general, f, strict=True)):
        assert int(row["index"]) == i and row["key"] == json.loads(line)["key"]

train = table("enzyme/train.tsv")
val = [json.loads(line) for line in (root / "enzyme/val.jsonl").read_bytes().splitlines()]
assert len(train) == 37956 and len(val) == 343
for split, rows in (("train", train), ("val", val)):
    indices = np.load(root / f"enzyme/{split}_indices.npy", allow_pickle=False)
    assert np.array_equal(indices, [int(r["source_index"]) for r in rows])
assert sorted(int(r["source_index"]) for r in train + val) == list(range(38299))
assert not {r["c95_id"] for r in train}.intersection(r["c95_id"] for r in val)
families = {r["c30_id"] for r in train}
assert Counter(r["val_subset"] for r in val) == {"in_family": 186, "novel_family": 157}
assert all((r["c30_id"] in families) == (r["val_subset"] == "in_family") for r in val)

road_a = read_panel("A")
road_b1 = read_panel("B-1")
main = set(road_a)
clean = set(road_b1)
c = table("test/nonenzyme60.tsv")
non = {r["pdb"] for r in c}
assert len(main) == 93 and len(clean) == 64 and len(non) == 60
assert len(main & clean) == 24 and not non & (main | clean)
assert main & clean == {p for p, source in road_b1.items() if source == "dev"}
assert not (main | clean | non) & (pdb | {r["pdb_id"] for r in val})
assert Counter(Counter(r["family"] for r in c).values()) == {2: 12, 3: 12}
print("OK: 62166 + 37956 train, 343 val, Road A General-93, Road B-1 Clean-64, Non-enzyme-60, 24 shared PDBs")
