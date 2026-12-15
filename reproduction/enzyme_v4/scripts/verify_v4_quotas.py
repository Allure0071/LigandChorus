"""Read back a quota pool, compare all slices and donor dates against the source."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ligandchorus.data.mmap_dataset import MmapPool


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def verify(base, pool):
    source = base / "v23_mmap_datasets/train_enzyme_v4_pre202508"
    data = base / "enzyme_dataset_v3plus_20261213"
    name = "train_enzyme_v4_metadata.jsonl"
    old, new = MmapPool(source), MmapPool(pool)
    raw = {r["key"]: i for i, r in enumerate(old.meta)}
    origin = [raw[m["key"]] for m in new.meta]
    assert origin == sorted(set(origin)) and len(origin) == new.header["count"]
    with (pool / "audit/index.tsv").open(encoding="utf-8") as f:
        mapping = list(csv.DictReader(f, delimiter="\t"))
    assert [r["key"] for r in mapping] == [r["key"] for r in old.meta]
    assert [(int(r["old_idx"]), int(r["new_idx"])) for r in mapping if r["new_idx"]] == list(zip(origin, range(len(origin))))
    for level, limit in ((30, 10), (95, 2)):
        assignments = {}
        for line in (data / f"tmp/u_c{level}_cluster.tsv").read_text().splitlines():
            cid, member = line.split()
            assignments[member] = cid
        field = f"c{level}_id"
        cluster = {r["key"]: assignments[("OLD_" if i < old.header["v3_kept"] else "") + r["key"]]
                   for i, r in enumerate(old.meta)}
        assert all(m[field] == m["unified_" + field] == cluster[m["key"]] for m in new.meta)
        counts = Counter(r[field] for r in new.meta)
        assert max(counts.values()) <= limit
        if level == 30:
            assert set(counts) == set(cluster.values())
    for j, i in enumerate(origin):
        a, b = old.meta[i], new.meta[j]
        assert all(b[k] == v for k, v in a.items() if k not in ("c30_id", "c95_id"))
        assert all(b["source_" + k] == a[k] for k in ("c30_id", "c95_id"))
    for obj in (old, new):
        obj.cores = np.memmap(obj.pool_dir / "catalytic_cores/catalytic_mask.bin", mode="r", dtype="u1")
        assert len(obj.cores) == len(obj.S)
    assert np.array_equal(np.diff(old.offsets, axis=0)[origin], np.diff(new.offsets, axis=0))
    for col, attrs in enumerate((("X", "S", "rm", "lm", "cl", "cores"), ("Y", "Yt"))):
        for attr in attrs:
            original, current = getattr(old, attr), getattr(new, attr)
            for j, i in enumerate(origin):
                left, right = old.offsets[i:i+2, col]
                begin, end = new.offsets[j:j+2, col]
                assert original[left:right].tobytes() == current[begin:end].tobytes(), (attr, j)
    rich = {r["key"]: r for r in read_rows(data / "manifests" / name)}
    dates = json.loads((data / "stage5/rcsb_release_dates.json").read_text())
    protected = json.loads((base / "enzyme_dataset_v3_20261203/manifests_stage1/protected_eval_ONLY_pdbs_v3.json").read_text())
    groups = [protected] if isinstance(protected, list) else protected.values()
    excluded = {str(v)[:4].lower() for group in groups if isinstance(group, list) for v in group}
    excluded.update(r["pdb_id"][:4].lower() for r in read_rows(data / "manifests/test_v4_rare12_panel.jsonl"))
    excluded.update(r["key"][:4].lower() for r in json.loads((data / "meta/catinpaint_48.json").read_text())["per_enzyme"] if r.get("key"))
    donor_count = 0
    for m, r in zip(new.meta, read_rows(pool / name), strict=True):
        assert m["key"] == r["key"] and r["role"] == "train"
        assert all(m[k] == r[k] for k in ("sample_weight", "c30_id", "c95_id", "unified_c30_id", "unified_c95_id"))
        assert all(r[k] == v for k, v in rich[m["key"]].items() if k not in ("c30_id", "c95_id"))
        if m["tier"] == 1:
            assert m["release_date"] == dates[m["pdb_id"][:4].lower()]["release_date"] <= "2025-07-31"
            assert m["release_date"]
        else:
            assert r["donor_pdbs"]
            for pdb in r["donor_pdbs"]:
                key = pdb[:4].lower()
                assert key not in excluded and "0000" < dates[key]["release_date"] <= "2025-07-31"
                donor_count += 1
    core_file = "catalytic_cores/train_v4_catalytic_cores.jsonl"
    original_cores = {r["key"]: r for r in read_rows(source / core_file)}
    seen = set()
    for rec in read_rows(pool / core_file):
        key = rec["key"]
        assert key not in seen and new.meta[rec["idx"]]["key"] == key
        assert rec == dict(original_cores[key], idx=rec["idx"])
        seen.add(key)
    assert seen == (set(original_cores) & {m["key"] for m in new.meta})
    return dict(rows=len(origin), matched_binary_slices=len(origin)*8, core_rows=len(seen),
                checked_donor_references=donor_count, family_coverage_unchanged=True,
                original_order=True, all_weights_unchanged=True, mmap_readback=True,
                removed_by_binding_quota=dict(Counter(r["binding_quota_if_removed"] for r in mapping if not r["new_idx"])),
                verification_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
