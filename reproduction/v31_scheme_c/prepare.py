"""Collect a deterministic V3 probe split from the original pool, outside Git."""
import argparse
import json
from pathlib import Path

import numpy as np


def prepare(root, target, count, seed):
    pool = root / "v23_mmap_datasets/train_enzyme_v3_31634"
    validation = pool.parent / "val_v3_resolved.jsonl"
    val = [json.loads(line) for line in validation.read_text().splitlines()]
    train = [json.loads(line) for line in (pool / "meta.jsonl").read_text().splitlines()]
    excluded = {k: {row[k] for row in val} for k in ("key", "c30_id", "c95_id")}
    candidates = [i for i, row in enumerate(train) if all(row[k] not in vals for k, vals in excluded.items())]
    chosen = np.random.default_rng(seed).choice(candidates, count, replace=False)
    offsets = np.load(pool / "offsets.npy")
    arrays = {}
    for name, dtype, shape in [("loss_mask", "u1", ()), ("X", "f4", (4, 3)), ("S", "i1", ()), ("Y", "f4", (3,)),
                               ("Y_t", "u1", ()), ("residue_mask", "u1", ()), ("chain_labels", "i2", ())]:
        arrays[name] = np.memmap(pool / (name + ".bin"), dtype=dtype, mode="r").reshape(-1, *shape)
    target.mkdir(exist_ok=False)
    manifest = []
    for j, i in enumerate(chosen):
        r, a = offsets[i]
        s, b = offsets[i+1]
        row = train[i]
        rec = {k: x[a:b] if k in ("Y", "Y_t") else x[r:s] for k, x in arrays.items()}
        np.savez(target / f"train_{j}.npz", **rec)
        manifest.append(dict(split="train", file=f"train_{j}.npz", **{k: row[k] for k in
                             ("key", "c30_id", "c95_id")}))
    for j, row in enumerate(val):
        relative = Path(row["npz_relpath"])
        if relative.parent != Path("npz_val"):
            raise ValueError(relative)
        source = root / "enzyme_dataset_v3_20261203" / relative
        (target / f"val_{j}.npz").write_bytes(source.read_bytes())
        manifest.append(dict(split=row["val_subset"], file=f"val_{j}.npz", **{k: row[k] for k in
                             ("key", "target_chain_labels", "pocket_positions_global", "c30_id", "c95_id")}))
    (target / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    print(len(chosen), len(val), len(candidates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    prepare(args.root, args.target, args.count, args.seed)
