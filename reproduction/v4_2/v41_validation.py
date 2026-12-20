"""Load the frozen V4.1-val.1 split for the V4.2 trainers.

The split manifest references original NPZ records and carries `source_index`.
Pocket positions and per-record chain labels live in the detailed V4 metadata.
The trainers retain their historical aggregation labels internally so their
evaluation functions stay unchanged; `VAL_VERSION` identifies the actual split.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

VAL_VERSION = "V4.1-val.1"
DEFAULT_VAL_MANIFEST = Path("/data_raid2/lyzhao/v41_val_20261218/val.jsonl")
DEFAULT_DETAIL_METADATA = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/train_enzyme_v4_metadata.jsonl")
DEFAULT_VAL_SOURCE_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")

# Internal aliases consumed by the unmodified evaluation aggregators.
_SUBSET_ALIASES = {
    "in_family": "val_v3_in_family",
    "novel_family": "val_v3_novel_fam",
}


def load_v41_rows(
    manifest_path: Path = DEFAULT_VAL_MANIFEST,
    detail_metadata: Path = DEFAULT_DETAIL_METADATA,
    *,
    smoke: bool = False,
) -> list[dict]:
    rows = [json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate keys in {manifest_path}")
    needed = set(keys)
    details = {}
    with Path(detail_metadata).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("key") in needed:
                details[row["key"]] = row
    missing = needed - set(details)
    if missing:
        raise ValueError(f"{len(missing)} validation keys missing from {detail_metadata}")

    out = []
    for manifest_row in rows:
        detail = details[manifest_row["key"]]
        row = dict(manifest_row)
        row["pocket_positions_global"] = detail.get("pocket_positions_global") or []
        row["target_chain_labels"] = detail.get("target_chain_labels", row.get("target_chain_labels"))
        source_subset = row.get("val_subset")
        if source_subset not in _SUBSET_ALIASES:
            raise ValueError(f"unexpected val_subset {source_subset!r} for {row['key']}")
        if not row["pocket_positions_global"]:
            raise ValueError(f"empty pocket_positions_global for {row['key']}")
        row["source_val_subset"] = source_subset
        row["val_subset"] = _SUBSET_ALIASES[source_subset]
        out.append(row)

    if smoke:
        picked = []
        for subset in ("in_family", "novel_family"):
            picked.extend([row for row in out if row["source_val_subset"] == subset][:3])
        out = picked
    return out


def load_v41_cases(
    manifest_path: Path = DEFAULT_VAL_MANIFEST,
    detail_metadata: Path = DEFAULT_DETAIL_METADATA,
    source_root: Path = DEFAULT_VAL_SOURCE_ROOT,
    *,
    smoke: bool = False,
) -> list[dict]:
    """CPU feature cases for Stage 1's `precompute_val_static`."""
    from ligandchorus.features import load_record, structure_to_feature_dict

    out = []
    for row in load_v41_rows(manifest_path, detail_metadata, smoke=smoke):
        record = load_record(Path(source_root) / row["npz_relpath"])
        feat = structure_to_feature_dict(record, "cpu", num_ligand_atoms=25)
        native = feat["S"]
        score_mask = feat["mask"].bool() & torch.isin(
            feat["chain_labels"], torch.tensor(row["target_chain_labels"], dtype=torch.long)
        ) & (native >= 0) & (native < 20)
        positions = [
            int(pos)
            for pos in row["pocket_positions_global"]
            if 0 <= int(pos) < native.shape[1] and bool(score_mask[0, int(pos)])
        ]
        if not positions:
            raise ValueError(f"{row['key']}: no scorable pocket positions")
        out.append({
            "key": row["key"],
            "subset": row["val_subset"],
            "feat": feat,
            "score_mask": score_mask[0],
            "pocket_p": torch.tensor(positions, dtype=torch.long),
        })
    return out


def load_v41_with_48(
    manifest_path: Path = DEFAULT_VAL_MANIFEST,
    detail_metadata: Path = DEFAULT_DETAIL_METADATA,
    source_root: Path = DEFAULT_VAL_SOURCE_ROOT,
    *,
    smoke: bool = False,
) -> list[dict]:
    """CPU feature cases plus 48-atom ligand context for Stage 2's evaluation."""
    from ligandchorus.features import load_record, structure_to_feature_dict
    from v3_stage2_model import extract_48_ligand_context

    out = []
    for row in load_v41_rows(manifest_path, detail_metadata, smoke=smoke):
        record = load_record(Path(source_root) / row["npz_relpath"])
        feat = structure_to_feature_dict(record, "cpu", num_ligand_atoms=25)
        y_all = torch.as_tensor(record["Y"], dtype=torch.float32)
        yt_all = torch.as_tensor(record["Y_t"], dtype=torch.long)
        if "Y_m" in record:
            keep = torch.as_tensor(record["Y_m"], dtype=torch.float32) > 0.5
            y_all, yt_all = y_all[keep], yt_all[keep]
        ctx48 = extract_48_ligand_context(feat["X"], y_all, yt_all)

        native = feat["S"]
        score_mask = feat["mask"].bool() & torch.isin(
            feat["chain_labels"], torch.tensor(row["target_chain_labels"], dtype=torch.long)
        ) & (native >= 0) & (native < 20)
        positions = [
            int(pos)
            for pos in row["pocket_positions_global"]
            if 0 <= int(pos) < native.shape[1] and bool(score_mask[0, int(pos)])
        ]
        if not positions:
            raise ValueError(f"{row['key']}: no scorable pocket positions")
        out.append({
            "key": row["key"],
            "subset": row["val_subset"],
            "modality": row.get("modality", "unknown"),
            "feat": feat,
            "ctx48": ctx48,
            "score_mask": score_mask[0],
            "pocket_p": torch.tensor(positions, dtype=torch.long),
        })
    return out
