"""Reusable loaders for LigandChorus Enzyme Dataset V2 (8,487 train + 59 temporal test)."""

import hashlib
import json
from pathlib import Path

from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_v2_enzyme_pool(
    dataset_json: Path,
    *,
    strata=None,
    max_release_date: str | None = None,
    verify_sha256: bool = True,
):
    """Load the verified v2 enzyme training pool (8,487 PDBs) with optional subset filters.

    Args:
        dataset_json: Path to ``dataset_v2.json`` (e.g.
            ``/data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json``).
        strata: Optional collection of allowed chemical strata from
            ``{"organic_ligand", "functional_inorganic", "catalytic_metal_only"}``.
            Pass ``("organic_ligand",)`` for the 7,083 organic-ligand subset.
        max_release_date: Optional inclusive ISO date upper bound (e.g. ``"2025-07-31"``
            for the 7,742 strict pre-2025-08 temporal subset).
        verify_sha256: Verify manifest SHA-256 digests against ``dataset_v2.json``.

    Returns:
        Tuple ``(store, entries, labels_by_key, meta_by_key)`` compatible with
        ``ligandchorus.train.training_features(store, entry, labels_by_key[entry["key"]])``.
    """
    ds_meta = json.loads(Path(dataset_json).read_text(encoding="utf-8"))
    enz_part = ds_meta["partitions"]["enzyme_v2"]
    manifest_path = Path(enz_part["manifest"])
    targets_path = Path(enz_part["targets"])
    metadata_path = Path(enz_part["metadata"])

    if verify_sha256:
        expected = ds_meta["manifest_sha256"]
        for name, path in (
            ("train_enzyme_v2.jsonl", manifest_path),
            ("train_enzyme_v2_targets.jsonl", targets_path),
            ("train_enzyme_v2_metadata.jsonl", metadata_path),
        ):
            actual = sha256_file(path)
            if actual != expected[name]:
                raise ValueError(f"SHA-256 mismatch for {name}: {actual} != {expected[name]}")

    # Pass limit=None to load all 8,487 entries without the legacy 5,044 truncation.
    entries, labels_by_key = targeted_training_entries(manifest_path, targets_path, limit=None)
    expected_total = ds_meta["counts"]["train_enzyme_v2"]
    if len(entries) != expected_total:
        raise ValueError(f"Expected {expected_total} v2 enzyme entries, loaded {len(entries)}")

    meta_by_key = {row["key"]: row for row in manifest_entries(metadata_path)}
    if set(meta_by_key) != set(labels_by_key):
        raise ValueError("Metadata keys do not match training target keys")

    if strata is not None or max_release_date is not None:
        allowed_strata = set(strata) if strata is not None else None
        filtered_entries = []
        for entry in entries:
            meta = meta_by_key[entry["key"]]
            if allowed_strata is not None and meta["stratum"] not in allowed_strata:
                continue
            if max_release_date is not None and (meta.get("release_date") or "") > max_release_date:
                continue
            filtered_entries.append(entry)
        entries = filtered_entries
        keep_keys = {e["key"] for e in entries}
        labels_by_key = {k: v for k, v in labels_by_key.items() if k in keep_keys}
        meta_by_key = {k: v for k, v in meta_by_key.items() if k in keep_keys}

    store = RecordStore(manifest_path)
    return store, entries, labels_by_key, meta_by_key


def load_v2_temporal_test(
    dataset_json: Path,
    *,
    strata=None,
    verify_sha256: bool = True,
):
    """Load the 59-family leak-free post-2025-08 temporal enzyme test panel and scoring references."""
    ds_meta = json.loads(Path(dataset_json).read_text(encoding="utf-8"))
    test_part = ds_meta["partitions"]["test_new_temporal_enzyme"]
    panel_path = Path(test_part["panel"])
    ref_path = Path(test_part["references"])

    if verify_sha256:
        expected = ds_meta["manifest_sha256"]
        for name, path in (
            ("new_temporal_enzyme_test_panel.jsonl", panel_path),
            ("new_temporal_enzyme_test_references.jsonl", ref_path),
        ):
            actual = sha256_file(path)
            if actual != expected[name]:
                raise ValueError(f"SHA-256 mismatch for {name}: {actual} != {expected[name]}")

    panel = list(manifest_entries(panel_path))
    refs = {row["key"]: row for row in manifest_entries(ref_path)}
    if strata is not None:
        allowed = set(strata)
        panel = [row for row in panel if row["stratum"] in allowed]
        refs = {row["key"]: refs[row["key"]] for row in panel}
    return panel, refs
