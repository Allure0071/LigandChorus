#!/usr/bin/env python3
"""Build clean, non-destructive EnzBench-Dev Protenix v2 inputs from a read-only legacy snapshot.

Applies:
  1. Verified Dev copy-count fixes (`D20 / 4zvf`: CA 1->2; `D21 / 5cxl`: CA 1->2).
  2. Explicit per-family adjudication decisions from `dev_10_adjudication_v2.json`.

Safety invariants:
  - Never modifies or writes into the source input directory.
  - Requires a brand-new output directory (`exist_ok=False`).
  - Fail-closed when any disputed family remains `pending_signoff`, unless `--use-recommended`
    is explicitly passed for staging/dry-run builds.
  - Never reads or touches sealed `EnzBench-Blind`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

DEFAULT_ADJUDICATION = (
    Path(__file__).resolve().parents[1]
    / "reproduction"
    / "enzbench_catinpaint"
    / "dev_10_adjudication_v2.json"
)
DEFAULT_LEGACY_DEV_INPUTS = Path(
    "/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_inputs.json"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _entity_code_and_kind(entry: dict) -> tuple[str, str]:
    if "ion" in entry:
        return str(entry["ion"]["ion"]).strip().upper(), "ion"
    if "ligand" in entry:
        raw = str(entry["ligand"]["ligand"]).strip().upper()
        code = raw[4:] if raw.startswith("CCD_") else raw
        return code, "ligand"
    if "proteinChain" in entry:
        return "PROTEIN_CHAIN", "proteinChain"
    raise ValueError(f"Unsupported Protenix sequence entry: {entry}")


def _apply_copy_count_fix(entry: dict, target_counts: dict[str, int]) -> list[dict]:
    """Update entity counts on non-receptor entries without altering receptor sequence."""
    receptor = copy.deepcopy(entry["sequences"][0])
    non_rec = copy.deepcopy(entry["sequences"][1:])
    seen = set()
    updated = []
    for item in non_rec:
        code, kind = _entity_code_and_kind(item)
        if code in target_counts:
            item[kind]["count"] = int(target_counts[code])
            seen.add(code)
        updated.append(item)
    missing = set(target_counts) - seen
    if missing:
        raise ValueError(f"Copy-count fix for {entry['name']} missing entities in legacy input: {sorted(missing)}")
    return [receptor] + updated


def build_clean_dev_inputs(
    legacy_entries: list[dict],
    adjudication: dict,
    *,
    use_recommended: bool = False,
) -> tuple[list[dict], dict]:
    """Return `(v2_entries, manifest)` without mutating `legacy_entries`."""
    names = [e["name"] for e in legacy_entries]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate job names in legacy Dev protenix_inputs.json")

    copy_fixes = {row["key"]: row for row in adjudication.get("copy_count_fixes", [])}
    disputed = {row["key"]: row for row in adjudication.get("disputed_10", [])}

    pending_keys = []
    for key, row in sorted(disputed.items()):
        status = row.get("status", "pending_signoff")
        if status == "pending_signoff" and not use_recommended:
            pending_keys.append(f"{row.get('family_id', '?')}:{key}")
    if pending_keys:
        raise ValueError(
            "Refusing to build finalized v2 inputs while disputed families are still pending_signoff: "
            + ", ".join(pending_keys)
            + ". Update statuses to 'approved' in the adjudication JSON or pass --use-recommended."
        )

    v2_entries = []
    changed = []
    excluded = []
    unchanged = []

    for orig in legacy_entries:
        key = orig["name"]
        if key in copy_fixes and key in disputed:
            raise ValueError(f"Key appears in both copy_count_fixes and disputed_10: {key}")

        if key in copy_fixes:
            spec = copy_fixes[key]
            if spec.get("status") != "approved":
                raise ValueError(f"Copy-count fix not approved for {key}")
            new_entry = copy.deepcopy(orig)
            new_entry["sequences"] = _apply_copy_count_fix(orig, spec["ion_or_ligand_counts"])
            v2_entries.append(new_entry)
            changed.append({
                "family_id": spec["family_id"],
                "key": key,
                "action": "copy_count_fix",
                "before_entities": orig["sequences"][1:],
                "after_entities": new_entry["sequences"][1:],
                "rationale": spec["rationale"],
            })
            continue

        if key in disputed:
            spec = disputed[key]
            status = spec.get("status", "pending_signoff")
            action = spec.get("approved_action") if status == "approved" else spec.get("recommended_action")
            entities = spec.get("approved_entities") if status == "approved" else spec.get("recommended_entities")

            if action == "exclude_from_clean_panel":
                excluded.append({
                    "family_id": spec["family_id"],
                    "key": key,
                    "status": status,
                    "action": action,
                    "before_entities": orig["sequences"][1:],
                    "rationale": spec["rationale"],
                })
                continue
            if action == "replace_entities":
                if not entities:
                    raise ValueError(f"Missing replacement entities for {key}")
                new_entry = copy.deepcopy(orig)
                new_entry["sequences"] = [copy.deepcopy(orig["sequences"][0])] + copy.deepcopy(entities)
                v2_entries.append(new_entry)
                changed.append({
                    "family_id": spec["family_id"],
                    "key": key,
                    "status": status,
                    "action": action,
                    "before_entities": orig["sequences"][1:],
                    "after_entities": new_entry["sequences"][1:],
                    "rationale": spec["rationale"],
                })
                continue
            if action == "keep_as_is":
                v2_entries.append(copy.deepcopy(orig))
                unchanged.append(key)
                continue
            raise ValueError(f"Unsupported adjudication action '{action}' for {key}")

        v2_entries.append(copy.deepcopy(orig))
        unchanged.append(key)

    manifest = {
        "schema_version": adjudication.get("schema_version", "road_b1_dev_adjudication_v2"),
        "mode": "recommended_staging" if use_recommended else "approved_final",
        "n_legacy_entries": len(legacy_entries),
        "n_v2_entries": len(v2_entries),
        "n_changed": len(changed),
        "n_excluded": len(excluded),
        "n_unchanged": len(unchanged),
        "changed": changed,
        "excluded": excluded,
        "excluded_keys": [r["key"] for r in excluded],
        "changed_keys": [r["key"] for r in changed],
    }
    return v2_entries, manifest


def write_clean_dev_inputs(
    source_inputs: Path,
    adjudication_path: Path,
    out_dir: Path,
    *,
    use_recommended: bool = False,
) -> dict:
    src = source_inputs.resolve()
    dst = out_dir.resolve()
    if dst == src.parent:
        raise ValueError(f"Output directory must be distinct from legacy source directory: {dst}")
    raw_src = src.read_bytes()
    legacy_entries = json.loads(raw_src.decode("utf-8"))
    adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))
    v2_entries, manifest = build_clean_dev_inputs(
        legacy_entries, adjudication, use_recommended=use_recommended
    )

    dst.mkdir(parents=True, exist_ok=False)
    out_inputs = dst / "protenix_inputs_v2.json"
    out_bytes = (json.dumps(v2_entries, indent=2) + "\n").encode("utf-8")
    out_inputs.write_bytes(out_bytes)

    manifest["source_inputs_path"] = str(src)
    manifest["source_inputs_sha256"] = sha256_bytes(raw_src)
    manifest["adjudication_path"] = str(adjudication_path.resolve())
    manifest["adjudication_sha256"] = sha256_bytes(adjudication_path.read_bytes())
    manifest["v2_inputs_path"] = str(out_inputs)
    manifest["v2_inputs_sha256"] = sha256_bytes(out_bytes)

    out_manifest = dst / "protenix_inputs_v2_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-inputs", type=Path, default=DEFAULT_LEGACY_DEV_INPUTS)
    ap.add_argument("--adjudication", type=Path, default=DEFAULT_ADJUDICATION)
    ap.add_argument("--out-dir", type=Path, required=True, help="Brand-new output directory (must not exist)")
    ap.add_argument(
        "--use-recommended",
        action="store_true",
        help="Allow recommended defaults for pending_signoff families (staging build)",
    )
    args = ap.parse_args(argv)
    manifest = write_clean_dev_inputs(
        args.source_inputs,
        args.adjudication,
        args.out_dir,
        use_recommended=args.use_recommended,
    )
    print(
        json.dumps(
            {
                "mode": manifest["mode"],
                "n_legacy": manifest["n_legacy_entries"],
                "n_v2": manifest["n_v2_entries"],
                "changed_keys": manifest["changed_keys"],
                "excluded_keys": manifest["excluded_keys"],
                "v2_inputs_sha256": manifest["v2_inputs_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
