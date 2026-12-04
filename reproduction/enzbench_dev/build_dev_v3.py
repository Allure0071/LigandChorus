#!/usr/bin/env python3
"""Build the frozen EnzBench-Dev (test_dev_v3) intermediate benchmark package on .60.

Composition (141 structures total, 100% Tier-1 experimental crystals):
  - Enzyme panel (`enzyme_dev`, 81 independent 30% families from T1-Holdout-V3):
      * 1 structure per 30% family (eliminates single-family weight distortion)
      * Balanced EC 1-7 (12/12/11/10/11/10/15) and 5 modalities
        (organic 20, multi_ligand 17, catalytic_metal 16, short_peptide 15, covalent 13)
      * Strictly 30%/80% 3-mode MMseqs2 isolated from train_enzyme_v3, planA_general_clean_48485,
        and AlphaFill donor PDBs (0 leakage for all LigandChorus models).
  - Non-enzyme regression panel (`nonenzyme_60`, 60 structures across 7 families from test140):
      * Guards general ligand-conditioned folding quality across iterations.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3-root", type=Path, default=Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203"))
    p.add_argument("--formal-inputs-140", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140"))
    p.add_argument("--out", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_v3"))
    args = p.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load 81 T1-Holdout-V3 enzyme families + references
    v3_panel = [
        json.loads(l)
        for l in (args.v3_root / "manifests/test_v3_struct_panel.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    v3_refs = {
        r["key"]: r
        for r in (
            json.loads(l)
            for l in (args.v3_root / "manifests/test_v3_struct_references.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    holdout_rows = [r for r in v3_panel if str(r.get("test_subset", "")).lower() == "t1-holdout-v3"]
    assert len(holdout_rows) == 81, f"Expected 81 T1-Holdout-V3 families, got {len(holdout_rows)}"

    # 2. Load 60 NonEnz-60 structures + references from frozen formal_inputs_140
    f140 = args.formal_inputs_140.resolve()
    panel140 = [
        json.loads(l)
        for l in (f140 / "common_panel.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if l.strip()
    ]
    non_rows = [r for r in panel140 if r["test_group"] == "nonenzyme"]
    assert len(non_rows) == 60, f"Expected 60 non-enzyme cases, got {len(non_rows)}"
    non_refs = {
        r["key"]: r
        for r in (
            json.loads(l)
            for l in (f140 / "scoring_references_nonenzyme.jsonl").read_text(encoding="utf-8-sig").splitlines()
            if l.strip()
        )
    }

    dev_panel = []
    dev_refs = []

    for r in holdout_rows:
        key = r["key"]
        pdb_id = r["pdb_id"].lower()
        cdir = args.v3_root / "test_cases/holdout_v3" / pdb_id
        npz_p = cdir / "e18_input.npz"
        pdb_p = cdir / "backbone.pdb"
        aln_p = cdir / "alignment.json"
        assert npz_p.is_file() and pdb_p.is_file() and aln_p.is_file(), f"Missing files in {cdir}"
        rel_date = str(r.get("release_date") or "")[:10]
        is_post_lmpnn = bool(rel_date and rel_date > "2022-12-16")
        dev_panel.append({
            "key": key,
            "pdb_id": pdb_id,
            "group": "enzyme_dev",
            "family_id": r.get("c30_id") or key,
            "ec1": str(r.get("ec1") or ""),
            "modality": str(r.get("modality") or ""),
            "lig_sig": str(r.get("lig_sig") or ""),
            "release_date": rel_date,
            "is_post_lmpnn": is_post_lmpnn,
            "resolution": r.get("resolution"),
            "source_subset": "T1-Holdout-V3",
            "e18_input_path": str(npz_p),
            "backbone_pdb_path": str(pdb_p),
            "alignment_path": str(aln_p),
            "e18_input_sha256": sha256_file(npz_p),
            "backbone_pdb_sha256": sha256_file(pdb_p),
            "alignment_sha256": sha256_file(aln_p),
        })
        ref = dict(v3_refs[key])
        assert ref["key"] == key and ref["pocket_positions"], f"Invalid ref for {key}"
        dev_refs.append(ref)

    for r in non_rows:
        key = r["key"]
        cdir = f140 / "cases" / key
        npz_p = cdir / "e18_input.npz"
        pdb_p = cdir / Path(r["input_path"]).name
        aln_p = cdir / "alignment.json"
        assert npz_p.is_file() and pdb_p.is_file() and aln_p.is_file(), f"Missing files in {cdir}"
        dev_panel.append({
            "key": key,
            "pdb_id": key.split("_")[0].lower(),
            "group": "nonenzyme_60",
            "family_id": r["family_id"],
            "ec1": "",
            "modality": "nonenzyme_small_mol",
            "lig_sig": "",
            "release_date": "",
            "is_post_lmpnn": False,
            "resolution": None,
            "source_subset": "test140_nonenzyme",
            "e18_input_path": str(npz_p),
            "backbone_pdb_path": str(pdb_p),
            "alignment_path": str(aln_p),
            "e18_input_sha256": sha256_file(npz_p),
            "backbone_pdb_sha256": sha256_file(pdb_p),
            "alignment_sha256": sha256_file(aln_p),
        })
        ref = dict(non_refs[key])
        assert ref["key"] == key and ref["pocket_positions"], f"Invalid ref for {key}"
        dev_refs.append(ref)

    panel_out = out / "enzbench_dev_v3_panel.jsonl"
    refs_out = out / "enzbench_dev_v3_references.jsonl"
    with panel_out.open("w", encoding="utf-8") as f:
        for row in dev_panel:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    with refs_out.open("w", encoding="utf-8") as f:
        for ref in dev_refs:
            f.write(json.dumps(ref, ensure_ascii=False, separators=(",", ":")) + "\n")

    enz_panel = [r for r in dev_panel if r["group"] == "enzyme_dev"]
    non_panel = [r for r in dev_panel if r["group"] == "nonenzyme_60"]
    descriptor = {
        "name": "EnzBench-Dev (test_dev_v3)",
        "built_date": "2026-12-04",
        "purpose": "Intermediate cross-model & cross-route development benchmark between val_v3/val128 and the sealed 65-family post-2025-08 temporal blind test (test_blind_v3).",
        "rules": [
            "Never use EnzBench-Dev for checkpoint selection, early stopping, or temperature grid search (those belong exclusively to val_v3 / val128).",
            "Score only locked model checkpoints with pre-calibrated diversity-matched temperatures.",
            "External baselines (LigandMPNN / LASErMPNN / ADFLIP) have pre-2022-12-16 training exposure on 57/81 enzyme families; treat external baselines on all-81 as a strict upper reference and also inspect the 12-family post-LMPNN (>2022-12-16) slice.",
            "Keep the 65-family post-2025-08 test_blind_v3 (T1-Anchor 59 + T1-Modal 6) strictly sealed until final model lock."
        ],
        "counts": {
            "total": len(dev_panel),
            "enzyme_dev": len(enz_panel),
            "enzyme_dev_distinct_30pct_families": len({r["family_id"] for r in enz_panel}),
            "enzyme_dev_post_lmpnn_gt_2022_12_16": sum(1 for r in enz_panel if r["is_post_lmpnn"]),
            "nonenzyme_60": len(non_panel),
            "nonenzyme_60_families": len({r["family_id"] for r in non_panel}),
        },
        "enzyme_dev_ec1": dict(sorted(Counter(r["ec1"] for r in enz_panel).items())),
        "enzyme_dev_modality": dict(sorted(Counter(r["modality"] for r in enz_panel).items())),
        "files": {
            "panel": str(panel_out),
            "panel_sha256": sha256_file(panel_out),
            "references": str(refs_out),
            "references_sha256": sha256_file(refs_out),
        },
    }
    desc_out = out / "dataset_dev_v3.json"
    desc_out.write_text(json.dumps(descriptor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(descriptor, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
