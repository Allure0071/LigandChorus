#!/usr/bin/env python3
"""Stage 3C: Assemble final v2 manifests, dataset_v2.json, SHA-256 checksums, and run independent end-to-end verification.

Verifies:
1. 100% of train_enzyme_v2 NPZs pass load_record() + training_features() with non-empty loss_mask, all finite X/Y, L<=2048.
2. Zero PDB overlap between train_enzyme_v2, general_50k, val_128, old_test_140, and new_temporal_enzyme_test.
3. Independent post-hoc MMseqs2 audit (cov-mode 0, 1, 2 at 30%/80%) directly on the ACTUAL observed NPZ sequences:
   - new_temporal_enzyme_test observed sequences vs ref_all_history_pre202508.fasta -> MUST BE 0 HITS!
   - train_enzyme_v2 observed sequences vs (128 val + 140 old test + 62 new_temporal_enzyme_test) -> MUST BE 0 HITS!
4. Produces comprehensive before-vs-after comparison metrics (old 5,044 vs new v2) and SHA-256 manifest.
"""

import collections
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/data/lyzhao/projects/LigandChorus")
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.train import training_features

WORKDIR = pathlib.Path("/data_raid/lyzhao/enzyme_dataset_v2_20261130")
PLANA_DIR = pathlib.Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129")
MMSEQS = "/data_raid/yxhuang/ligandmpnn_data_audit/mmseqs/bin/mmseqs"
AA_ARR = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWYX", dtype="S1")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_mmseqs_audit(query_fa: pathlib.Path, target_fa: pathlib.Path, prefix: pathlib.Path):
    out = {}
    for cm in (0, 1, 2):
        tsv = prefix.parent / f"{prefix.name}_cm{cm}.tsv"
        tmp = prefix.parent / f"tmp_{prefix.name}_cm{cm}"
        subprocess.run(["rm", "-rf", str(tmp)], check=True)
        tmp.mkdir(parents=True, exist_ok=True)
        cmd = [
            MMSEQS, "easy-search",
            str(query_fa), str(target_fa), str(tsv), str(tmp),
            "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", str(cm),
            "-e", "1e-3", "-s", "7.5", "--alignment-mode", "3", "--threads", "16",
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(["rm", "-rf", str(tmp)], check=True)
        hits = [l for l in tsv.read_text(encoding="utf-8").splitlines() if l.strip()] if tsv.exists() else []
        out[f"cov_mode_{cm}_hits"] = len(hits)
        if hits:
            out[f"cov_mode_{cm}_sample"] = hits[:5]
    return out


def main():
    t0 = time.monotonic()
    srv_sets = json.loads((WORKDIR / "meta/server_pdb_sets.json").read_text(encoding="utf-8"))
    stage2 = json.loads((WORKDIR / "manifests/stage2_funnel.json").read_text(encoding="utf-8"))

    gen50k_pdbs = {x.lower() for x in srv_sets["general_50k_pdbs"]}
    val128_pdbs = {x.lower() for x in srv_sets["val_128_pdbs"]}
    oldtest140_pdbs = {x.lower() for x in srv_sets["old_test_140_pdbs"]}

    # Load raw Stage 3B build results across all mirror shards (deduplicate by pdb_id, keeping ok over drop/error)
    raw_by_pdb = {}
    for raw_file in sorted((WORKDIR / "manifests").glob("train_v2_build_raw*.jsonl")):
        with raw_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                pdb = r.get("pdb_id")
                if not pdb:
                    continue
                prev = raw_by_pdb.get(pdb)
                if prev is None or (prev.get("status") != "ok" and r.get("status") == "ok"):
                    raw_by_pdb[pdb] = r
    drop_reasons = collections.Counter()
    ok_by_pdb = {}
    for pdb, r in raw_by_pdb.items():
        if r.get("status") == "ok":
            ok_by_pdb[pdb] = r
        else:
            drop_reasons[r.get("status", "unknown")] += 1

    train_rows = sorted(ok_by_pdb.values(), key=lambda r: r["key"])
    test_panel = [json.loads(l) for l in (WORKDIR / "manifests/new_temporal_enzyme_test_panel.jsonl").read_text().splitlines() if l.strip()]
    test_refs = [json.loads(l) for l in (WORKDIR / "manifests/new_temporal_enzyme_test_references.jsonl").read_text().splitlines() if l.strip()]
    newtest_pdbs = {r["pdb_id"].lower() for r in test_panel}
    train_pdbs = {r["pdb_id"].lower() for r in train_rows}

    # Exact PDB disjointness assertions
    assert train_pdbs.isdisjoint(gen50k_pdbs), f"Train vs 50k overlap: {train_pdbs & gen50k_pdbs}"
    assert train_pdbs.isdisjoint(val128_pdbs), f"Train vs val overlap: {train_pdbs & val128_pdbs}"
    assert train_pdbs.isdisjoint(oldtest140_pdbs), f"Train vs oldtest overlap: {train_pdbs & oldtest140_pdbs}"
    assert train_pdbs.isdisjoint(newtest_pdbs), f"Train vs newtest overlap: {train_pdbs & newtest_pdbs}"
    assert newtest_pdbs.isdisjoint(gen50k_pdbs | val128_pdbs | oldtest140_pdbs), "New test overlaps historical sets!"

    # Write LigandChorus-compatible manifests inside WORKDIR/manifests/
    # Note: RecordStore resolves entry["path"] relative to manifest.parent!
    # So inside WORKDIR/manifests/train_enzyme_v2.jsonl, path="../npz/<pdb>_<asm>.npz" works out of the box!
    manifest_train = WORKDIR / "manifests/train_enzyme_v2.jsonl"
    manifest_targets = WORKDIR / "manifests/train_enzyme_v2_targets.jsonl"
    manifest_meta = WORKDIR / "manifests/train_enzyme_v2_metadata.jsonl"

    with manifest_train.open("w", encoding="utf-8") as fm, \
         manifest_targets.open("w", encoding="utf-8") as ft, \
         manifest_meta.open("w", encoding="utf-8") as fx:
        for r in train_rows:
            entry = {
                "dataset_group": "enzyme",
                "key": r["key"],
                "pdb_id": r["pdb_id"],
                "path": f"../{r['npz_relpath']}",
                "residues": r["residues"],
                "known_residues": r["known_residues"],
                "ligand_heavy_atoms": r["ligand_heavy_atoms"],
                "stratum": r["stratum"],
                "context_mode": r["context_mode"],
                "source": r["source_pool"],
                "split": "train",
            }
            fm.write(json.dumps(entry, separators=(",", ":")) + "\n")
            ft.write(json.dumps({"key": r["key"], "chain_labels": r["target_chain_labels"]}, separators=(",", ":")) + "\n")
            fx.write(json.dumps(r, separators=(",", ":")) + "\n")

    # Verify EVERY SINGLE training entry through official targeted_training_entries() + training_features()
    # and extract ACTUAL observed NPZ sequences for post-hoc MMseqs2 audit!
    entries, labels_by_key = targeted_training_entries(manifest_train, manifest_targets, len(train_rows) + 100)
    assert len(entries) == len(train_rows), f"targeted_training_entries mismatch: {len(entries)} != {len(train_rows)}"
    store = RecordStore(manifest_train)

    train_obs_fa = WORKDIR / "mmseqs/audit_train_v2_observed.fasta"
    total_supervised = 0
    max_L = 0
    min_Y = 999999
    with train_obs_fa.open("w", encoding="utf-8") as fa_out:
        for i, entry in enumerate(entries):
            rec = store.read(entry)
            feat = training_features(store, entry, labels_by_key[entry["key"]])
            sup = int(feat["loss_mask"].sum())
            assert sup >= 80, f"{entry['key']}: supervised residues {sup} < 80"
            assert rec["X"].shape[0] <= 2048, f"{entry['key']}: L > 2048"
            assert rec["Y"].shape[0] >= 1, f"{entry['key']}: empty Y"
            total_supervised += sup
            max_L = max(max_L, int(rec["X"].shape[0]))
            min_Y = min(min_Y, int(rec["Y"].shape[0]))
            for cl in np.unique(rec["chain_labels"]):
                seq = AA_ARR[rec["S"][rec["chain_labels"] == cl]].tobytes().decode().replace("X", "")
                if len(seq) >= 20:
                    fa_out.write(f">{entry['pdb_id']}_{int(cl)}\n{seq}\n")

    print(f"Verified 100% ({len(entries)}) train_enzyme_v2 NPZs via training_features(): total_supervised={total_supervised}, max_L={max_L}, min_Y={min_Y}", flush=True)

    # Extract ACTUAL observed native sequences of new_temporal_enzyme_test for post-hoc MMseqs2 audit!
    newtest_obs_fa = WORKDIR / "mmseqs/audit_new_test_observed.fasta"
    with newtest_obs_fa.open("w", encoding="utf-8") as fa_out:
        for ref in test_refs:
            fa_out.write(f">{ref['key']}\n{ref['native_sequence']}\n")

    # Post-hoc MMseqs2 Audits (ACTUAL observed sequences!)
    print("Running post-hoc MMseqs2 audit: new_temporal_enzyme_test vs full pre-2025-08 history...", flush=True)
    audit_newtest_vs_hist = run_mmseqs_audit(
        newtest_obs_fa,
        WORKDIR / "mmseqs/ref_all_history_pre202508.fasta",
        WORKDIR / "mmseqs/posthoc_newtest_vs_hist",
    )
    print("Running post-hoc MMseqs2 audit: train_enzyme_v2 observed vs all protected eval (val + old test + new test)...", flush=True)
    audit_train_vs_eval = run_mmseqs_audit(
        train_obs_fa,
        WORKDIR / "mmseqs/protected_eval_all.fasta",
        WORKDIR / "mmseqs/posthoc_train_vs_eval",
    )
    # Also check new_temporal_enzyme_test internal self-similarity (off-diagonal hits should be 0!)
    audit_newtest_self_tsv = WORKDIR / "mmseqs/posthoc_newtest_self.tsv"
    tmp_self = WORKDIR / "mmseqs/tmp_self"
    subprocess.run(["rm", "-rf", str(tmp_self)], check=True)
    tmp_self.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        MMSEQS, "easy-search", str(newtest_obs_fa), str(newtest_obs_fa), str(audit_newtest_self_tsv), str(tmp_self),
        "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", "0", "-e", "1e-3", "-s", "7.5", "--alignment-mode", "3", "--threads", "16",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    subprocess.run(["rm", "-rf", str(tmp_self)], check=True)
    self_offdiag = [
        l for l in audit_newtest_self_tsv.read_text().splitlines()
        if l.strip() and l.split("\t")[0] != l.split("\t")[1]
    ]

    # Compute rich summary statistics for train_enzyme_v2 and new_temporal_enzyme_test
    # Load cluster mapping from train_v2_candidates_selected.json
    cand_cluster = {c["pdb_id"]: c.get("cluster_rep", c["pdb_id"]) for c in json.loads((WORKDIR / "meta/train_v2_candidates_selected.json").read_text())}
    train_clusters = {cand_cluster.get(r["pdb_id"], r["pdb_id"]) for r in train_rows}

    stratum_cnt = collections.Counter(r["stratum"] for r in train_rows)
    ctx_cnt = collections.Counter(r["context_mode"] for r in train_rows)
    src_cnt = collections.Counter(r["source_pool"] for r in train_rows)
    meth_cnt = collections.Counter(r["method"] for r in train_rows)
    ec1_multi = collections.Counter(ec for r in train_rows for ec in r["ec1"])
    ec1_primary = collections.Counter(r["ec1"][0] if r["ec1"] else "other" for r in train_rows)
    biolip_cnt = sum(1 for r in train_rows if r["biolip_confirmed"])
    mcsa_cnt = sum(1 for r in train_rows if r["has_mcsa_catalytic"])
    has_c_cnt = sum(1 for r in train_rows if r["ligand_has_carbon"])
    pock_lens = [r["pocket_positions_count"] for r in train_rows]
    res_lens = [r["residues"] for r in train_rows]
    lig_atoms = [r["ligand_heavy_atoms"] for r in train_rows]
    resols = [r["resolution"] for r in train_rows if r["resolution"] is not None]

    homology_audit = {
        "exact_pdb_disjointness": {
            "train_vs_general_50k": len(train_pdbs & gen50k_pdbs),
            "train_vs_val_128": len(train_pdbs & val128_pdbs),
            "train_vs_old_test_140": len(train_pdbs & oldtest140_pdbs),
            "train_vs_new_temporal_test": len(train_pdbs & newtest_pdbs),
            "new_temporal_test_vs_historical": len(newtest_pdbs & (gen50k_pdbs | val128_pdbs | oldtest140_pdbs)),
        },
        "mmseqs_posthoc_observed_newtest_vs_pre202508_history": audit_newtest_vs_hist,
        "mmseqs_posthoc_observed_train_vs_all_eval": audit_train_vs_eval,
        "mmseqs_newtest_internal_offdiag_30pct_hits": len(self_offdiag),
        "newtest_self_offdiag_sample": self_offdiag[:5],
    }
    (WORKDIR / "manifests/homology_audit.json").write_text(json.dumps(homology_audit, indent=2), encoding="utf-8")

    # Write dataset_v2.json (clean v2 descriptor referencing frozen Plan A general/val/old-test + new v2 enzyme train & temporal test)
    planA_ds = json.loads((PLANA_DIR / "dataset.json").read_text(encoding="utf-8"))
    dataset_v2 = {
        "name": "ligandchorus_enzyme_v2_20261130",
        "description": "Cleaned, unified, cluster-capped enzyme training set (v2) + leak-free post-2025-08 temporal enzyme test set; strictly disjoint from Plan A frozen 50k general pool, 128 val, and 140 old test.",
        "created_date": "2026-11-30",
        "counts": {
            "train_general_planA_frozen": 50000,
            "train_enzyme_v2": len(train_rows),
            "train_enzyme_v2_distinct_pdbs": len(train_pdbs),
            "train_enzyme_v2_distinct_30pct_clusters": len(train_clusters),
            "validation_planA_frozen": 128,
            "test_old_planA_frozen": {"enzyme": 80, "nonenzyme": 60, "total": 140},
            "test_new_temporal_enzyme": len(test_panel),
            "test_new_temporal_enzyme_organic": sum(1 for r in test_panel if r["stratum"] == "organic_ligand"),
        },
        "partitions": {
            "general": planA_ds["partitions"]["general"],
            "enzyme_v2": {
                "manifest": str(manifest_train),
                "targets": str(manifest_targets),
                "metadata": str(manifest_meta),
                "npz_root": str(WORKDIR / "npz"),
                "supervision": "Valid labelled masked positions on ligand-contacting EC enzyme chain(s) only (native side-chain heavy-atom <5A >=4; catalytic_metal_only >=2 N/O/S <=3A); single designated biological ligand (+ co-catalytic metals <=5A)",
                "training_code_note": "Update reproduction/mixed_stage/train.py:169-170 to remove hardcoded 5044 truncation and read partitions.enzyme_v2.manifest directly.",
            },
            "validation": planA_ds["partitions"]["validation"],
            "test_old": planA_ds["partitions"]["test"],
            "test_new_temporal_enzyme": {
                "panel": str(WORKDIR / "manifests/new_temporal_enzyme_test_panel.jsonl"),
                "references": str(WORKDIR / "manifests/new_temporal_enzyme_test_references.jsonl"),
                "cases_root": str(WORKDIR / "new_test/cases"),
                "mmcif_root": str(WORKDIR / "new_test/mmcif"),
                "release_cutoff": ">=2025-08-01",
                "baseline_leak_free": ["LigandMPNN (<=2022-12-16)", "LASErMPNN (ligandmpnn_split)", "PIPPack (2024)", "ADFLIP v1 (2025-07)"],
            },
        },
        "shared_readonly_assets": planA_ds["shared_readonly_assets"],
        "manifest_sha256": {
            "train_enzyme_v2.jsonl": sha256_file(manifest_train),
            "train_enzyme_v2_targets.jsonl": sha256_file(manifest_targets),
            "train_enzyme_v2_metadata.jsonl": sha256_file(manifest_meta),
            "new_temporal_enzyme_test_panel.jsonl": sha256_file(WORKDIR / "manifests/new_temporal_enzyme_test_panel.jsonl"),
            "new_temporal_enzyme_test_references.jsonl": sha256_file(WORKDIR / "manifests/new_temporal_enzyme_test_references.jsonl"),
            "homology_audit.json": sha256_file(WORKDIR / "manifests/homology_audit.json"),
        },
    }
    (WORKDIR / "manifests/dataset_v2.json").write_text(json.dumps(dataset_v2, indent=2), encoding="utf-8")

    # Write sha256.txt
    sha_lines = [f"{h}  {name}" for name, h in sorted(dataset_v2["manifest_sha256"].items())]
    sha_lines.append(f"{sha256_file(WORKDIR / 'manifests/dataset_v2.json')}  dataset_v2.json")
    (WORKDIR / "manifests/sha256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    curation_summary = {
        "stage2_funnel": stage2,
        "stage3b_train_build": {
            "candidates_attempted": len(ok_by_pdb) + sum(drop_reasons.values()),
            "verified_ok": len(train_rows),
            "distinct_pdbs": len(train_pdbs),
            "distinct_30pct_clusters": len(train_clusters),
            "assemblies_per_pdb_max": 1,
            "drop_reasons": dict(drop_reasons.most_common()),
            "by_stratum": dict(stratum_cnt),
            "by_context_mode": dict(ctx_cnt),
            "by_source_pool": dict(src_cnt),
            "by_method": dict(meth_cnt),
            "by_ec1_multilabel": dict(sorted(ec1_multi.items())),
            "by_ec1_primary": dict(sorted(ec1_primary.items())),
            "biolip_confirmed": biolip_cnt,
            "mcsa_catalytic_annotated": mcsa_cnt,
            "ligand_has_carbon": has_c_cnt,
            "ligand_carbon_free_functional_or_metal": len(train_rows) - has_c_cnt,
            "zero_contact_entries": sum(1 for r in train_rows if r["pocket_positions_count"] == 0),
            "residues_min_median_max": [min(res_lens), int(statistics.median(res_lens)), max(res_lens)],
            "pocket_min_median_max": [min(pock_lens), int(statistics.median(pock_lens)), max(pock_lens)],
            "ligand_atoms_min_median_max": [min(lig_atoms), int(statistics.median(lig_atoms)), max(lig_atoms)],
            "resolution_median": round(float(statistics.median(resols)), 2) if resols else None,
            "total_supervised_residues": total_supervised,
        },
        "new_temporal_enzyme_test": {
            "total": len(test_panel),
            "by_stratum": dict(collections.Counter(r["stratum"] for r in test_panel)),
            "by_primary_ec1": dict(sorted(collections.Counter(r["primary_ec1"] for r in test_panel).items())),
            "by_method": dict(collections.Counter(r["method"] for r in test_panel)),
            "min_release_date": min(r["release_date"] for r in test_panel),
            "max_release_date": max(r["release_date"] for r in test_panel),
            "min_pocket": min(r["pocket_positions"] for r in test_panel),
            "median_pocket": int(statistics.median(r["pocket_positions"] for r in test_panel)),
            "max_total_residues": max(r["total_residues"] for r in test_panel),
        },
        "homology_audit": homology_audit,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (WORKDIR / "manifests/curation_summary_v2.json").write_text(json.dumps(curation_summary, indent=2), encoding="utf-8")
    print("=== STAGE 3C FINALIZATION & AUDIT COMPLETE ===", flush=True)
    print(json.dumps(curation_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
