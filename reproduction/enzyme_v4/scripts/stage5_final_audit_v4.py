#!/usr/bin/env python3
"""Stage 5 Step 4: Final independent observed-sequence 7-set zero-leakage & strict temporal audit for V4."""
import collections
import json
import pathlib
import subprocess
import time

import numpy as np

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
V3_ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
MMAP_DIR = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v4_pre202508")
PROT7_FA = ROOT / "tmp/protected_strict_v4_all7.fasta"
V3_INFAM_FA = V3_ROOT / "audit_stage4/audit_val_infam_observed.fasta"
MMSEQS = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"

TMP = ROOT / "tmp/final_audit_tmp"
AA_LIST = "ACDEFGHIKLMNPQRSTVWY"


def count_panel_ec(panel: list[dict]) -> dict[str, int]:
    counts = collections.Counter()
    for row in panel:
        primary = row["primary_ec1"]
        if primary not in set("1234567") or row["ec1"] not in (primary, [primary]):
            raise ValueError(f"{row['key']}: inconsistent ec1 and primary_ec1")
        numbers = row.get("ec_numbers", [])
        if numbers and (any(ec.count(".") != 3 for ec in numbers)
                        or not any(ec.startswith(primary + ".") for ec in numbers)):
            raise ValueError(f"{row['key']}: check ec_numbers against primary_ec1")
        counts[primary] += 1
    return dict(sorted(counts.items()))


def decode_seq(arr: np.ndarray) -> str:
    return "".join(AA_LIST[i] if 0 <= int(i) < 20 else "X" for i in arr)


def count_3mode_hits(q_fa: pathlib.Path, t_fa: pathlib.Path, tag: str, min_id: float) -> set[str]:
    hits = set()
    for cm in (0, 1, 2):
        tsv = TMP / f"{tag}_cm{cm}.tsv"
        tdir = TMP / f"{tag}_t{cm}"
        subprocess.run(
            [MMSEQS, "easy-search", str(q_fa), str(t_fa), str(tsv), str(tdir),
             "--min-seq-id", str(min_id), "-c", "0.8", "--cov-mode", str(cm), "-e", "1e-3",
             "--threads", "24", "-v", "0"],
            check=True,
        )
        with tsv.open(encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    hits.add(l.split("\t", 1)[0].split("|", 1)[0])
    return hits


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    header = json.loads((MMAP_DIR / "header.json").read_text(encoding="utf-8"))
    meta = [json.loads(l) for l in (MMAP_DIR / "meta.jsonl").open(encoding="utf-8") if l.strip()]
    rich = [json.loads(l) for l in (ROOT / "manifests/train_enzyme_v4_metadata.jsonl").open(encoding="utf-8") if l.strip()]
    rcsb_meta = json.loads((ROOT / "stage5/rcsb_release_dates.json").read_text(encoding="utf-8"))
    prot_json = json.loads((V3_ROOT / "manifests_stage1/protected_eval_ONLY_pdbs_v3.json").read_text(encoding="utf-8"))
    prot_pdbs = set()
    if isinstance(prot_json, list):
        prot_pdbs.update(str(x)[:4].lower() for x in prot_json)
    elif isinstance(prot_json, dict):
        for v in prot_json.values():
            if isinstance(v, list):
                prot_pdbs.update(str(x)[:4].lower() for x in v)
    for r in (json.loads(l) for l in (ROOT / "manifests/test_v4_rare12_panel.jsonl").open(encoding="utf-8") if l.strip()):
        prot_pdbs.add(str(r["pdb_id"]).lower()[:4])
    cat_json = json.loads((ROOT / "meta/catinpaint_48.json").read_text(encoding="utf-8"))
    for x in cat_json.get("per_enzyme", []):
        if x.get("key"):
            prot_pdbs.add(str(x["key"])[:4].lower())

    offsets = np.load(MMAP_DIR / "offsets.npy")
    tot_L = int(offsets[-1, 0])
    S_mm = np.memmap(MMAP_DIR / "S.bin", dtype=np.int8, mode="r", shape=(tot_L,))
    cl_mm = np.memmap(MMAP_DIR / "chain_labels.bin", dtype=np.int16, mode="r", shape=(tot_L,))

    # 1. Decode ALL training observed chains >=30aa directly from packed S.bin + chain_labels.bin
    obs_fa = TMP / "v4_final_train_observed.fasta"
    n_chains = 0
    with obs_fa.open("w", encoding="utf-8") as fout:
        for i, m in enumerate(meta):
            r0, r1 = int(offsets[i, 0]), int(offsets[i + 1, 0])
            Si = np.array(S_mm[r0:r1])
            cli = np.array(cl_mm[r0:r1])
            for ch in sorted(set(int(c) for c in cli.tolist())):
                idx = np.where(cli == ch)[0]
                if len(idx) >= 30:
                    fout.write(f">{m['key']}|{ch}\n{decode_seq(Si[idx])}\n")
                    n_chains += 1

    leaks_strict7 = count_3mode_hits(obs_fa, PROT7_FA, "v4_final_vs_strict7", 0.3)
    leaks_infam95 = count_3mode_hits(obs_fa, V3_INFAM_FA, "v4_final_vs_infam95", 0.95)

    # 2. Temporal & donor PDB audit across ALL packed entries
    post_t1 = []
    missing_date_t1 = []
    post_donor_t2 = []
    prot_donor_t2 = []
    for m, rc in zip(meta, rich):
        if int(m["tier"]) == 1:
            d = str(m.get("release_date") or "")
            if not d:
                missing_date_t1.append(m["key"])
            elif d > "2025-07-31":
                post_t1.append((m["key"], d))
        else:
            for dp in (rc.get("donor_pdbs") or []):
                dp4 = str(dp).lower()[:4]
                if dp4 in prot_pdbs:
                    prot_donor_t2.append((m["key"], dp4))
                dd = rcsb_meta.get(dp4, {}).get("release_date", "")
                if not dd or dd > "2025-07-31":
                    post_donor_t2.append((m["key"], dp4, dd))

    # 3. Byte-size & V3 immutability checks
    cat_mask_p = MMAP_DIR / "catalytic_cores/catalytic_mask.bin"
    s_bin_p = MMAP_DIR / "S.bin"
    cat_sum = json.loads((MMAP_DIR / "catalytic_cores/summary.json").read_text(encoding="utf-8"))
    v3_header = json.loads(pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634/header.json").read_text(encoding="utf-8"))

    # 4. General-93 test set verification
    g93_panel = [json.loads(l) for l in (ROOT / "manifests/test_v4_general_93_panel.jsonl").open(encoding="utf-8") if l.strip()]
    g93_mods = collections.Counter(r.get("modality", "") for r in g93_panel)
    g93_ecs = count_panel_ec(g93_panel)
    g93_files_ok = all(
        pathlib.Path(r["input_path"]).is_file() and pathlib.Path(r["e18_input_path"]).is_file()
        for r in g93_panel
    )

    audit = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "train_mmap_dir": str(MMAP_DIR),
        "train_count": len(meta),
        "tier1_count": header["tier1_count"],
        "tier2_count": header["tier2_count"],
        "unified_c30_families": header["unified_c30_families"],
        "modalities": header["modalities"],
        "ec1": header["ec1"],
        "observed_chains_checked": n_chains,
        "strict7_30pct_observed_leaks": len(leaks_strict7),
        "val_infam_95pct_observed_leaks": len(leaks_infam95),
        "t1_post_20250731_count": len(post_t1),
        "t1_missing_date_count": len(missing_date_t1),
        "t2_post_20250731_donor_count": len(post_donor_t2),
        "t2_protected_donor_count": len(prot_donor_t2),
        "catalytic_mask_byte_aligned": bool(cat_mask_p.stat().st_size == s_bin_p.stat().st_size == header["total_residues"]),
        "catalytic_summary": {
            "covered_entries": cat_sum["covered_entries"],
            "coverage_rate": cat_sum["coverage_rate"],
            "catalytic_residues_masked": cat_sum["catalytic_residues_masked"],
            "mean_fixed_per_covered": cat_sum["mean_fixed_per_covered"],
        },
        "v3_baseline_count_unchanged": v3_header["count"],
        "test_v4_general_93": {
            "count": len(g93_panel),
            "subsets": dict(collections.Counter(r["test_subset"] for r in g93_panel)),
            "modalities": dict(g93_mods),
            "ec1": g93_ecs,
            "all_input_files_verified": g93_files_ok,
        },
        "leak_examples_if_any": sorted(leaks_strict7)[:10] + sorted(leaks_infam95)[:10],
    }
    (ROOT / "manifests/dataset_v4_final_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
