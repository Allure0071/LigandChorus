#!/usr/bin/env python3
"""Stage 4 pre-split observed-sequence 6-set zero-leakage verification & T1/T0 candidate summary for V4."""
import collections
import json
import pathlib
import statistics
import subprocess
import time

import numpy as np

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
V3_MMAP_META = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634/meta.jsonl")
V3_OBS_FA = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/audit_stage4/audit_train_v3_observed.fasta")
V3_INFAM_FA = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/audit_stage4/audit_val_infam_observed.fasta")
PROT_FA = ROOT / "tmp/protected_strict_v3plus.fasta"
CAT_OBS_FA = pathlib.Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/audit_posthoc/catinpaint_observed_allchains.fasta")
MMSEQS = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"

OUT = ROOT / "stage4_presplit"
TMP = ROOT / "tmp/stage4_tmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"


def decode_seq(arr: np.ndarray) -> str:
    return "".join(AA_LIST[i] if 0 <= int(i) < 20 else "X" for i in arr)


def run_mmseqs_3mode(q_fa: pathlib.Path, t_fa: pathlib.Path, tag: str, min_id: float) -> set[str]:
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
    t0 = time.monotonic()
    new_rows = []
    for p in (ROOT / "logs/results_new_t1.jsonl", ROOT / "logs/results_new_t2.jsonl"):
        if not p.is_file():
            continue
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("status") != "ok":
                continue
            npz_p = ROOT / r["npz_relpath"]
            if npz_p.is_file():
                new_rows.append(r)

    obs_fa = TMP / "v4_new_observed_chains.fasta"
    n_chains = 0
    with obs_fa.open("w", encoding="utf-8") as fout:
        for r in new_rows:
            z = np.load(ROOT / r["npz_relpath"], allow_pickle=False)
            S = z["S"]
            cl = z["chain_labels"]
            for ch in sorted(set(int(c) for c in cl.tolist())):
                idx = np.where(cl == ch)[0]
                if len(idx) < 30:
                    continue
                fout.write(f">{r['id']}|{ch}\n{decode_seq(S[idx])}\n")
                n_chains += 1
    print(f"Decoded {len(new_rows):,} new NPZs ({n_chains:,} observed chains >=30aa)", flush=True)

    # 3-mode observed-sequence audit on ALL newly built NPZs
    leaked_strict = run_mmseqs_3mode(obs_fa, PROT_FA, "new_obs_vs_strict6", 0.3)
    leaked_infam = run_mmseqs_3mode(obs_fa, V3_INFAM_FA, "new_obs_vs_infam", 0.95)
    leaked_ids = leaked_strict | leaked_infam

    id_to_orig_key = {r["id"]: r["key"] for r in new_rows}
    leaked_orig_keys = {id_to_orig_key[eid] for eid in leaked_ids if eid in id_to_orig_key}
    leaked_by_donor = {
        r["id"] for r in new_rows
        if int(r["tier"]) == 2 and (r.get("donor_key") in leaked_orig_keys or r.get("donor_key") in leaked_ids)
    }
    leaked_all = leaked_ids | leaked_by_donor

    # Cross-check existing V3 observed train vs EnzBench-CatInpaint-v1 (48)
    v3_vs_catinpaint = []
    if CAT_OBS_FA.is_file() and V3_OBS_FA.is_file():
        v3_hits_cat = run_mmseqs_3mode(V3_OBS_FA, CAT_OBS_FA, "v3_obs_vs_catinpaint48", 0.3)
        v3_vs_catinpaint = sorted(v3_hits_cat)

    clean_rows = []
    quarantined = []
    for r in new_rows:
        if r["id"] in leaked_all:
            quarantined.append(r["id"])
        else:
            rc = dict(r)
            rc["key"] = rc["id"]
            clean_rows.append(rc)

    with (OUT / "v4_new_clean_manifest.jsonl").open("w", encoding="utf-8") as fout:
        for r in clean_rows:
            fout.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Compute combined realized stats & T1 rare-family preview
    v3_meta = [json.loads(l) for l in V3_MMAP_META.open(encoding="utf-8") if l.strip()]
    v3_mod = collections.Counter(str(r.get("modality") or "") for r in v3_meta)
    v3_ec = collections.Counter(str(r.get("ec1") or "") for r in v3_meta)

    new_t1_clean = [r for r in clean_rows if int(r["tier"]) == 1]
    new_t2_clean = [r for r in clean_rows if int(r["tier"]) == 2]

    new_mod = collections.Counter(str(r.get("modality") or "") for r in clean_rows)
    new_ec = collections.Counter(str(r.get("ec1") or "") for r in clean_rows)
    v4_mod = v3_mod + new_mod
    v4_ec = v3_ec + new_ec

    # Map existing V3 families into u_c30 clusters
    m_to_c30 = {}
    with (ROOT / "tmp/u_c30_cluster.tsv").open(encoding="utf-8") as f:
        for l in f:
            p = l.strip().split("\t")
            if len(p) >= 2:
                m_to_c30[p[1]] = p[0]
    old_c30s = {m_to_c30[f"OLD_{r['key']}"] for r in v3_meta if f"OLD_{r['key']}" in m_to_c30}

    t1_by_c30 = collections.defaultdict(list)
    for r in new_t1_clean:
        t1_by_c30[r["c30_id"]].append(r)

    all_by_c30 = collections.defaultdict(list)
    for r in clean_rows:
        all_by_c30[r["c30_id"]].append(r)

    brand_new_c30_fams = {cid for cid in t1_by_c30 if cid not in old_c30s}
    all_c30_fams = set(old_c30s) | set(all_by_c30.keys())

    rare_cats = collections.defaultdict(set)
    for cid in brand_new_c30_fams:
        for r in t1_by_c30[cid]:
            if r.get("modality") in ("short_peptide", "covalent", "multi_ligand"):
                rare_cats[r["modality"]].add(cid)
            if str(r.get("ec1")) == "7":
                rare_cats["ec7"].add(cid)
    rare_union = rare_cats["short_peptide"] | rare_cats["covalent"] | rare_cats["multi_ligand"] | rare_cats["ec7"]

    # Build T1 12-family candidate preview (size 1-2 only, rep MUST match the target bucket)
    used_t1_preview = set()
    t1_preview = {}
    for bucket in ("ec7", "covalent", "short_peptide", "multi_ligand"):
        cands = []
        for cid in sorted(rare_cats[bucket]):
            if cid in used_t1_preview:
                continue
            all_in_cid = all_by_c30[cid]
            if len(all_in_cid) > 2:
                continue
            if bucket == "ec7":
                matching_mems = [x for x in t1_by_c30[cid] if str(x.get("ec1")) == "7"]
            else:
                matching_mems = [x for x in t1_by_c30[cid] if x.get("modality") == bucket]
            if not matching_mems:
                continue
            matching_mems.sort(key=lambda x: (-int(x.get("hq_crown", 0)), float(x.get("resolution", 9.99)), x["key"]))
            rep = matching_mems[0]
            cands.append((
                -int(rep.get("hq_crown", 0)),
                float(rep.get("resolution", 9.99)),
                len(all_in_cid),
                cid,
                rep,
            ))
        cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        picked = []
        for _, _, cnt, cid, rep in cands[:3]:
            used_t1_preview.add(cid)
            picked.append({
                "c30_id": cid,
                "family_realized_count": cnt,
                "rep_key": rep["key"],
                "pdb_id": rep["pdb_id"],
                "ec1": rep["ec1"],
                "modality": rep["modality"],
                "ligand_ccd": rep.get("ligand_ccd", ""),
                "hq_crown": int(rep.get("hq_crown", 0)),
                "resolution": float(rep.get("resolution", 9.99)),
            })
        t1_preview[bucket] = picked

    t2_plddt = [float(r["pocket_plddt"]) for r in new_t2_clean if "pocket_plddt" in r]
    t2_rmsd = [float(r["local_rmsd"]) for r in new_t2_clean if "local_rmsd" in r]
    t2_tcs = [float(r["tcs"]) for r in new_t2_clean if "tcs" in r]

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "new_built_before_stage4": len(new_rows),
        "leaked_strict_removed": len(leaked_strict),
        "leaked_infam_removed": len(leaked_infam),
        "leaked_donor_removed": len(leaked_by_donor - leaked_ids),
        "quarantined_total": len(quarantined),
        "v3_existing_vs_catinpaint48_hits_count": len(v3_vs_catinpaint),
        "v3_existing_vs_catinpaint48_hits": v3_vs_catinpaint,
        "realized_clean_presplit": {
            "existing_v3_total": len(v3_meta),
            "new_t1_ok_clean": len(new_t1_clean),
            "new_t2_a_ok_clean": len(new_t2_clean),
            "new_total_clean": len(clean_rows),
            "v4_total_presplit": len(v3_meta) + len(clean_rows),
            "total_c30_families_realized": len(all_c30_fams),
            "brand_new_t1_c30_families": len(brand_new_c30_fams),
        },
        "modalities": {
            "existing_v3": dict(v3_mod),
            "new_v4_clean": dict(new_mod),
            "v4_combined_presplit": dict(v4_mod),
        },
        "ec1": {
            "existing_v3": dict(sorted(v3_ec.items())),
            "new_v4_clean": dict(sorted(new_ec.items())),
            "v4_combined_presplit": dict(sorted(v4_ec.items())),
        },
        "new_t2_a_quality_medians": {
            "count": len(new_t2_clean),
            "pocket_plddt_median": round(statistics.median(t2_plddt), 2) if t2_plddt else None,
            "local_rmsd_median": round(statistics.median(t2_rmsd), 4) if t2_rmsd else None,
            "tcs_median": round(statistics.median(t2_tcs), 4) if t2_tcs else None,
        },
        "realized_brand_new_rare_t1_c30_families": {
            "R_union": len(rare_union),
            "short_peptide": len(rare_cats["short_peptide"]),
            "covalent": len(rare_cats["covalent"]),
            "multi_ligand": len(rare_cats["multi_ligand"]),
            "ec7": len(rare_cats["ec7"]),
        },
        "t1_12_family_candidate_preview": t1_preview,
    }
    (OUT / "v4_presplit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {summary['elapsed_sec']}s | clean={len(clean_rows):,} | total={len(v3_meta)+len(clean_rows):,} | quar={len(quarantined):,}", flush=True)


if __name__ == "__main__":
    main()
