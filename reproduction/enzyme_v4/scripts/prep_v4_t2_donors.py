#!/usr/bin/env python3
"""Prepare verified zero-leakage Tier-1 observed-sequence donor pool + CIGAR hits for V4 Tier-2 AlphaFill."""
import json
import pathlib
import subprocess
import time

import numpy as np

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
V3_ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
ST1 = ROOT / "stage1"
TMP = ROOT / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
MMSEQS = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"
PROT_FA = TMP / "protected_strict_v3plus.fasta"

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"


def decode_seq(arr: np.ndarray) -> str:
    return "".join(AA_LIST[i] if 0 <= int(i) < 20 else "X" for i in arr)


def main():
    t0 = time.monotonic()
    donor_meta = {}
    donor_fa = TMP / "v4_all_t1_donors_obs.fasta"
    n_chains = 0

    sources = [
        (V3_ROOT, V3_ROOT / "logs/results_train_tier1.jsonl"),
        (ROOT, ROOT / "logs/results_new_t1.jsonl"),
    ]
    with donor_fa.open("w", encoding="utf-8") as fout:
        for base_dir, res_jsonl in sources:
            if not res_jsonl.is_file():
                continue
            for line in res_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") != "ok":
                    continue
                npz_p = base_dir / r["npz_relpath"]
                if not npz_p.is_file():
                    continue
                d_key = str(r["key"])
                r_copy = dict(r)
                r_copy["abs_npz_path"] = str(npz_p)
                donor_meta[d_key] = r_copy

                z = np.load(npz_p, allow_pickle=False)
                S = z["S"]
                cl = z["chain_labels"]
                for ch in sorted(set(int(c) for c in cl.tolist())):
                    idx = np.where(cl == ch)[0]
                    if len(idx) < 50:
                        continue
                    seq = decode_seq(S[idx])
                    fout.write(f">{d_key}|{ch}\n{seq}\n")
                    n_chains += 1

    print(f"Decoded {len(donor_meta):,} Tier-1 donors ({n_chains:,} chains >=50aa) in {time.monotonic()-t0:.1f}s", flush=True)

    # Zero-leakage 3-mode MMseqs2 donor screen against all 6 strict protected sets
    leaked_donors = set()
    for cm in (0, 1, 2):
        tsv = TMP / f"v4_donors_vs_prot_cm{cm}.tsv"
        tdir = TMP / f"tmp_dvp_{cm}"
        subprocess.run(
            [MMSEQS, "easy-search", str(donor_fa), str(PROT_FA), str(tsv), str(tdir),
             "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", str(cm), "-e", "1e-3",
             "--threads", "24", "-v", "0"],
            check=True,
        )
        with tsv.open(encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    leaked_donors.add(l.split("\t", 1)[0].split("|", 1)[0])

    clean_meta = {k: v for k, v in donor_meta.items() if k not in leaked_donors}
    clean_fa = TMP / "v4_all_t1_donors_obs_clean.fasta"
    kept_chains = 0
    with donor_fa.open(encoding="utf-8") as fin, clean_fa.open("w", encoding="utf-8") as fout:
        keep = False
        for l in fin:
            if l.startswith(">"):
                dk = l[1:].strip().split("|", 1)[0]
                keep = dk not in leaked_donors
                if keep:
                    kept_chains += 1
                    fout.write(l)
            elif keep:
                fout.write(l)

    (TMP / "v4_donor_meta.json").write_text(json.dumps(clean_meta, ensure_ascii=False), encoding="utf-8")
    print(f"Leaked donors removed: {len(leaked_donors)}; clean donors={len(clean_meta):,} ({kept_chains:,} chains)", flush=True)

    # Read A-grade sequences from uniprot_a_grade_nopdb.tsv.gz for primary + backups
    import csv, gzip
    need_rows = []
    for p in (ST1 / "v4_new_tier2_a_manifest.jsonl", ST1 / "v4_new_tier2_a_backups.jsonl"):
        if p.is_file():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    need_rows.append(json.loads(l))
    need_unis = {r["uniprot"]: r["id"] for r in need_rows}

    q_fa = TMP / "v4_t2_queries.fasta"
    with gzip.open(ROOT / "meta/uniprot_a_grade_nopdb.tsv.gz", "rt", encoding="utf-8", errors="replace") as f, q_fa.open("w", encoding="utf-8") as fout:
        for row in csv.DictReader(f, delimiter="\t"):
            acc = str(row.get("Entry") or "").strip().upper()
            if acc in need_unis:
                seq = str(row.get("Sequence") or "").strip()
                fout.write(f">{need_unis[acc]}\n{seq}\n")

    hits_tsv = TMP / "v4_t2_donor_hits.tsv"
    subprocess.run(
        [MMSEQS, "easy-search", str(q_fa), str(clean_fa), str(hits_tsv), str(TMP / "tmp_v4_donor"),
         "--min-seq-id", "0.25", "-c", "0.4", "--cov-mode", "1", "-e", "1e-2",
         "--threads", "24", "-v", "0",
         "--format-output", "query,target,fident,alnlen,qstart,qend,tstart,tend,cigar,evalue,bits"],
        check=True,
    )

    hits_gz = TMP / "v4_t2_donor_hits.tsv.gz"
    hit_qs = set()
    with hits_tsv.open("rb") as fin, gzip.open(hits_gz, "wb", compresslevel=3) as fout:
        for line in fin:
            fout.write(line)
            if line.strip():
                hit_qs.add(line.decode("utf-8", errors="replace").split("\t", 1)[0])
    hits_tsv.unlink(missing_ok=True)

    prim_ids = {json.loads(l)["id"]: json.loads(l)["uniprot"] for l in (ST1 / "v4_new_tier2_a_manifest.jsonl").open(encoding="utf-8") if l.strip()}
    bkp_ids = {json.loads(l)["id"]: json.loads(l)["uniprot"] for l in (ST1 / "v4_new_tier2_a_backups.jsonl").open(encoding="utf-8") if l.strip()}
    hit_prim = [u for eid, u in prim_ids.items() if eid in hit_qs]
    hit_bkp = [u for eid, u in bkp_ids.items() if eid in hit_qs]
    all_hit_unis = sorted(set(hit_prim) | set(hit_bkp))
    (TMP / "v4_t2_afdb_needed_uniprots.txt").write_text("\n".join(all_hit_unis) + "\n", encoding="utf-8")
    print(f"Donor-matched queries: primary={len(hit_prim):,}/{len(prim_ids):,}, backups={len(hit_bkp):,}/{len(bkp_ids):,}, unique UniProts to fetch={len(all_hit_unis):,}", flush=True)


if __name__ == "__main__":
    main()
