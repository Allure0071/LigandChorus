#!/usr/bin/env python3
"""Stage 1 of Enzyme Dataset V3: Zero-leakage eval splits + unified MMseqs2 two-tier curation.

Locked V3 Curation Criteria (2026-12-03):
- 100% enzymes (EC 1-7), 100% trusted 3D holo ligands (NO apo, NO rigid docking, NO long DNA/RNA, NO ECHO).
- Tier-1 (weight 1.0): V2 51k isolated pool + PLINDER 2026-09 clean holo + CovPDB 2.0 experimental covalent.
- Tier-2 (weight 0.8): EnzymeFill 40% + CovPDB 2.0 AF3 (pLDDT>=80/80) + Swiss-Prot AFDB no-PDB AlphaFill strict.
- Two-tier homology control:
  * >=95% subcluster: max 2 distinct ligands, Tier-1 prioritized over Tier-2.
  * 30% family cap = 10: within each family, Tier-1 distinct 95% + Tier-1 2nd experimental ligand first,
    then distinct <95% Tier-2 paralogs up to 10; plus per-family Tier-2 backup queue for AlphaFill QC dropouts.
- V3 Validation (`val_v3`, 320 Tier-1 experimental crystals):
  * 220 in-family (<95% paralog from >=3-paralog families; >=95% isolated only, ZERO 30%-family loss).
  * 100 small-family (1-3 entries/family preferred) 30%-isolated novel families.
- V3 Structural Test (`test_v3_struct`, strict 30%/80% 3-mode + AlphaFill donor PDB zero-leakage):
  * T1-Anchor: existing sealed 59 post-2025-08 families (preserved untouched).
  * T1-Modal-Post202508: newly mined post-2025-08 novel-history families (multi-ligand, covalent, short-peptide, EC 7, etc.).
  * T1-Holdout-V3: 100 small Tier-1 families (1-3 entries/family preferred), stratified across EC 1-7 x 5 modalities.
- T3/T4 wet-lab benchmark parents are NOT split/isolated in this round (deferred per user instruction).
"""

import argparse
import gzip
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_fasta(path: Path):
    seqs = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as f:
        cid = None
        buf = []
        for line in f:
            if line.startswith(">"):
                if cid is not None:
                    seqs[cid] = "".join(buf)
                cid = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cid is not None:
            seqs[cid] = "".join(buf)
    return seqs


def run_mmseqs_search_3mode(mmseqs_bin: str, query_fa: Path, target_fa: Path, tmp_root: Path, threads: int = 24):
    tmp_root.mkdir(parents=True, exist_ok=True)
    hit_ids = set()
    for cm in (0, 1, 2):
        res_tsv = tmp_root / f"search_cm{cm}.tsv"
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(query_fa), str(target_fa), str(res_tsv), str(tmp_root / f"tmp_cm{cm}"),
                "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", str(cm), "-e", "1e-3",
                "--threads", str(threads), "-v", "0",
            ],
            check=True,
        )
        with res_tsv.open() as f:
            for line in f:
                if line.strip():
                    hit_ids.add(line.split("\t", 1)[0])
    return hit_ids


def parse_gql_meta(meta_dir: Path):
    """Extract release_date, resolution, method, ec1, nonpolymer CCDs from V2 GraphQL dumps."""
    info = {}
    post_pdbs = set()
    for fn in ("gql_pool73k.jsonl", "gql_gap_enzymes.jsonl", "gql_post202508_enzymes.jsonl"):
        fp = meta_dir / fn
        if not fp.exists():
            continue
        with fp.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pid = (r.get("pdb_id") or r.get("rcsb_id") or "").lower()[:4]
                if not pid:
                    continue
                rel = ""
                acc = r.get("rcsb_accession_info") or {}
                if isinstance(acc, dict):
                    rel = str(acc.get("initial_release_date") or "")[:10]
                if not rel:
                    rel = str(r.get("release_date") or "")[:10]
                if fn == "gql_post202508_enzymes.jsonl" or (rel and rel >= "2025-08-01"):
                    post_pdbs.add(pid)
                entry_info = r.get("rcsb_entry_info") or {}
                res_list = entry_info.get("resolution_combined") or []
                res = float(res_list[0]) if res_list and res_list[0] is not None else 9.99
                method = str(entry_info.get("experimental_method") or "")
                ccds = sorted({
                    (ne.get("comp_id") or (ne.get("nonpolymer_comp") or {}).get("chem_comp", {}).get("id") or "").upper()
                    for ne in (r.get("nonpolymer_entities") or [])
                } - {""})
                ec1 = ""
                ec_full = []
                for pe in (r.get("polymer_entities") or []):
                    for ec in (pe.get("rcsb_polymer_entity", {}).get("rcsb_ec_lineage") or []):
                        eid = str(ec.get("id") or "")
                        if eid and eid[0] in "1234567":
                            if not ec1:
                                ec1 = eid[0]
                            if eid.count(".") == 3:
                                ec_full.append(eid)
                if pid not in info or (rel and not info[pid]["release_date"]):
                    info[pid] = {
                        "release_date": rel,
                        "resolution": res,
                        "method": method,
                        "ec1": ec1,
                        "ec_numbers": sorted(set(ec_full)),
                        "ccds": ",".join(ccds[:6]),
                    }
    return info, post_pdbs


def load_pdb_seqres(path: Path):
    pdb_chain_seq = {}
    pdb_longest_seq = {}
    with gzip.open(path, "rt", errors="replace") as f:
        cur_pid = cur_ch = None
        cur_mol = ""
        buf = []

        def flush():
            if cur_pid and cur_mol == "protein" and buf:
                s = "".join(buf).strip()
                if 80 <= len(s) <= 2048:
                    pdb_chain_seq[(cur_pid, cur_ch)] = s
                    if cur_pid not in pdb_longest_seq or len(s) > len(pdb_longest_seq[cur_pid]):
                        pdb_longest_seq[cur_pid] = s

        for line in f:
            if line.startswith(">"):
                flush()
                hdr = line[1:].strip().split()
                id_part = hdr[0]
                cur_pid, cur_ch = id_part.split("_", 1) if "_" in id_part else (id_part[:4], "A")
                cur_pid = cur_pid.lower()
                cur_mol = "protein" if "mol:protein" in line else "other"
                buf = []
            else:
                buf.append(line.strip())
        flush()
    return pdb_chain_seq, pdb_longest_seq


def stratified_pick_families(fam_meta_list, quotas, ec7_min=0, rng_seed=42):
    """Stratified family selection preferring small families, high resolution, and EC 1-7 balance."""
    rng = np.random.default_rng(rng_seed)
    by_mod = defaultdict(list)
    for fm in fam_meta_list:
        by_mod[fm["modality"]].append(fm)

    # Sort each modality bucket: smaller total family size first, then smaller T1 size, then better resolution
    for mod in by_mod:
        # Deterministic jitter tie-breaker within equal size/res buckets
        by_mod[mod].sort(key=lambda x: (x["size_bucket"], x["t1_count"], round(x["resolution"], 1), x["c30_id"]))

    picked = []
    picked_c30 = set()
    ec_counts = Counter()

    # First ensure EC 7 floor across eligible small families
    if ec7_min > 0:
        ec7_pool = [fm for fm in fam_meta_list if fm["ec1"] == "7"]
        ec7_pool.sort(key=lambda x: (x["size_bucket"], x["t1_count"], round(x["resolution"], 1), x["c30_id"]))
        for fm in ec7_pool:
            if len(picked) >= ec7_min:
                break
            mod = fm["modality"]
            if quotas.get(mod, 0) > 0:
                picked.append(fm)
                picked_c30.add(fm["c30_id"])
                quotas[mod] -= 1
                ec_counts["7"] += 1

    # Round-robin across EC 1-7 inside each modality quota
    for mod, q in list(quotas.items()):
        if q <= 0:
            continue
        cands = [fm for fm in by_mod[mod] if fm["c30_id"] not in picked_c30]
        # Group by EC1 for balanced coverage
        by_ec = defaultdict(list)
        for fm in cands:
            by_ec[fm["ec1"]].append(fm)
        taken = 0
        while taken < q:
            progressed = False
            for ec in sorted(by_ec.keys(), key=lambda e: (ec_counts[e], e)):
                if taken >= q:
                    break
                if by_ec[ec]:
                    fm = by_ec[ec].pop(0)
                    picked.append(fm)
                    picked_c30.add(fm["c30_id"])
                    ec_counts[ec] += 1
                    taken += 1
                    progressed = True
            if not progressed:
                break
        quotas[mod] = max(0, q - taken)

    # Top up from any remaining modality if any quota fell short
    rem_need = sum(max(0, v) for v in quotas.values())
    if rem_need > 0:
        leftover = [fm for fm in fam_meta_list if fm["c30_id"] not in picked_c30]
        leftover.sort(key=lambda x: (x["size_bucket"], x["t1_count"], round(x["resolution"], 1), x["c30_id"]))
        for fm in leftover[:rem_need]:
            picked.append(fm)
            picked_c30.add(fm["c30_id"])
    return picked, picked_c30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-root", type=Path, default=Path("/data_raid/lyzhao/enzyme_dataset_v2_20261130"))
    ap.add_argument("--audit-dir", type=Path, default=Path("/data/lyzhao/tmp/v3_audit"))
    ap.add_argument("--out-dir", type=Path, default=Path("/data_raid/lyzhao/enzyme_dataset_v3_stage1"))
    ap.add_argument("--mmseqs", type=str, default="/data_raid/yxhuang/ligandmpnn_data_audit/mmseqs/bin/mmseqs")
    ap.add_argument("--threads", type=int, default=28)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out_dir / "tmp_mmseqs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("=== Stage 1A: Loading V2 metadata, protected sets, PLINDER, CovPDB, and seqres ===", flush=True)
    srv_sets = json.loads((args.v2_root / "meta/server_pdb_sets.json").read_text())
    protected_pdbs = set()
    for k, v in srv_sets.items():
        if isinstance(v, list) and any(x in k.lower() for x in ("general", "50k", "val", "test", "protected")):
            protected_pdbs.update(x.lower()[:4] for x in v)

    anchor59_pdbs = set()
    nt_panel = args.v2_root / "manifests/new_temporal_enzyme_test_panel.jsonl"
    if nt_panel.exists():
        for line in nt_panel.open():
            if line.strip():
                r = json.loads(line)
                pid = str(r.get("pdb_id") or r.get("key") or "")[:4].lower()
                if pid:
                    anchor59_pdbs.add(pid)
                    protected_pdbs.add(pid)
    with (args.v2_root / "mmseqs/novel_post202508_c30_cluster.tsv").open() as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) >= 2:
                protected_pdbs.add(p[1].split("|")[0].split("_")[0].lower()[:4])
    for p50 in (
        Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129/train_general.jsonl"),
        Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129/validation.jsonl"),
        Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129/test_panel.jsonl"),
    ):
        if p50.exists():
            for line in p50.open():
                if line.strip():
                    r = json.loads(line)
                    pid = str(r.get("pdb_id") or r.get("key") or "")[:4].lower()
                    if pid:
                        protected_pdbs.add(pid)
    print(f"Base protected PDBs (50k + val128 + test140 + 66 post202508): {len(protected_pdbs):,} (Anchor59={len(anchor59_pdbs)})", flush=True)

    gql_meta, post202508_pdbs = parse_gql_meta(args.v2_root / "meta")
    print(f"Parsed GQL metadata: {len(gql_meta):,} PDBs (post-2025-08: {len(post202508_pdbs):,})", flush=True)

    # Existing built V2 NPZs (reusable directly on .60!)
    v2_built = {}
    v2_meta_path = args.v2_root / "manifests/train_enzyme_v2_metadata.jsonl"
    if v2_meta_path.exists():
        with v2_meta_path.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pid = str(r.get("pdb_id") or "")[:4].lower()
                    if pid:
                        v2_built[pid] = r
    print(f"Reusable built V2 NPZs: {len(v2_built):,}", flush=True)

    # BioLiP catalytic metal & ligand lookup
    biolip_ligs = defaultdict(set)
    biolip_metals = set()
    METALS = {"ZN", "MG", "MN", "FE", "FE2", "CA", "CU", "CU1", "CO", "3CO", "NI", "3NI", "MO", "W", "V"}
    with gzip.open(args.v2_root / "meta/BioLiP.txt.gz", "rt", errors="replace") as f:
        for line in f:
            p = line.split("\t")
            if len(p) >= 6:
                pid = p[0].strip().lower()[:4]
                lig = p[4].strip().upper()
                if lig and lig not in ("PEPTIDE", "DNA", "RNA"):
                    biolip_ligs[pid].add(lig)
                    if lig in METALS:
                        biolip_metals.add(pid)

    pdb_chain_seq, pdb_longest_seq = load_pdb_seqres(args.audit_dir / "pdb_seqres.txt.gz")
    print(f"Loaded complete pdb_seqres: {len(pdb_longest_seq):,} PDBs", flush=True)

    # Load PLINDER clean holo & CovPDB experimental tables
    plinder = {}
    with gzip.open(args.audit_dir / "plinder_clean_ec_pdbs.tsv.gz", "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            pid = p[0].lower()[:4]
            plinder[pid] = {
                "target_chain": p[1],
                "ec1": p[2],
                "lig_sig": p[3][:80],
                "is_multilig": int(p[4]),
                "is_cov": int(p[5]),
                "is_pep": int(p[6]),
                "pass_val": int(p[7]),
                "n_systems": int(p[8]),
            }

    cov_exp = {}
    with gzip.open(args.audit_dir / "covpdb_exp_ec_pdbs.tsv.gz", "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            pid = p[0].lower()[:4]
            cov_exp[pid] = {"target_chain": p[1], "ec1": p[2], "lig_sig": p[3][:80]}

    def assign_modality(pid: str):
        if pid in cov_exp or (pid in plinder and plinder[pid]["is_cov"] == 1):
            return "covalent"
        if pid in plinder and plinder[pid]["is_pep"] == 1:
            return "short_peptide"
        if pid in plinder and plinder[pid]["is_multilig"] == 1:
            return "multi_ligand"
        if pid in v2_built and v2_built[pid].get("stratum") == "catalytic_metal_only":
            return "catalytic_metal"
        if pid not in plinder and pid in biolip_metals and (biolip_ligs[pid].issubset(METALS)):
            return "catalytic_metal"
        return "organic_small_mol"

    # === Step 1B: Mine T1-Modal-Post202508 (strictly post-2025-08 & 30%-novel vs ALL pre-2025-08 PDB history) ===
    print("\n=== Stage 1B: Mining T1-Modal-Post202508 (strictly post-2025-08 novel families) ===", flush=True)
    post_cands = {}
    for pid in sorted(post202508_pdbs):
        if pid in protected_pdbs:
            continue
        if pid not in plinder and pid not in cov_exp:
            continue
        ch = plinder[pid]["target_chain"] if pid in plinder else cov_exp[pid]["target_chain"]
        seq = pdb_chain_seq.get((pid, ch)) or pdb_longest_seq.get(pid)
        if not seq or not (80 <= len(seq) <= 800):
            continue
        gm = gql_meta.get(pid, {})
        mod = assign_modality(pid)
        ec1 = (plinder[pid]["ec1"] if pid in plinder else cov_exp[pid]["ec1"]) or gm.get("ec1", "")
        if ec1 not in set("1234567"):
            continue
        post_cands[pid] = {
            "id": f"POST_{pid}",
            "pdb_id": pid,
            "target_chain": ch,
            "ec1": ec1,
            "modality": mod,
            "lig_sig": (plinder[pid]["lig_sig"] if pid in plinder else cov_exp[pid]["lig_sig"]),
            "release_date": gm.get("release_date", ""),
            "resolution": gm.get("resolution", 9.99),
            "method": gm.get("method", ""),
            "seq": seq,
        }

    post_fa = tmp_dir / "post_cands.fasta"
    with post_fa.open("w") as f:
        for e in post_cands.values():
            f.write(f">{e['id']}\n{e['seq']}\n")

    # Search against ALL pre-2025-08 PDB history AND protected_eval_all.fasta
    hist_hits = run_mmseqs_search_3mode(
        args.mmseqs, post_fa, args.v2_root / "mmseqs/ref_all_history_pre202508.fasta", tmp_dir / "post_vs_hist", args.threads
    )
    eval_hits_p = run_mmseqs_search_3mode(
        args.mmseqs, post_fa, args.v2_root / "mmseqs/protected_eval_all.fasta", tmp_dir / "post_vs_eval", args.threads
    )
    post_novel = {pid: e for pid, e in post_cands.items() if e["id"] not in hist_hits and e["id"] not in eval_hits_p}
    print(f"Post-2025-08 clean PLINDER/CovPDB cands: {len(post_cands):,} -> 0-hit novel vs ALL history & eval: {len(post_novel):,}", flush=True)

    # Cluster post_novel at 30%/80% and pick 1 best representative per cluster
    t1_modal_post = []
    post_novel_all_pdbs = set(post_novel.keys())
    if post_novel:
        pn_fa = tmp_dir / "post_novel.fasta"
        with pn_fa.open("w") as f:
            for e in post_novel.values():
                f.write(f">{e['id']}\n{e['seq']}\n")
        subprocess.run(
            [
                args.mmseqs, "easy-cluster", str(pn_fa), str(tmp_dir / "pn_c30"), str(tmp_dir / "pn_tmp"),
                "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--threads", str(args.threads), "-v", "0",
            ],
            check=True,
        )
        pn_clusters = defaultdict(list)
        with (tmp_dir / "pn_c30_cluster.tsv").open() as f:
            for line in f:
                p = line.strip().split("\t")
                if len(p) >= 2:
                    pn_clusters[p[0]].append(p[1].replace("POST_", ""))
        mod_prio = {"covalent": 0, "short_peptide": 1, "multi_ligand": 2, "catalytic_metal": 3, "organic_small_mol": 4}
        for rep, pids in sorted(pn_clusters.items()):
            pids.sort(key=lambda pid: (0 if post_novel[pid]["ec1"] == "7" else 1, mod_prio.get(post_novel[pid]["modality"], 9), post_novel[pid]["resolution"], pid))
            best = dict(post_novel[pids[0]])
            best["c30_rep"] = rep
            best["test_subset"] = "T1-Modal-Post202508"
            t1_modal_post.append(best)
    print(f"T1-Modal-Post202508 selected independent 30%-families: {len(t1_modal_post)}", flush=True)
    print("  Modalities:", Counter(x["modality"] for x in t1_modal_post), "EC1:", Counter(x["ec1"] for x in t1_modal_post), flush=True)

    # Update base protected eval set (existing protected_eval_all + all novel post-2025-08 cluster members)
    protected_eval_base_fa = tmp_dir / "protected_eval_base_v3.fasta"
    protected_eval_base_fa.write_text((args.v2_root / "mmseqs/protected_eval_all.fasta").read_text())
    with protected_eval_base_fa.open("a") as f:
        for e in post_novel.values():
            f.write(f">{e['id']}\n{e['seq']}\n")
    protected_pdbs.update(post_novel_all_pdbs)

    # === Step 1C: Assemble unified Tier-1 + Tier-2 candidate universe ===
    print("\n=== Stage 1C: Building unified Tier-1 + Tier-2 candidate universe ===", flush=True)
    v2_seqs = read_fasta(args.v2_root / "mmseqs/train_v2_isolated_enz.fasta")
    entries = {}

    for vid, seq in v2_seqs.items():
        pid = vid.split("|")[0].split("_")[0].lower()[:4]
        if pid in protected_pdbs:
            continue
        gm = gql_meta.get(pid, {})
        vb = v2_built.get(pid)
        ec1 = (plinder[pid]["ec1"] if pid in plinder else "") or (vb["ec1"][0] if vb and vb.get("ec1") else "") or gm.get("ec1", "")
        if ec1 not in set("1234567"):
            continue
        lig_sig = (plinder[pid]["lig_sig"] if pid in plinder else "") or (vb.get("ligand_ccd", "") if vb else "") or gm.get("ccds", "") or ",".join(sorted(biolip_ligs[pid])[:5])
        entries[f"T1_{pid}"] = {
            "id": f"T1_{pid}", "pdb_id": pid, "tier": 1, "sample_weight": 1.0,
            "src": "v2+plinder" if pid in plinder else "v2_51k",
            "has_v2_npz": bool(vb is not None),
            "v2_npz_relpath": vb.get("npz_relpath", "") if vb else "",
            "ec1": ec1, "modality": assign_modality(pid),
            "target_chain": plinder[pid]["target_chain"] if pid in plinder else "",
            "lig_sig": lig_sig, "release_date": gm.get("release_date", ""),
            "resolution": float(vb["resolution"]) if (vb and vb.get("resolution") is not None) else gm.get("resolution", 9.99),
            "seq": seq,
        }

    for pid, pm in plinder.items():
        eid = f"T1_{pid}"
        if pid in protected_pdbs or eid in entries:
            continue
        seq = pdb_chain_seq.get((pid, pm["target_chain"])) or pdb_longest_seq.get(pid)
        if not seq or not (80 <= len(seq) <= 2048):
            continue
        gm = gql_meta.get(pid, {})
        entries[eid] = {
            "id": eid, "pdb_id": pid, "tier": 1, "sample_weight": 1.0,
            "src": "plinder_new", "has_v2_npz": False, "v2_npz_relpath": "",
            "ec1": pm["ec1"], "modality": assign_modality(pid),
            "target_chain": pm["target_chain"], "lig_sig": pm["lig_sig"],
            "release_date": gm.get("release_date", ""), "resolution": gm.get("resolution", 9.99),
            "seq": seq,
        }

    for pid, cm in cov_exp.items():
        eid = f"T1_{pid}"
        if pid in protected_pdbs or eid in entries:
            continue
        seq = pdb_chain_seq.get((pid, cm["target_chain"])) or pdb_longest_seq.get(pid)
        if not seq or not (80 <= len(seq) <= 2048):
            continue
        gm = gql_meta.get(pid, {})
        entries[eid] = {
            "id": eid, "pdb_id": pid, "tier": 1, "sample_weight": 1.0,
            "src": "covpdb_exp", "has_v2_npz": False, "v2_npz_relpath": "",
            "ec1": cm["ec1"], "modality": "covalent",
            "target_chain": cm["target_chain"], "lig_sig": cm["lig_sig"],
            "release_date": gm.get("release_date", ""), "resolution": gm.get("resolution", 9.99),
            "seq": seq,
        }

    n_t1_raw = len(entries)

    # Load Tier-2 confirmed (EF40 + CovPDB AF3) and full Swiss-Prot AFDB no-PDB
    t2_conf_seqs = read_fasta(args.audit_dir / "tier2_confirmed.fasta.gz")
    with gzip.open(args.audit_dir / "tier2_confirmed.tsv.gz", "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            eid, uni, src, ec1, lig_sig, n_ligs = p[0], p[1], p[2], p[3], p[4], int(p[5])
            seq = t2_conf_seqs.get(eid)
            if not seq:
                continue
            entries[eid] = {
                "id": eid, "uniprot": uni, "tier": 2, "sample_weight": 0.8,
                "src": src, "has_v2_npz": False, "ec1": ec1,
                "modality": "covalent" if src == "covpdb_af3" else "alphafill_holo",
                "lig_sig": lig_sig, "resolution": 99.0, "release_date": "", "seq": seq,
            }

    t2_sp_seqs = read_fasta(args.audit_dir / "tier2_swissprot_nopdb.fasta.gz")
    with gzip.open(args.audit_dir / "tier2_swissprot_nopdb.tsv.gz", "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            eid, uni, ec1, length = p[0], p[1], p[2], int(p[3])
            seq = t2_sp_seqs.get(eid)
            if not seq:
                continue
            entries[eid] = {
                "id": eid, "uniprot": uni, "tier": 2, "sample_weight": 0.8,
                "src": "alphafill_sp", "has_v2_npz": False, "ec1": ec1,
                "modality": "alphafill_holo", "lig_sig": "AF_SAME",
                "resolution": 99.0, "release_date": "", "seq": seq,
            }

    print(f"Pre-isolation candidate universe: {len(entries):,} (Tier-1={n_t1_raw:,}, Tier-2={len(entries)-n_t1_raw:,})", flush=True)

    # === Step 1D: Zero-leakage 3-mode MMseqs2 isolation + unified 30% & 95% clustering ===
    print("\n=== Stage 1D: Running MMseqs2 3-mode eval isolation & unified 30%/95% clustering ===", flush=True)
    all_fa = tmp_dir / "all_v3_cands.fasta"
    with all_fa.open("w") as f:
        for e in entries.values():
            f.write(f">{e['id']}\n{e['seq']}\n")

    eval_hits = run_mmseqs_search_3mode(args.mmseqs, all_fa, protected_eval_base_fa, tmp_dir / "all_vs_eval", args.threads)
    iso_ids = [eid for eid in entries if eid not in eval_hits]
    iso_fa = tmp_dir / "iso_v3.fasta"
    with iso_fa.open("w") as f:
        for eid in iso_ids:
            f.write(f">{eid}\n{entries[eid]['seq']}\n")
    print(f"Isolated universe: {len(iso_ids):,} (removed {len(eval_hits):,} eval hits)", flush=True)

    subprocess.run(
        [
            args.mmseqs, "easy-cluster", str(iso_fa), str(tmp_dir / "v3_c30"), str(tmp_dir / "tmp_c30"),
            "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--threads", str(args.threads), "-v", "0",
        ],
        check=True,
    )
    subprocess.run(
        [
            args.mmseqs, "easy-linclust", str(iso_fa), str(tmp_dir / "v3_c95"), str(tmp_dir / "tmp_c95"),
            "--min-seq-id", "0.95", "-c", "0.8", "--cov-mode", "0", "--threads", str(args.threads), "-v", "0",
        ],
        check=True,
    )

    c30 = defaultdict(list)
    with (tmp_dir / "v3_c30_cluster.tsv").open() as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) >= 2:
                c30[p[0]].append(p[1])

    m_to_c95 = {}
    c95_members = defaultdict(list)
    with (tmp_dir / "v3_c95_cluster.tsv").open() as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) >= 2:
                m_to_c95[p[1]] = p[0]
                c95_members[p[0]].append(p[1])

    print(f"Unified clusters: {len(c30):,} 30%-families, {len(c95_members):,} 95%-subclusters", flush=True)

    # === Step 1E: Low-impact stratified split for T1-Holdout-V3 (100), val_v3_novel_fam (100), val_v3_in_family (220) ===
    print("\n=== Stage 1E: Stratified low-impact splits for test_v3_struct and val_v3 ===", flush=True)

    def t1_rep_sort_key(eid):
        e = entries[eid]
        # Prefer clean experimental crystals with 80..800 aa, high resolution, already-built V2 or PLINDER validated
        in_800 = 0 if (80 <= len(e["seq"]) <= 800) else 1
        return (in_800, 0 if e["has_v2_npz"] else 1, e["resolution"], eid)

    # Build Tier-1 family metadata for small-family holdout selection
    t1_fam_metas = []
    for cid, ms in c30.items():
        t1_ms = [m for m in ms if entries[m]["tier"] == 1 and 80 <= len(entries[m]["seq"]) <= 800]
        if not t1_ms:
            continue
        t1_ms.sort(key=t1_rep_sort_key)
        rep = entries[t1_ms[0]]
        tot_n = len(ms)
        t1_n = len(t1_ms)
        # Prefer families with <=3 total entries (bucket 0), then <=6 (bucket 1), else bucket 2
        size_bucket = 0 if tot_n <= 3 else (1 if tot_n <= 6 else 2)
        t1_fam_metas.append({
            "c30_id": cid,
            "rep_id": rep["id"],
            "pdb_id": rep["pdb_id"],
            "modality": rep["modality"],
            "ec1": rep["ec1"],
            "resolution": rep["resolution"],
            "tot_count": tot_n,
            "t1_count": t1_n,
            "size_bucket": size_bucket,
        })

    # 1. Pick 100 small families for T1-Holdout-V3
    holdout_quotas = {"organic_small_mol": 25, "multi_ligand": 20, "catalytic_metal": 20, "covalent": 20, "short_peptide": 15}
    holdout_fams, holdout_c30 = stratified_pick_families(t1_fam_metas, dict(holdout_quotas), ec7_min=10, rng_seed=42)
    print(f"T1-Holdout-V3 selected: {len(holdout_fams)} families (total removed raw entries across T1+T2: {sum(x['tot_count'] for x in holdout_fams):,})", flush=True)
    print("  Modalities:", Counter(x["modality"] for x in holdout_fams), "EC1:", Counter(x["ec1"] for x in holdout_fams), "SizeBuckets:", Counter(x["size_bucket"] for x in holdout_fams), flush=True)

    # 2. Pick 100 small families for val_v3_novel_fam
    rem_fam_metas = [fm for fm in t1_fam_metas if fm["c30_id"] not in holdout_c30]
    val_novel_quotas = {"organic_small_mol": 30, "multi_ligand": 20, "catalytic_metal": 20, "covalent": 15, "short_peptide": 15}
    val_novel_fams, val_novel_c30 = stratified_pick_families(rem_fam_metas, dict(val_novel_quotas), ec7_min=8, rng_seed=43)
    print(f"val_v3_novel_fam selected: {len(val_novel_fams)} families (total removed raw entries: {sum(x['tot_count'] for x in val_novel_fams):,})", flush=True)
    print("  Modalities:", Counter(x["modality"] for x in val_novel_fams), "EC1:", Counter(x["ec1"] for x in val_novel_fams), flush=True)

    excluded_c30 = holdout_c30 | val_novel_c30

    # 3. Pick 220 in-family <95% paralogs for val_v3_in_family (ZERO 30%-family loss!)
    in_fam_cands = []
    for cid, ms in c30.items():
        if cid in excluded_c30:
            continue
        by95 = defaultdict(list)
        for m in ms:
            by95[m_to_c95.get(m, m)].append(m)
        if len(by95) < 3:
            continue
        # Find Tier-1 95%-subclusters that can be pulled while keeping >=2 other 95%-subclusters in train
        t1_subs = []
        for sid, smlist in by95.items():
            t1_only = [m for m in smlist if entries[m]["tier"] == 1 and 80 <= len(entries[m]["seq"]) <= 800]
            if t1_only:
                t1_only.sort(key=t1_rep_sort_key)
                t1_subs.append((len(smlist), t1_only[0], sid))
        if not t1_subs:
            continue
        # Pick the smallest Tier-1 95%-subcluster so minimal PDBs leave training (prefer 1-2 PDBs)
        t1_subs.sort(key=lambda x: (x[0], entries[x[1]]["resolution"], x[1]))
        sub_sz, rep_id, sid = t1_subs[0]
        rep = entries[rep_id]
        in_fam_cands.append({
            "c30_id": cid,
            "c95_id": sid,
            "rep_id": rep_id,
            "pdb_id": rep["pdb_id"],
            "modality": rep["modality"],
            "ec1": rep["ec1"],
            "resolution": rep["resolution"],
            "t1_count": sub_sz,
            "tot_count": sub_sz,
            "size_bucket": 0 if sub_sz <= 2 else 1,
        })

    val_infam_quotas = {"organic_small_mol": 80, "multi_ligand": 45, "catalytic_metal": 40, "covalent": 30, "short_peptide": 25}
    val_infam_picks, _ = stratified_pick_families(in_fam_cands, dict(val_infam_quotas), ec7_min=10, rng_seed=44)
    excluded_c95_for_val = {x["c95_id"] for x in val_infam_picks}
    print(f"val_v3_in_family selected: {len(val_infam_picks)} entries (excluded {len(excluded_c95_for_val)} c95 subclusters, 0 c30 families lost)", flush=True)
    print("  Modalities:", Counter(x["modality"] for x in val_infam_picks), "EC1:", Counter(x["ec1"] for x in val_infam_picks), flush=True)

    # === Step 1F: Assemble train_enzyme_v3 (95%<=2, 30% cap=10, Tier-1 first) + Tier-2 Backup Queue ===
    print("\n=== Stage 1F: Selecting train_enzyme_v3 (95%<=2, 30% cap=10, Tier-1 first) + Tier-2 backups ===", flush=True)
    FAM_CAP = 10
    train_t1 = []
    train_t2_primary = []
    train_t2_backups = []

    kept_per_c30 = []
    t1_per_c30 = []
    sub95_per_c30 = []
    kept_per_c95 = []
    ec_counts = Counter()
    mod_counts = Counter()

    for cid, ms in sorted(c30.items()):
        if cid in excluded_c30:
            continue
        # Remove only the 95%-subclusters assigned to val_v3_in_family
        ms_avail = [m for m in ms if m_to_c95.get(m, m) not in excluded_c95_for_val]
        if not ms_avail:
            continue

        by95 = defaultdict(list)
        for m in ms_avail:
            by95[m_to_c95.get(m, m)].append(m)

        t1_subs = []
        t2_subs = []
        for sid, smlist in by95.items():
            t1_m = [m for m in smlist if entries[m]["tier"] == 1]
            t2_m = [m for m in smlist if entries[m]["tier"] == 2]
            if t1_m:
                t1_m.sort(key=t1_rep_sort_key)
                t1_subs.append((sid, t1_m))
            elif t2_m:
                # Prefer confirmed Tier-2 (EF40 / CovAF3) over raw SP_
                t2_m.sort(key=lambda m: (0 if entries[m]["src"] != "alphafill_sp" else 1, m))
                t2_subs.append((sid, t2_m))

        t1_subs.sort(key=lambda x: (-len(x[1]), entries[x[1][0]]["resolution"], x[0]))
        t2_subs.sort(key=lambda x: (0 if entries[x[1][0]]["src"] != "alphafill_sp" else 1, -len(x[1]), x[0]))

        sel = []
        used95 = defaultdict(int)

        # Pass 1a: 1 Tier-1 per distinct Tier-1 95%-subcluster
        for sid, t1_m in t1_subs:
            if len(sel) >= FAM_CAP:
                break
            sel.append((sid, t1_m[0]))
            used95[sid] += 1

        # Pass 1b: 2nd distinct-ligand Tier-1 per Tier-1 95%-subcluster (Tier-1 priority!)
        for sid, t1_m in t1_subs:
            if len(sel) >= FAM_CAP:
                break
            if len(t1_m) >= 2 and used95[sid] < 2:
                l0 = entries[t1_m[0]]["lig_sig"]
                pick2 = next((m for m in t1_m[1:] if entries[m]["lig_sig"] and entries[m]["lig_sig"] != l0), None)
                if pick2:
                    sel.append((sid, pick2))
                    used95[sid] += 1

        # Pass 2: Remaining slots up to FAM_CAP filled by distinct Tier-2 <95%-subclusters
        t2_used_idx = 0
        sp_slots_used = 0
        for idx, (sid, t2_m) in enumerate(t2_subs):
            if len(sel) >= FAM_CAP:
                break
            chosen = t2_m[0]
            sel.append((sid, chosen))
            used95[sid] += 1
            t2_used_idx = idx + 1
            if entries[chosen]["src"] == "alphafill_sp":
                sp_slots_used += 1

        # Backup queue: extra distinct Tier-2 SP_ <95%-subclusters in the same family for AlphaFill QC replacement
        n_bkp_target = min(sp_slots_used + 2, 6) if sp_slots_used > 0 else 0
        if n_bkp_target > 0:
            bkp_added = 0
            for sid, t2_m in t2_subs[t2_used_idx:]:
                if bkp_added >= n_bkp_target:
                    break
                m = t2_m[0]
                rec = {k: v for k, v in entries[m].items() if k != "seq"}
                rec["c30_id"] = cid
                rec["c95_id"] = sid
                rec["seq_len"] = len(entries[m]["seq"])
                rec["backup_rank"] = bkp_added
                train_t2_backups.append(rec)
                bkp_added += 1

        # Record selected training entries
        n_t1_here = 0
        for sid, m in sel:
            e = entries[m]
            rec = {k: v for k, v in e.items() if k != "seq"}
            rec["c30_id"] = cid
            rec["c95_id"] = sid
            rec["seq_len"] = len(e["seq"])
            ec_counts[e["ec1"]] += 1
            mod_counts[e["modality"]] += 1
            if e["tier"] == 1:
                train_t1.append(rec)
                n_t1_here += 1
            else:
                train_t2_primary.append(rec)

        kept_per_c30.append(len(sel))
        t1_per_c30.append(n_t1_here)
        sub95_per_c30.append(len(used95))
        for cnt in used95.values():
            kept_per_c95.append(cnt)

    # === Step 1G: Write finalized manifests & protected eval files ===
    print("\n=== Stage 1G: Writing finalized V3 manifests and protected eval boundaries ===", flush=True)

    def write_jsonl(path: Path, rows):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    write_jsonl(args.out_dir / "train_v3_tier1_manifest.jsonl", train_t1)
    write_jsonl(args.out_dir / "train_v3_tier2_manifest.jsonl", train_t2_primary)
    write_jsonl(args.out_dir / "train_v3_tier2_backups.jsonl", train_t2_backups)

    # Val V3 manifest
    val_rows = []
    for fm in val_novel_fams:
        e = entries[fm["rep_id"]]
        rec = {k: v for k, v in e.items() if k != "seq"}
        rec["val_subset"] = "val_v3_novel_fam"
        rec["c30_id"] = fm["c30_id"]
        rec["c95_id"] = m_to_c95.get(fm["rep_id"], fm["rep_id"])
        rec["seq_len"] = len(e["seq"])
        val_rows.append(rec)
    for fm in val_infam_picks:
        e = entries[fm["rep_id"]]
        rec = {k: v for k, v in e.items() if k != "seq"}
        rec["val_subset"] = "val_v3_in_family"
        rec["c30_id"] = fm["c30_id"]
        rec["c95_id"] = fm["c95_id"]
        rec["seq_len"] = len(e["seq"])
        val_rows.append(rec)
    write_jsonl(args.out_dir / "val_v3_manifest.jsonl", val_rows)

    # Test V3 manifests (Modal-Post202508 + Holdout-V3; Anchor-59 stays intact in V2 dir)
    modal_rows = [{k: v for k, v in x.items() if k != "seq"} | {"seq_len": len(x["seq"])} for x in t1_modal_post]
    write_jsonl(args.out_dir / "test_v3_modal_post202508_manifest.jsonl", modal_rows)

    holdout_rows = []
    for fm in holdout_fams:
        e = entries[fm["rep_id"]]
        rec = {k: v for k, v in e.items() if k != "seq"}
        rec["test_subset"] = "T1-Holdout-V3"
        rec["c30_id"] = fm["c30_id"]
        rec["c95_id"] = m_to_c95.get(fm["rep_id"], fm["rep_id"])
        rec["seq_len"] = len(e["seq"])
        holdout_rows.append(rec)
    write_jsonl(args.out_dir / "test_v3_holdout_manifest.jsonl", holdout_rows)

    # Write strict protected_eval_v3.fasta & protected_eval_pdbs_v3.json (for AlphaFill donor check & Stage 4 audit)
    prot_fa = args.out_dir / "protected_eval_v3.fasta"
    prot_fa.write_text(protected_eval_base_fa.read_text())
    prot_pdbs_final = set(protected_pdbs)
    with prot_fa.open("a") as f:
        for cid in sorted(holdout_c30 | val_novel_c30):
            tag = "HOLDOUT" if cid in holdout_c30 else "VALNOVEL"
            for m in c30[cid]:
                e = entries[m]
                if e.get("pdb_id"):
                    prot_pdbs_final.add(e["pdb_id"])
                f.write(f">{tag}_{m}\n{e['seq']}\n")
    (args.out_dir / "protected_eval_pdbs_v3.json").write_text(
        json.dumps(sorted(prot_pdbs_final), indent=2)
    )

    def qstats(arr):
        a = np.asarray(arr, dtype=np.float64)
        q1, med, q3, p90 = np.percentile(a, [25, 50, 75, 90])
        return {"n": int(len(a)), "min": float(a.min()), "q1": float(q1), "med": float(med), "q3": float(q3), "p90": float(p90), "mean": round(float(a.mean()), 3), "max": float(a.max())}

    summary = {
        "train_v3_total_selected": len(train_t1) + len(train_t2_primary),
        "train_v3_tier1": len(train_t1),
        "train_v3_tier1_reusable_v2_npz": sum(1 for r in train_t1 if r["has_v2_npz"]),
        "train_v3_tier1_need_download": sum(1 for r in train_t1 if not r["has_v2_npz"]),
        "train_v3_tier2_primary": len(train_t2_primary),
        "train_v3_tier2_by_src": dict(Counter(r["src"] for r in train_t2_primary)),
        "train_v3_tier2_backups": len(train_t2_backups),
        "train_v3_c30_families": len(kept_per_c30),
        "train_v3_c30_entries_stats": qstats(kept_per_c30),
        "train_v3_c30_sub95_stats": qstats(sub95_per_c30),
        "train_v3_c95_entries_stats": qstats(kept_per_c95),
        "train_v3_ec1": dict(sorted(ec_counts.items())),
        "train_v3_modality": dict(sorted(mod_counts.items())),
        "val_v3_total": len(val_rows),
        "val_v3_novel_fam": len(val_novel_fams),
        "val_v3_in_family": len(val_infam_picks),
        "val_v3_modality": dict(Counter(r["modality"] for r in val_rows)),
        "val_v3_ec1": dict(sorted(Counter(r["ec1"] for r in val_rows).items())),
        "test_v3_anchor59": len(anchor59_pdbs),
        "test_v3_modal_post202508": len(modal_rows),
        "test_v3_modal_post202508_modality": dict(Counter(r["modality"] for r in modal_rows)),
        "test_v3_holdout": len(holdout_rows),
        "test_v3_holdout_modality": dict(Counter(r["modality"] for r in holdout_rows)),
        "test_v3_holdout_ec1": dict(sorted(Counter(r["ec1"] for r in holdout_rows).items())),
        "protected_eval_pdbs_count": len(prot_pdbs_final),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== STAGE 1 COMPLETE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
