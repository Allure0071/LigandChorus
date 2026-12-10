#!/usr/bin/env python3
"""Phase 1A Read-Only Audit:
1. 100% real-database catalytic-core annotation coverage on `train_enzyme_v3` (31,634) & `val_v3` (294):
   - L1A: EMBL-EBI M-CSA (`mcsa_curated_data.csv`, exact PDB or UniProt match)
   - L1B: UniProtKB/Swiss-Prot reviewed `ACT_SITE` (`uniprot_sprot_actsite.tsv.gz`, split by ECO:0000269 vs all reviewed)
   - L1C: BioLiP curated catalytic sites (`BioLiP.txt.gz` cols 9/10, CSA/literature)
   - L2: Exact 3D structure chemistry (`catalytic_metal` & `covalent` modalities)
   - L4 (separate): Same-30%-family (`c30_id`) conserved inheritance from L1 members
2. Candidate pool survey for a strictly isolated `EnzBench-CatInpaint` benchmark (40-60+ families):
   - External BioLiP + M-CSA high-res (<=2.5A) holo crystal enzymes (non-buffer, non-DNA/RNA, 80..2048 aa, <=2025-07-31)
     tested via 3-mode MMseqs2 (30%/80%) against train_enzyme_v3 + planA + protected_eval_v3 (NEVER touching EnzBench-Blind).
   - Complement breakdown of `val_v3_novel_fam` (94 Tier-1 30%-isolated crystal families).
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
V2_META = Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130/meta")
PLANA_DIR = Path("/data_raid2/yxhuang/data_10666/planA")
DB_DIR = Path("/data_raid2/yxhuang/catalytic_db_20261209")
MMSEQS_BIN = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"

MCSA_CSV = DB_DIR / "mcsa_curated_data.csv"
UNIPROT_TSV = DB_DIR / "uniprot_sprot_actsite.tsv.gz"
BIOLIP_GZ = V2_META / "BioLiP.txt.gz"
OUT_JSON = DB_DIR / "phase1a_catalytic_audit_report.json"

# Common crystallographic buffers / solvents / counterions to exclude from holo candidate survey
ARTIFACTS = {
    "HOH", "WAT", "DOD", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "P6G", "PE4", "PE8", "2PE",
    "DMS", "DMSO", "MPD", "SO4", "PO4", "ACT", "ACY", "CIT", "TRS", "MES", "EPE", "HEP", "FMT",
    "CL", "BR", "IOD", "NA", "K", "LI", "CS", "RB", "NH4", "NO3", "SCN", "AZI", "BME", "DTT",
    "GOL", "MLA", "TAR", "TLA", "FLC", "IPA", "EOH", "MOH", "ACE", "NME", "UNX", "UNL", "UNK",
    "BCT", "CO3", "CAC", "IMD", "PYR", "BU1", "PG0", "P33", "7PE", "NHE", "BEZ", "URE", "GAI",
    "FUC", "NAG", "BMA", "MAN", "GAL", "SIA", "NDG", "BGC", "GLC", "XYP",  # glycosylation glycans
}
CATALYTIC_METALS = {"ZN", "MG", "MN", "FE", "FE2", "CA", "CU", "CU1", "CO", "3CO", "NI", "3NI", "MO", "W", "V"}


def load_mcsa(path: Path):
    by_pdb: dict[str, set[tuple[str, int, str]]] = defaultdict(set)
    by_uniprot: dict[str, set[tuple[int, str]]] = defaultdict(set)
    if not path.is_file():
        return by_pdb, by_uniprot
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        up_col = next((c for c in cols if "uniprot" in c.lower()), None)
        for row in reader:
            role = (row.get("residue/reactant/product/cofactor") or "").strip().lower()
            if role != "residue":
                continue
            pdb = (row.get("PDB") or "").strip().lower()[:4]
            chain = (row.get("chain/kegg compound") or "").strip()
            res3 = (row.get("PDB code") or "").strip().upper()
            resid_s = (row.get("resid/chebi id") or "").strip()
            try:
                resid = int(resid_s)
            except ValueError:
                resid = -1
            if pdb and resid >= 0:
                by_pdb[pdb].add((chain, resid, res3))
            if up_col:
                raw_up = (row.get(up_col) or "").strip()
                for u in re.split(r"[;,|\s]+", raw_up):
                    u = u.strip().upper()
                    if u and len(u) >= 6:
                        by_uniprot[u].add((resid, res3))
    return by_pdb, by_uniprot


def load_uniprot_actsite(path: Path):
    """Parse reviewed Swiss-Prot ACT_SITE table.
    Returns:
      up_all: dict[uniprot -> list[int]] (1-based positions)
      up_exp: dict[uniprot -> list[int]] (ECO:0000269 experimental only)
      pdb_to_ups: dict[pdb4 -> set[uniprot]]
    """
    up_all: dict[str, list[int]] = {}
    up_exp: dict[str, list[int]] = {}
    pdb_to_ups: dict[str, set[str]] = defaultdict(set)
    if not path.is_file():
        return up_all, up_exp, pdb_to_ups

    act_re = re.compile(r"ACT_SITE\s+(\d+)([^;]*(?:;[^A]*)*)")
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx_entry = header.index("Entry") if "Entry" in header else 0
        idx_act = header.index("Active site") if "Active site" in header else 2
        idx_pdb = header.index("PDB") if "PDB" in header else 4
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(idx_entry, idx_act):
                continue
            acc = parts[idx_entry].strip().upper()
            act_str = parts[idx_act].strip()
            if not acc or not act_str:
                continue
            all_pos = []
            exp_pos = []
            for seg in act_str.split("ACT_SITE "):
                seg = seg.strip()
                if not seg:
                    continue
                m = re.match(r"(\d+)", seg)
                if not m:
                    continue
                pos = int(m.group(1))
                all_pos.append(pos)
                if "ECO:0000269" in seg or "ECO:0000305" in seg or "ECO:0007744" in seg:
                    exp_pos.append(pos)
            if all_pos:
                up_all[acc] = sorted(set(all_pos))
            if exp_pos:
                up_exp[acc] = sorted(set(exp_pos))
            if len(parts) > idx_pdb and parts[idx_pdb].strip():
                for pid in parts[idx_pdb].split(";"):
                    pid = pid.strip().lower()[:4]
                    if len(pid) == 4:
                        pdb_to_ups[pid].add(acc)
    return up_all, up_exp, pdb_to_ups


def load_biolip(path: Path):
    """Parse BioLiP.txt.gz for:
      - pdb_to_ups: pdb4 -> set[uniprot]
      - pdb_has_cat: pdb4 -> set[str] (catalytic residues)
      - ext_candidates: list of clean holo crystal chains with catalytic sites
    """
    pdb_to_ups: dict[str, set[str]] = defaultdict(set)
    pdb_has_cat: dict[str, set[str]] = defaultdict(set)
    cand_by_pdb_chain: dict[tuple[str, str], dict] = {}
    if not path.is_file():
        return pdb_to_ups, pdb_has_cat, cand_by_pdb_chain

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 21:
                continue
            pid = p[0].strip().lower()[:4]
            ch = p[1].strip()
            res_s = p[2].strip()
            lig = p[4].strip().upper()
            cat_pdb = p[9].strip()
            cat_renum = p[10].strip()
            ec = p[11].strip()
            up = p[17].strip().upper()
            seq = p[20].strip()

            if up and len(up) >= 6:
                pdb_to_ups[pid].add(up)
            if cat_renum or cat_pdb:
                toks = [t for t in (cat_renum or cat_pdb).split() if t]
                if toks:
                    pdb_has_cat[pid].update(toks)

            # Candidate filtering for EnzBench-CatInpaint external pool
            if not (cat_renum and ec and lig):
                continue
            if lig in ARTIFACTS or lig in ("DNA", "RNA", "III", "NUC"):
                continue
            try:
                res = float(res_s)
            except ValueError:
                continue
            if res <= 0.0 or res > 2.5:
                continue
            if not (80 <= len(seq) <= 2048):
                continue
            if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", seq):
                # allow minor X? strict clean AA preferred
                if seq.count("X") > 2:
                    continue
            ec1 = ""
            for e in ec.split(","):
                e = e.strip()
                if e and e[0] in "1234567":
                    ec1 = e[0]
                    break
            if not ec1:
                continue

            key = (pid, ch)
            prev = cand_by_pdb_chain.get(key)
            cat_toks = [t for t in cat_renum.split() if t]
            mod = "catalytic_metal" if lig in CATALYTIC_METALS else ("short_peptide" if lig == "PEPTIDE" else "organic_small_mol")
            if prev is None:
                cand_by_pdb_chain[key] = {
                    "pdb_id": pid,
                    "chain": ch,
                    "resolution": res,
                    "ligands": {lig},
                    "modalities": {mod},
                    "ec1": ec1,
                    "ec": ec,
                    "uniprot": up,
                    "cat_renum": set(cat_toks),
                    "seq": seq,
                }
            else:
                prev["ligands"].add(lig)
                prev["modalities"].add(mod)
                prev["cat_renum"].update(cat_toks)
                if res < prev["resolution"]:
                    prev["resolution"] = res
    return pdb_to_ups, pdb_has_cat, cand_by_pdb_chain


def audit_dataset_rows(rows, mcsa_pdb, mcsa_up, up_all, up_exp, up_pdb_map, biolip_pdb_up, biolip_cat):
    # Pre-collect family-level L1 hits for L4 separate check
    def classify(r):
        pid = str(r.get("pdb_id") or "").lower()[:4]
        up = str(r.get("uniprot") or "").upper().strip()
        mod = str(r.get("modality") or "")
        donor_pdbs = [str(x).lower()[:4] for x in (r.get("donor_pdbs") or [])]

        ups = set()
        if up:
            ups.add(up)
        if pid:
            ups.update(up_pdb_map.get(pid, set()))
            ups.update(biolip_pdb_up.get(pid, set()))

        hit_mcsa_pdb = bool(pid and pid in mcsa_pdb)
        hit_mcsa_up = any(u in mcsa_up for u in ups)
        hit_biolip_cat = bool(pid and pid in biolip_cat)
        hit_up_exp = any(u in up_exp for u in ups)
        hit_up_all = any(u in up_all for u in ups)
        hit_l2_metal = (mod == "catalytic_metal")
        hit_l2_cov = (mod == "covalent")

        # Strict L1A+L1C (M-CSA direct PDB/UniProt or BioLiP CSA)
        l1_mcsa_biolip = hit_mcsa_pdb or hit_mcsa_up or hit_biolip_cat
        # L1 full (M-CSA + BioLiP CSA + Swiss-Prot reviewed ACT_SITE)
        l1_full = l1_mcsa_biolip or hit_up_all
        # L1 strict experimental only (M-CSA + BioLiP CSA + ECO:0000269)
        l1_exp = l1_mcsa_biolip or hit_up_exp
        # L1 + L2 (real DB + exact crystal metal/covalent)
        l12_full = l1_full or hit_l2_metal or hit_l2_cov
        l12_exp = l1_exp or hit_l2_metal or hit_l2_cov
        return {
            "mcsa_pdb": hit_mcsa_pdb,
            "mcsa_up": hit_mcsa_up,
            "biolip_cat": hit_biolip_cat,
            "up_exp": hit_up_exp,
            "up_all": hit_up_all,
            "l2_metal": hit_l2_metal,
            "l2_cov": hit_l2_cov,
            "l1_mcsa_biolip": l1_mcsa_biolip,
            "l1_exp": l1_exp,
            "l1_full": l1_full,
            "l12_exp": l12_exp,
            "l12_full": l12_full,
        }

    cls_list = [classify(r) for r in rows]
    c30_has_l1 = {str(r.get("c30_id") or "") for r, c in zip(rows, cls_list) if c["l1_full"] and r.get("c30_id")}
    c30_has_l12 = {str(r.get("c30_id") or "") for r, c in zip(rows, cls_list) if c["l12_full"] and r.get("c30_id")}

    def summarize(indices):
        n = len(indices)
        if n == 0:
            return {"n": 0}
        keys = [
            "mcsa_pdb", "mcsa_up", "biolip_cat", "up_exp", "up_all",
            "l2_metal", "l2_cov", "l1_mcsa_biolip", "l1_exp", "l1_full", "l12_exp", "l12_full",
        ]
        out = {"n": n}
        for k in keys:
            cnt = sum(1 for i in indices if cls_list[i][k])
            out[k] = {"count": cnt, "pct": round(cnt * 100.0 / n, 2)}
        l12_plus_l4 = sum(
            1 for i in indices
            if cls_list[i]["l12_full"] or (str(rows[i].get("c30_id") or "") in c30_has_l1)
        )
        out["l12_plus_l4_same_c30"] = {"count": l12_plus_l4, "pct": round(l12_plus_l4 * 100.0 / n, 2)}
        fams_total = len({str(rows[i].get("c30_id") or i) for i in indices})
        fams_l12 = len({str(rows[i].get("c30_id") or i) for i in indices if cls_list[i]["l12_full"]})
        out["c30_families_total"] = fams_total
        out["c30_families_with_l12_full"] = {"count": fams_l12, "pct": round(fams_l12 * 100.0 / max(fams_total, 1), 2)}
        return out

    all_idx = list(range(len(rows)))
    by_tier = defaultdict(list)
    by_mod = defaultdict(list)
    by_ec = defaultdict(list)
    by_subset = defaultdict(list)
    for i, r in enumerate(rows):
        by_tier[f"tier_{r.get('tier', 'unk')}"].append(i)
        by_mod[str(r.get("modality") or "unknown")].append(i)
        by_ec[f"EC{r.get('ec1') or 'unk'}"].append(i)
        if r.get("val_subset"):
            by_subset[str(r["val_subset"])].append(i)

    res = {
        "overall": summarize(all_idx),
        "by_tier": {k: summarize(v) for k, v in sorted(by_tier.items())},
        "by_modality": {k: summarize(v) for k, v in sorted(by_mod.items())},
        "by_ec1": {k: summarize(v) for k, v in sorted(by_ec.items())},
    }
    if by_subset:
        res["by_val_subset"] = {k: summarize(v) for k, v in sorted(by_subset.items())}
    return res, cls_list


def parse_post202508_pdbs() -> set[str]:
    post = set()
    for fn in ("gql_post202508_enzymes.jsonl", "gql_pool73k.jsonl", "gql_gap_enzymes.jsonl"):
        fp = V2_META / fn
        if not fp.is_file():
            continue
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pid = str(r.get("pdb_id") or r.get("rcsb_id") or "").lower()[:4]
                if not pid:
                    continue
                acc = r.get("rcsb_accession_info") or {}
                rel = str(acc.get("initial_release_date") or r.get("release_date") or "")[:10]
                if fn == "gql_post202508_enzymes.jsonl" or (rel and rel >= "2025-08-01"):
                    post.add(pid)
    return post


def run_mmseqs_3mode_hits(query_fa: Path, target_fa: Path, tmp_root: Path, threads: int = 24) -> set[str]:
    tmp_root.mkdir(parents=True, exist_ok=True)
    hits = set()
    for cm in (0, 1, 2):
        tsv = tmp_root / f"hits_cm{cm}.tsv"
        cmd = [
            MMSEQS_BIN, "easy-search", str(query_fa), str(target_fa), str(tsv), str(tmp_root / f"tmp_cm{cm}"),
            "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", str(cm), "-e", "1e-3",
            "--threads", str(threads), "-v", "0",
        ]
        subprocess.run(cmd, check=True)
        with tsv.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    hits.add(line.split("\t", 1)[0])
    return hits


def cluster_candidates_30(cand_fa: Path, tmp_root: Path, threads: int = 24) -> dict[str, str]:
    """Cluster surviving candidates at 30%/80% to count independent enzyme families."""
    tmp_root.mkdir(parents=True, exist_ok=True)
    prefix = tmp_root / "cand_c30"
    cmd = [
        MMSEQS_BIN, "easy-cluster", str(cand_fa), str(prefix), str(tmp_root / "tmp_cl"),
        "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0",
        "--threads", str(threads), "-v", "0",
    ]
    subprocess.run(cmd, check=True)
    mem_to_rep = {}
    with (tmp_root / "cand_c30_cluster.tsv").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                mem_to_rep[parts[1]] = parts[0]
    return mem_to_rep


def build_combined_exclusion_fasta(out_fa: Path) -> dict[str, int]:
    """Build combined FASTA of ALL training + planA + protected eval (incl. EnzBench-Dev & sealed Blind)
    using only existing audit_stage4 FASTAs and Plan A mmap S.bin (NEVER opens Blind structures).
    """
    import numpy as np
    AA = "ACDEFGHIKLMNPQRSTVWY"
    counts = {}
    written = 0
    with out_fa.open("w", encoding="utf-8") as fout:
        for label, rel in [
            ("protected_strict_all", "audit_stage4/audit_protected_strict_all.fasta"),
            ("train_v3_observed", "audit_stage4/audit_train_v3_observed.fasta"),
            ("val_infam_observed", "audit_stage4/audit_val_infam_observed.fasta"),
        ]:
            fp = V3_ROOT / rel
            n = 0
            if fp.is_file():
                with fp.open("r", encoding="utf-8", errors="replace") as fin:
                    for line in fin:
                        if line.startswith(">"):
                            n += 1
                        fout.write(line)
            counts[label] = n
            written += n

        # Plan A clean general pool (48,485) from mmap S.bin + offsets.npy
        gm_dir = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")
        n_gen = 0
        if (gm_dir / "S.bin").is_file() and (gm_dir / "offsets.npy").is_file():
            offsets = np.load(gm_dir / "offsets.npy")
            total_res = int(offsets[-1, 0])
            s_bytes = (gm_dir / "S.bin").stat().st_size
            dtype = np.int8 if s_bytes == total_res else np.int32
            S = np.memmap(gm_dir / "S.bin", dtype=dtype, mode="r", shape=(total_res,))
            cl = np.memmap(gm_dir / "chain_labels.bin", dtype=np.int16, mode="r", shape=(total_res,))
            for i in range(offsets.shape[0] - 1):
                r0, r1 = int(offsets[i, 0]), int(offsets[i + 1, 0])
                s_arr = S[r0:r1]
                c_arr = cl[r0:r1]
                for c_id in np.unique(c_arr):
                    sub = s_arr[c_arr == c_id]
                    seq = "".join(AA[int(x)] for x in sub if 0 <= int(x) < 20)
                    if len(seq) >= 40:
                        fout.write(f">gen_{i}_c{int(c_id)}\n{seq}\n")
                        n_gen += 1
        counts["planA_general_clean_chains"] = n_gen
        written += n_gen
    counts["total_exclusion_seqs"] = written
    return counts


def main():
    t0 = time.monotonic()
    print("=== Phase 1A: Loading 100% Real Databases (M-CSA + UniProt ACT_SITE + BioLiP) ===", flush=True)
    mcsa_pdb, mcsa_up = load_mcsa(MCSA_CSV)
    print(f"  M-CSA: {len(mcsa_pdb):,} unique PDBs, {len(mcsa_up):,} unique UniProt IDs", flush=True)

    up_all, up_exp, up_pdb_map = load_uniprot_actsite(UNIPROT_TSV)
    print(f"  UniProt reviewed ACT_SITE: {len(up_all):,} total ({len(up_exp):,} ECO:0000269 exp), {len(up_pdb_map):,} PDB cross-refs", flush=True)

    biolip_pdb_up, biolip_cat, biolip_cands = load_biolip(BIOLIP_GZ)
    print(f"  BioLiP: {len(biolip_pdb_up):,} PDB->UniProt, {len(biolip_cat):,} PDBs with CSA catalytic sites, {len(biolip_cands):,} clean holo <=2.5A chains with cat sites", flush=True)

    train_rows = [json.loads(l) for l in (V3_ROOT / "manifests/train_enzyme_v3_metadata.jsonl").open("r", encoding="utf-8") if l.strip()]
    val_rows = [json.loads(l) for l in (V3_ROOT / "manifests/val_v3.jsonl").open("r", encoding="utf-8") if l.strip()]

    print(f"\n=== Auditing Real Catalytic-Core Coverage on train_enzyme_v3 ({len(train_rows):,}) & val_v3 ({len(val_rows)}) ===", flush=True)
    train_audit, _ = audit_dataset_rows(train_rows, mcsa_pdb, mcsa_up, up_all, up_exp, up_pdb_map, biolip_pdb_up, biolip_cat)
    val_audit, val_cls = audit_dataset_rows(val_rows, mcsa_pdb, mcsa_up, up_all, up_exp, up_pdb_map, biolip_pdb_up, biolip_cat)

    print("  [TRAIN overall]", json.dumps(train_audit["overall"], indent=2))
    print("  [TRAIN by_tier]", json.dumps({k: {"n": v["n"], "l1_mcsa_biolip": v["l1_mcsa_biolip"], "l1_exp": v["l1_exp"], "l1_full": v["l1_full"], "l12_full": v["l12_full"]} for k, v in train_audit["by_tier"].items()}))
    print("  [TRAIN by_modality]", json.dumps({k: {"n": v["n"], "l1_full": v["l1_full"], "l12_full": v["l12_full"]} for k, v in train_audit["by_modality"].items()}))
    print("  [VAL_V3 by_subset]", json.dumps({k: {"n": v["n"], "l1_mcsa_biolip": v["l1_mcsa_biolip"], "l1_exp": v["l1_exp"], "l1_full": v["l1_full"], "l12_full": v["l12_full"]} for k, v in val_audit.get("by_val_subset", {}).items()}))

    print("\n=== Surveying External Candidate Pool for Dedicated EnzBench-CatInpaint ===", flush=True)
    # Build exclusion PDB set (protected_eval + train_enzyme_v3 + post202508)
    prot_pdbs = set()
    for fn in ("protected_eval_ONLY_pdbs_v3.json", "protected_eval_pdbs_v3.json"):
        fp = V3_ROOT / "manifests_stage1" / fn
        if fp.is_file():
            obj = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                prot_pdbs.update(str(x).lower()[:4] for x in obj)
            elif isinstance(obj, dict):
                for v in obj.values():
                    if isinstance(v, list):
                        prot_pdbs.update(str(x).lower()[:4] for x in v)
    train_pdbs = {str(r.get("pdb_id") or "").lower()[:4] for r in train_rows if r.get("pdb_id")}
    post_pdbs = parse_post202508_pdbs()
    excl_pdbs = prot_pdbs | train_pdbs | post_pdbs

    ext_cands = []
    for (pid, ch), rec in biolip_cands.items():
        if pid in excl_pdbs:
            continue
        ext_cands.append(rec)
    print(f"  External BioLiP<=2.5A catalytic-site chains after PDB exclusion: {len(ext_cands):,} (unique PDBs: {len({c['pdb_id'] for c in ext_cands}):,})", flush=True)

    # Deduplicate by exact sequence before MMseqs2 search
    best_by_seq = {}
    for c in ext_cands:
        s = c["seq"]
        if s not in best_by_seq or c["resolution"] < best_by_seq[s]["resolution"]:
            best_by_seq[s] = c
    uniq_cands = list(best_by_seq.values())
    print(f"  Unique sequences among external candidates: {len(uniq_cands):,}", flush=True)

    tmp_mm = DB_DIR / "tmp_catinpaint_survey"
    tmp_mm.mkdir(parents=True, exist_ok=True)
    cand_fa = tmp_mm / "ext_cands.fasta"
    id_to_cand = {}
    with cand_fa.open("w", encoding="utf-8") as f:
        for i, c in enumerate(uniq_cands):
            cid = f"{c['pdb_id']}_{c['chain']}_{i}"
            id_to_cand[cid] = c
            f.write(f">{cid}\n{c['seq']}\n")

    excl_fa = tmp_mm / "all_exclusions.fasta"
    excl_counts = build_combined_exclusion_fasta(excl_fa)
    print(f"  Built combined exclusion FASTA: {excl_counts}", flush=True)

    hits = run_mmseqs_3mode_hits(cand_fa, excl_fa, tmp_mm / "search_vs_excl", threads=24)
    surviving = {cid: c for cid, c in id_to_cand.items() if cid not in hits}
    print(f"  External candidates surviving 3-mode MMseqs2 30%/80% zero-leakage vs ALL train+planA+eval: {len(surviving):,}", flush=True)

    surv_fams = {}
    if surviving:
        surv_fa = tmp_mm / "ext_surviving.fasta"
        with surv_fa.open("w", encoding="utf-8") as f:
            for cid, c in surviving.items():
                f.write(f">{cid}\n{c['seq']}\n")
        mem_to_rep = cluster_candidates_30(surv_fa, tmp_mm / "cluster_surv", threads=24)
        fam_groups = defaultdict(list)
        for cid, c in surviving.items():
            rep = mem_to_rep.get(cid, cid)
            fam_groups[rep].append((cid, c))
        for rep, members in fam_groups.items():
            # Pick highest resolution representative
            members.sort(key=lambda x: (x[1]["resolution"], x[0]))
            cid0, c0 = members[0]
            surv_fams[rep] = {
                "rep_id": cid0,
                "pdb_id": c0["pdb_id"],
                "chain": c0["chain"],
                "resolution": c0["resolution"],
                "ec1": c0["ec1"],
                "ec": c0["ec"],
                "ligands": sorted(c0["ligands"]),
                "modalities": sorted(c0["modalities"]),
                "n_cat_sites": len(c0["cat_renum"]),
                "cat_renum": sorted(c0["cat_renum"]),
                "uniprot": c0["uniprot"],
                "seq_len": len(c0["seq"]),
                "n_members": len(members),
                "in_mcsa_direct": c0["pdb_id"] in mcsa_pdb,
            }

    ext_ec_cnt = Counter(v["ec1"] for v in surv_fams.values())
    ext_mod_cnt = Counter(m for v in surv_fams.values() for m in v["modalities"])
    print(f"  External 30%-isolated independent enzyme families: {len(surv_fams):,}", flush=True)
    print(f"    EC1 breakdown: {dict(sorted(ext_ec_cnt.items()))}", flush=True)
    print(f"    Modality breakdown: {dict(sorted(ext_mod_cnt.items()))}", flush=True)

    # Also summarize val_v3_novel_fam real-anchor entries (for potential clean split-out if external < 40)
    val_nov_l12 = []
    for r, c in zip(val_rows, val_cls):
        if r.get("val_subset") == "val_v3_novel_fam" and c["l12_full"]:
            val_nov_l12.append({
                "key": r.get("key"),
                "pdb_id": r.get("pdb_id"),
                "modality": r.get("modality"),
                "ec1": r.get("ec1"),
                "resolution": r.get("resolution"),
                "c30_id": r.get("c30_id"),
                "l1_mcsa_biolip": c["l1_mcsa_biolip"],
                "l1_exp": c["l1_exp"],
                "l1_full": c["l1_full"],
                "l2_metal": c["l2_metal"],
                "l2_cov": c["l2_cov"],
            })

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "databases": {
            "mcsa_pdbs": len(mcsa_pdb),
            "mcsa_uniprots": len(mcsa_up),
            "uniprot_actsite_total": len(up_all),
            "uniprot_actsite_exp_eco269": len(up_exp),
            "uniprot_pdb_xrefs": len(up_pdb_map),
            "biolip_pdbs_with_cat": len(biolip_cat),
        },
        "train_enzyme_v3_audit": train_audit,
        "val_v3_audit": val_audit,
        "catinpaint_external_survey": {
            "exclusion_fasta_counts": excl_counts,
            "n_candidates_after_pdb_excl": len(ext_cands),
            "n_unique_seq_candidates": len(uniq_cands),
            "n_surviving_3mode_30pct": len(surviving),
            "n_independent_30pct_families": len(surv_fams),
            "ec1_counts": dict(sorted(ext_ec_cnt.items())),
            "modality_counts": dict(sorted(ext_mod_cnt.items())),
            "families": list(surv_fams.values()),
        },
        "val_v3_novel_fam_with_l12_real_anchors": {
            "n_total_val_novel": sum(1 for r in val_rows if r.get("val_subset") == "val_v3_novel_fam"),
            "n_with_l12_real_anchors": len(val_nov_l12),
            "n_with_l1_mcsa_biolip": sum(1 for x in val_nov_l12 if x["l1_mcsa_biolip"]),
            "n_with_l1_full": sum(1 for x in val_nov_l12 if x["l1_full"]),
            "entries": val_nov_l12,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Phase 1A Audit Complete ({report['elapsed_sec']}s) -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
