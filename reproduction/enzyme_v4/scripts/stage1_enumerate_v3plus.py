#!/usr/bin/env python3
"""Stage 1 exact enumeration & 6-set zero-leakage MMseqs2 audit for Enzyme Dataset V3+ (no structure downloads)."""
import collections
import csv
import gzip
import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
META = ROOT / "meta"
ST1 = ROOT / "stage1"
TMP = ROOT / "tmp"
ST1.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

MMSEQS = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"
V3_META = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634/meta.jsonl")
V3_OBS_FA = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/audit_stage4/audit_train_v3_observed.fasta")
V3_PROT_FA = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/audit_stage4/audit_protected_strict_all.fasta")
V3_INFAM_FA = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/audit_stage4/audit_val_infam_observed.fasta")
V2_BIOLIP = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130/meta/BioLiP.txt.gz")
PDB_SEQRES = META / "pdb_seqres.txt.gz"
CAT_OBS_FA = pathlib.Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/audit_posthoc/catinpaint_observed_allchains.fasta")
V3_PROT_JSON = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/manifests_stage1/protected_eval_ONLY_pdbs_v3.json")

t0 = time.monotonic()

# 1. Build unified 6-set strict protected FASTA (incl. EnzBench-CatInpaint-v1) & protected PDB set
cat_json = json.loads((META / "catinpaint_48.json").read_text(encoding="utf-8"))
cat_pdbs = {str(x.get("key") or "")[:4].lower() for x in cat_json.get("per_enzyme", []) if x.get("key")}

prot_pdbs = set(cat_pdbs)
p_obj = json.loads(V3_PROT_JSON.read_text(encoding="utf-8"))
if isinstance(p_obj, list):
    prot_pdbs.update(str(x)[:4].lower() for x in p_obj)
elif isinstance(p_obj, dict):
    for v in p_obj.values():
        if isinstance(v, list):
            prot_pdbs.update(str(x)[:4].lower() for x in v)

# Parse pdb_seqres.txt.gz once -> store longest & chain sequences (80..800 for new Tier-1, plus ALL chains for CatInpaint)
pdb_chain_seq = {}
pdb_longest_seq = {}
cat_chains_seqs = []

with gzip.open(PDB_SEQRES, "rt", errors="replace") as f:
    cur_pid = cur_ch = None
    is_prot = False
    buf = []

    def flush():
        if cur_pid and is_prot and buf:
            s = "".join(buf).strip()
            if cur_pid in cat_pdbs and len(s) >= 30:
                cat_chains_seqs.append((f"CATINPAINT_{cur_pid}_{cur_ch}", s))
            if 80 <= len(s) <= 800:
                pdb_chain_seq[(cur_pid, cur_ch)] = s
                if cur_pid not in pdb_longest_seq or len(s) > len(pdb_longest_seq[cur_pid]):
                    pdb_longest_seq[cur_pid] = s

    for line in f:
        if line.startswith(">"):
            flush()
            tok = line[1:].strip().split()[0]
            cur_pid, cur_ch = tok.split("_", 1) if "_" in tok else (tok[:4], "A")
            cur_pid = cur_pid.lower()[:4]
            is_prot = "mol:protein" in line
            buf = []
        else:
            buf.append(line.strip())
    flush()

prot_strict_fa = TMP / "protected_strict_v3plus.fasta"
with prot_strict_fa.open("w", encoding="utf-8") as out:
    out.write(V3_PROT_FA.read_text(encoding="utf-8", errors="replace"))
    out.write("\n")
    if CAT_OBS_FA.is_file():
        out.write(CAT_OBS_FA.read_text(encoding="utf-8", errors="replace"))
        out.write("\n")
    for cid, seq in cat_chains_seqs:
        out.write(f">{cid}\n{seq}\n")
print(f"Protected PDBs={len(prot_pdbs):,}, CatInpaint seqs added={len(cat_chains_seqs)}, seqres 80..800 PDBs={len(pdb_longest_seq):,}", flush=True)

# 2. Load Existing V3 31,634 (keep ALL intact incl. 887 per User Decision 2)
existing_meta = [json.loads(l) for l in V3_META.open(encoding="utf-8") if l.strip()]
existing_pdbs = {str(r.get("pdb_id") or "")[:4].lower() for r in existing_meta if r.get("pdb_id")}
existing_seqs = {}
with V3_OBS_FA.open(encoding="utf-8", errors="replace") as f:
    cur_k = None
    buf = []
    for l in f:
        if l.startswith(">"):
            if cur_k is not None:
                # key|ch0 -> choose longest chain sequence for clustering key
                base = cur_k.split("|", 1)[0]
                s = "".join(buf)
                if base not in existing_seqs or len(s) > len(existing_seqs[base]):
                    existing_seqs[base] = s
            cur_k = l[1:].strip().split()[0]
            buf = []
        else:
            buf.append(l.strip())
    if cur_k is not None:
        base = cur_k.split("|", 1)[0]
        s = "".join(buf)
        if base not in existing_seqs or len(s) > len(existing_seqs[base]):
            existing_seqs[base] = s

existing_entries = {}
for r in existing_meta:
    k = r["key"]
    s = existing_seqs.get(k, "")
    if not s:
        continue
    existing_entries[f"OLD_{k}"] = {
        "id": f"OLD_{k}",
        "orig_key": k,
        "pdb_id": r.get("pdb_id", ""),
        "tier": int(r.get("tier") or 2),
        "ec1": str(r.get("ec1") or ""),
        "modality": str(r.get("modality") or ""),
        "is_new": False,
        "seq": s,
    }
print(f"Loaded existing V3 entries with seqs: {len(existing_entries):,}/{len(existing_meta):,}", flush=True)

# 3. Load SIFTS PDB -> EC1 & BioLiP2 PEPTIDE
pdb_ec1 = {}
with gzip.open(META / "pdb_chain_enzyme.tsv.gz", "rt", errors="replace") as f:
    for l in f:
        if not l or l.startswith("#") or l.startswith("PDB\t"):
            continue
        p = l.rstrip("\n").split("\t")
        if len(p) >= 4 and p[3].strip()[:1] in "1234567":
            pid = p[0].strip().lower()[:4]
            e1 = p[3].strip()[0]
            if pid not in pdb_ec1 or e1 == "7":
                pdb_ec1[pid] = e1

biolip_pep = {}
with gzip.open(V2_BIOLIP, "rt", errors="replace") as f:
    for l in f:
        p = l.rstrip("\n").split("\t")
        if len(p) >= 12 and p[4].strip().upper() == "PEPTIDE":
            pid = p[0].strip().lower()[:4]
            if pid in pdb_ec1:
                biolip_pep[pid] = p[1].strip()  # receptor chain

# 4. Assemble New Tier-1 Candidate Universe (excl existing_pdbs & prot_pdbs)
new_t1 = {}
with gzip.open(META / "tier1_source_index.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        pid = row["pdb_id"][:4].lower()
        if pid in existing_pdbs or pid in prot_pdbs:
            continue
        ec1 = row["ec1"] or pdb_ec1.get(pid, "")
        if ec1 not in set("1234567"):
            continue
        # Modality priority: covalent > short_peptide > multi_ligand > catalytic_metal > organic_small_mol
        if row["has_cov"] == "1":
            mod = "covalent"
            ch = row["cov_chain"]
        elif row["has_pep"] == "1" or pid in biolip_pep:
            mod = "short_peptide"
            ch = row["prot_chain"] or biolip_pep.get(pid, "")
        elif row["has_multi"] == "1":
            mod = "multi_ligand"
            ch = ""
        elif row["has_metal_only"] == "1":
            mod = "catalytic_metal"
            ch = ""
        else:
            mod = "organic_small_mol"
            ch = ""
        seq = pdb_chain_seq.get((pid, ch)) or pdb_longest_seq.get(pid)
        if not seq:
            continue
        new_t1[f"NEWT1_{pid}"] = {
            "id": f"NEWT1_{pid}",
            "pdb_id": pid,
            "tier": 1,
            "ec1": ec1,
            "modality": mod,
            "hq_crown": int(row["hq_crown"]),
            "res": float(row["res"]),
            "srcs": row["srcs"],
            "is_new": True,
            "seq": seq,
        }

# Add BioLiP2_only peptide enzyme PDBs missed in tier1_source_index
for pid, ch in biolip_pep.items():
    eid = f"NEWT1_{pid}"
    if pid in existing_pdbs or pid in prot_pdbs:
        continue
    if eid in new_t1:
        if new_t1[eid]["modality"] == "organic_small_mol":
            new_t1[eid]["modality"] = "short_peptide"
        continue
    seq = pdb_chain_seq.get((pid, ch)) or pdb_longest_seq.get(pid)
    if seq and pid in pdb_ec1:
        new_t1[eid] = {
            "id": eid,
            "pdb_id": pid,
            "tier": 1,
            "ec1": pdb_ec1[pid],
            "modality": "short_peptide",
            "hq_crown": 0,
            "res": 9.99,
            "srcs": "biolip2_peptide",
            "is_new": True,
            "seq": seq,
        }

# 5. Assemble New Tier-2 A-Grade UniProt Universe (reviewed:false, ec:*, existence:1 or brenda, AFDB, NO PDB)
new_t2 = {}
with gzip.open(META / "uniprot_a_grade_nopdb.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        acc = str(row.get("Entry") or "").strip().upper()
        ec_str = str(row.get("EC number") or "").strip()
        seq = str(row.get("Sequence") or "").strip()
        if not acc or not seq or not (80 <= len(seq) <= 800):
            continue
        ecs = [x.strip() for x in ec_str.split(";") if x.strip() and x.strip()[0] in "1234567"]
        if not ecs:
            continue
        ec1 = "7" if any(e.startswith("7.") for e in ecs) else ecs[0][0]
        has_brenda = bool(str(row.get("BRENDA") or "").strip())
        exist = str(row.get("Protein existence") or "")
        new_t2[f"NEWT2A_{acc}"] = {
            "id": f"NEWT2A_{acc}",
            "uniprot": acc,
            "tier": 2,
            "ec1": ec1,
            "modality": "alphafill_holo",
            "has_brenda": has_brenda,
            "exist1": "evidence at protein level" in exist.lower(),
            "is_new": True,
            "seq": seq,
        }

print(f"Raw candidates before 6-set MMseqs2: NEWT1={len(new_t1):,}, NEWT2A={len(new_t2):,}", flush=True)


def run_mmseqs_3mode(q_fa: pathlib.Path, t_fa: pathlib.Path, tag: str, min_id: float):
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
        with tsv.open() as f:
            for l in f:
                if l.strip():
                    hits.add(l.split("\t", 1)[0])
    return hits


# 6. Isolate New Tier-1 + New Tier-2 against ALL 6 strict protected sets (30%/80%) and val_infam (95%/80%)
new_cand_fa = TMP / "new_candidates.fasta"
with new_cand_fa.open("w") as f:
    for e in list(new_t1.values()) + list(new_t2.values()):
        f.write(f">{e['id']}\n{e['seq']}\n")

hits_strict = run_mmseqs_3mode(new_cand_fa, prot_strict_fa, "new_vs_strict6", 0.3)
hits_infam = run_mmseqs_3mode(new_cand_fa, V3_INFAM_FA, "new_vs_infam", 0.95)
blocked_new = hits_strict | hits_infam

iso_t1 = {k: v for k, v in new_t1.items() if k not in blocked_new}
iso_t2 = {k: v for k, v in new_t2.items() if k not in blocked_new}
print(f"After 6-set isolation: iso_t1={len(iso_t1):,} (removed {len(new_t1)-len(iso_t1):,}), iso_t2={len(iso_t2):,} (removed {len(new_t2)-len(iso_t2):,})", flush=True)

# 7. Unified 30%/80% + 95%/80% clustering across existing + iso_t1 + iso_t2
all_entries = {}
all_entries.update(existing_entries)
all_entries.update(iso_t1)
all_entries.update(iso_t2)

uni_fa = TMP / "unified_all.fasta"
with uni_fa.open("w") as f:
    for eid, e in all_entries.items():
        f.write(f">{eid}\n{e['seq']}\n")

subprocess.run(
    [MMSEQS, "easy-cluster", str(uni_fa), str(TMP / "u_c30"), str(TMP / "tmp_uc30"),
     "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--threads", "24", "-v", "0"],
    check=True,
)
subprocess.run(
    [MMSEQS, "easy-linclust", str(uni_fa), str(TMP / "u_c95"), str(TMP / "tmp_uc95"),
     "--min-seq-id", "0.95", "-c", "0.8", "--cov-mode", "0", "--threads", "24", "-v", "0"],
    check=True,
)

c30 = collections.defaultdict(list)
for l in (TMP / "u_c30_cluster.tsv").open():
    p = l.strip().split("\t")
    if len(p) >= 2:
        c30[p[0]].append(p[1])

m_to_c95 = {}
for l in (TMP / "u_c95_cluster.tsv").open():
    p = l.strip().split("\t")
    if len(p) >= 2:
        m_to_c95[p[1]] = p[0]

# 8. Apply V3 exact caps (95% <= 2, 30% cap = 10), preserving ALL existing V3 slots first!
FAM_CAP = 10
MOD_PRIO = {"short_peptide": 0, "covalent": 1, "multi_ligand": 2, "catalytic_metal": 3, "organic_small_mol": 4}

sel_new_t1 = []
sel_new_t2 = []
old_fams = 0
new_t1_only_fams = 0
total_fams = 0
rare_new_fams = collections.defaultdict(set)  # cat -> set of brand-new c30 ids (Tier-1)

for cid, members in sorted(c30.items()):
    by95 = collections.defaultdict(list)
    for m in members:
        by95[m_to_c95.get(m, m)].append(m)

    old_mems = [m for m in members if not all_entries[m]["is_new"]]
    has_old = len(old_mems) > 0
    if has_old:
        old_fams += 1
    used_total = len(old_mems)
    used95 = collections.Counter(m_to_c95.get(m, m) for m in old_mems)

    # First fill remaining cap with NEW Tier-1 (prioritize distinct 95% subclusters, scarce modalities, EC7, CROWN_HQ)
    new_t1_mems = [m for m in members if all_entries[m]["is_new"] and all_entries[m]["tier"] == 1]
    new_t1_mems.sort(key=lambda m: (
        0 if used95[m_to_c95.get(m, m)] == 0 else 1,
        0 if all_entries[m]["ec1"] == "7" else 1,
        MOD_PRIO.get(all_entries[m]["modality"], 9),
        -all_entries[m]["hq_crown"],
        all_entries[m]["res"],
        m,
    ))
    picked_t1_here = []
    for m in new_t1_mems:
        if used_total >= FAM_CAP:
            break
        sid = m_to_c95.get(m, m)
        if used95[sid] >= 2:
            continue
        picked_t1_here.append(all_entries[m])
        used95[sid] += 1
        used_total += 1

    if not has_old and picked_t1_here:
        new_t1_only_fams += 1
        for e in picked_t1_here:
            if e["modality"] in ("short_peptide", "covalent", "multi_ligand"):
                rare_new_fams[e["modality"]].add(cid)
            if e["ec1"] == "7":
                rare_new_fams["ec7"].add(cid)

    # Then fill remaining cap with NEW Tier-2 A-grade (distinct 95% subclusters only, max 1 per 95% subcluster)
    new_t2_mems = [m for m in members if all_entries[m]["is_new"] and all_entries[m]["tier"] == 2]
    new_t2_mems.sort(key=lambda m: (0 if all_entries[m]["ec1"] == "7" else 1, 0 if all_entries[m]["has_brenda"] else 1, m))
    picked_t2_here = []
    for m in new_t2_mems:
        if used_total >= FAM_CAP:
            break
        sid = m_to_c95.get(m, m)
        if used95[sid] >= 1:
            continue
        picked_t2_here.append(all_entries[m])
        used95[sid] += 1
        used_total += 1

    if has_old or picked_t1_here or picked_t2_here:
        total_fams += 1
    sel_new_t1.extend(picked_t1_here)
    sel_new_t2.extend(picked_t2_here)

# 9. Check real experimental donor-hit rate (>=25% identity via MMseqs2) for selected New Tier-2 A-grade!
donor_fa = TMP / "all_t1_donors.fasta"
with donor_fa.open("w") as f:
    for e in existing_entries.values():
        if e["tier"] == 1:
            f.write(f">{e['id']}\n{e['seq']}\n")
    for e in sel_new_t1:
        f.write(f">{e['id']}\n{e['seq']}\n")

t2_sel_fa = TMP / "sel_new_t2.fasta"
with t2_sel_fa.open("w") as f:
    for e in sel_new_t2:
        f.write(f">{e['id']}\n{e['seq']}\n")

donor_tsv = TMP / "t2_vs_donors.tsv"
subprocess.run(
    [MMSEQS, "easy-search", str(t2_sel_fa), str(donor_fa), str(donor_tsv), str(TMP / "tmp_donor"),
     "--min-seq-id", "0.25", "-c", "0.4", "--cov-mode", "1", "-e", "1e-2", "--threads", "24", "-v", "0"],
    check=True,
)
t2_with_donor = {l.split("\t", 1)[0] for l in donor_tsv.open() if l.strip()}
sel_t2_donor_matched = [e for e in sel_new_t2 if e["id"] in t2_with_donor]

rare_union = rare_new_fams["short_peptide"] | rare_new_fams["covalent"] | rare_new_fams["multi_ligand"] | rare_new_fams["ec7"]

out_summary = {
    "elapsed_sec": round(time.monotonic() - t0, 1),
    "existing_v3": {
        "total": len(existing_meta),
        "tier1": sum(1 for r in existing_meta if r.get("tier") == 1),
        "tier2": sum(1 for r in existing_meta if r.get("tier") == 2),
        "c30_families_unified_cluster": old_fams,
        "modalities": dict(collections.Counter(r.get("modality") for r in existing_meta)),
        "ec1": dict(sorted(collections.Counter(str(r.get("ec1") or "") for r in existing_meta).items())),
    },
    "raw_after_6set_isolation": {
        "new_t1_isolated": len(iso_t1),
        "new_t2_a_grade_isolated": len(iso_t2),
        "removed_by_6set": len(blocked_new),
    },
    "selected_under_cap10_and_95_le_2": {
        "new_t1_selected": len(sel_new_t1),
        "new_t1_modalities": dict(collections.Counter(e["modality"] for e in sel_new_t1)),
        "new_t1_ec1": dict(sorted(collections.Counter(e["ec1"] for e in sel_new_t1).items())),
        "new_t1_hq_crown": sum(e["hq_crown"] for e in sel_new_t1),
        "new_t2_a_selected_before_donor": len(sel_new_t2),
        "new_t2_a_with_25pct_donor_hit": len(sel_t2_donor_matched),
        "new_t2_a_donor_hit_ec1": dict(sorted(collections.Counter(e["ec1"] for e in sel_t2_donor_matched).items())),
        "total_c30_families_before_qc": total_fams,
        "brand_new_c30_families_from_new_t1": new_t1_only_fams,
        "brand_new_rare_t1_c30_families": {
            "R_union": len(rare_union),
            "short_peptide": len(rare_new_fams["short_peptide"]),
            "covalent": len(rare_new_fams["covalent"]),
            "multi_ligand": len(rare_new_fams["multi_ligand"]),
            "ec7": len(rare_new_fams["ec7"]),
        },
    },
}
(ST1 / "stage1_v3plus_enumeration_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
print("DONE! Summary:", json.dumps(out_summary, indent=2), flush=True)
