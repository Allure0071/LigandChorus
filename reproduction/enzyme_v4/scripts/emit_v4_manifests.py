#!/usr/bin/env python3
"""Emit exact V4 Stage 1 JSONL manifests & backup queues reusing precomputed MMseqs2 outputs."""
import collections
import csv
import gzip
import json
import pathlib

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
META = ROOT / "meta"
ST1 = ROOT / "stage1"
TMP = ROOT / "tmp"
ST1.mkdir(parents=True, exist_ok=True)

V3_META = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634/meta.jsonl")
V3_OBS_FA = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/audit_stage4/audit_train_v3_observed.fasta")
V2_BIOLIP = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130/meta/BioLiP.txt.gz")
PDB_SEQRES = META / "pdb_seqres.txt.gz"
V3_PROT_JSON = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/manifests_stage1/protected_eval_ONLY_pdbs_v3.json")

# 1. Protected PDB set (exact match with stage1_enumerate_v3plus.py)
cat_json = json.loads((META / "catinpaint_48.json").read_text(encoding="utf-8"))
prot_pdbs = {str(x.get("key") or "")[:4].lower() for x in cat_json.get("per_enzyme", []) if x.get("key")}
p_obj = json.loads(V3_PROT_JSON.read_text(encoding="utf-8"))
if isinstance(p_obj, list):
    prot_pdbs.update(str(x)[:4].lower() for x in p_obj)
elif isinstance(p_obj, dict):
    for v in p_obj.values():
        if isinstance(v, list):
            prot_pdbs.update(str(x)[:4].lower() for x in v)

# 2. Load pdb_seqres lengths (80..800 for Stage 1 matching)
pdb_chain_seq = {}
pdb_longest_seq = {}
with gzip.open(PDB_SEQRES, "rt", errors="replace") as f:
    cur_pid = cur_ch = None
    is_prot = False
    buf = []

    def flush():
        if cur_pid and is_prot and buf:
            s = "".join(buf).strip()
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

# 3. Existing V3 entries
existing_meta = [json.loads(l) for l in V3_META.open(encoding="utf-8") if l.strip()]
existing_pdbs = {str(r.get("pdb_id") or "")[:4].lower() for r in existing_meta if r.get("pdb_id")}
existing_keys_with_seq = set()
with V3_OBS_FA.open(encoding="utf-8", errors="replace") as f:
    for l in f:
        if l.startswith(">"):
            existing_keys_with_seq.add(l[1:].strip().split()[0].split("|", 1)[0])

existing_entries = {}
for r in existing_meta:
    k = r["key"]
    if k in existing_keys_with_seq:
        existing_entries[f"OLD_{k}"] = {
            "id": f"OLD_{k}",
            "tier": int(r.get("tier") or 2),
            "is_new": False,
        }

# 4. SIFTS & BioLiP2 PEPTIDE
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
                biolip_pep[pid] = p[1].strip()

# 5. Reconstruct new_t1 & new_t2 with full metadata needed by Stage 2 builders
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
        if row["has_cov"] == "1":
            mod = "covalent"
            ch = row["cov_chain"]
        elif row["has_pep"] == "1" or pid in biolip_pep:
            mod = "short_peptide"
            ch = row["prot_chain"] or biolip_pep.get(pid, "")
        elif row["has_multi"] == "1":
            mod = "multi_ligand"
            ch = row["prot_chain"]
        elif row["has_metal_only"] == "1":
            mod = "catalytic_metal"
            ch = row["prot_chain"]
        else:
            mod = "organic_small_mol"
            ch = row["prot_chain"]
        # Use exact same seq selection rule as stage1_enumerate_v3plus.py
        seq_ch = ch if mod in ("covalent", "short_peptide") else ""
        seq = pdb_chain_seq.get((pid, seq_ch)) or pdb_longest_seq.get(pid)
        if not seq:
            continue
        new_t1[f"NEWT1_{pid}"] = {
            "id": f"NEWT1_{pid}",
            "pdb_id": pid,
            "tier": 1,
            "sample_weight": 1.0,
            "src": row["srcs"],
            "has_v2_npz": False,
            "v2_npz_relpath": "",
            "ec1": ec1,
            "modality": mod,
            "target_chain": ch.strip(),
            "lig_sig": str(row.get("ccds") or "").strip(),
            "release_date": str(row.get("dep_date") or "").strip(),
            "resolution": float(row["res"]),
            "hq_crown": int(row["hq_crown"]),
            "seq_len": len(seq),
            "is_new": True,
        }

for pid, ch in biolip_pep.items():
    eid = f"NEWT1_{pid}"
    if pid in existing_pdbs or pid in prot_pdbs:
        continue
    if eid in new_t1:
        if new_t1[eid]["modality"] == "organic_small_mol":
            new_t1[eid]["modality"] = "short_peptide"
            if not new_t1[eid]["target_chain"]:
                new_t1[eid]["target_chain"] = ch
        continue
    seq = pdb_chain_seq.get((pid, ch)) or pdb_longest_seq.get(pid)
    if seq and pid in pdb_ec1:
        new_t1[eid] = {
            "id": eid,
            "pdb_id": pid,
            "tier": 1,
            "sample_weight": 1.0,
            "src": "biolip2_peptide",
            "has_v2_npz": False,
            "v2_npz_relpath": "",
            "ec1": pdb_ec1[pid],
            "modality": "short_peptide",
            "target_chain": ch.strip(),
            "lig_sig": "",
            "release_date": "",
            "resolution": 9.99,
            "hq_crown": 0,
            "seq_len": len(seq),
            "is_new": True,
        }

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
            "sample_weight": 0.5,
            "src": "uniprot_a_grade_afdb",
            "ec1": ec1,
            "modality": "alphafill_holo",
            "has_brenda": has_brenda,
            "exist1": "evidence at protein level" in exist.lower(),
            "seq_len": len(seq),
            "seq": seq,
            "is_new": True,
        }

# 6. Read precomputed MMseqs2 isolation TSVs
blocked_new = set()
for p in (
    TMP / "new_vs_strict6_cm0.tsv",
    TMP / "new_vs_strict6_cm1.tsv",
    TMP / "new_vs_strict6_cm2.tsv",
    TMP / "new_vs_infam_cm0.tsv",
    TMP / "new_vs_infam_cm1.tsv",
    TMP / "new_vs_infam_cm2.tsv",
):
    with p.open(encoding="utf-8") as f:
        for l in f:
            if l.strip():
                blocked_new.add(l.split("\t", 1)[0])

all_entries = {}
all_entries.update(existing_entries)
for k, v in new_t1.items():
    if k not in blocked_new:
        all_entries[k] = v
for k, v in new_t2.items():
    if k not in blocked_new:
        all_entries[k] = v

# 7. Read precomputed unified c30 & c95 clusters
c30 = collections.defaultdict(list)
with (TMP / "u_c30_cluster.tsv").open(encoding="utf-8") as f:
    for l in f:
        p = l.strip().split("\t")
        if len(p) >= 2:
            c30[p[0]].append(p[1])

m_to_c95 = {}
with (TMP / "u_c95_cluster.tsv").open(encoding="utf-8") as f:
    for l in f:
        p = l.strip().split("\t")
        if len(p) >= 2:
            m_to_c95[p[1]] = p[0]

FAM_CAP = 10
MOD_PRIO = {"short_peptide": 0, "covalent": 1, "multi_ligand": 2, "catalytic_metal": 3, "organic_small_mol": 4}

sel_new_t1 = []
bkp_new_t1 = []
sel_new_t2 = []
bkp_new_t2 = []

for cid, members in sorted(c30.items()):
    old_mems = [m for m in members if not all_entries[m]["is_new"]]
    used_total = len(old_mems)
    used95 = collections.Counter(m_to_c95.get(m, m) for m in old_mems)

    # New Tier-1 selection + backups
    new_t1_mems = [m for m in members if all_entries[m]["is_new"] and all_entries[m]["tier"] == 1]
    new_t1_mems.sort(key=lambda m: (
        0 if used95[m_to_c95.get(m, m)] == 0 else 1,
        0 if all_entries[m]["ec1"] == "7" else 1,
        MOD_PRIO.get(all_entries[m]["modality"], 9),
        -all_entries[m]["hq_crown"],
        all_entries[m]["resolution"],
        m,
    ))
    picked_t1_ids = set()
    for m in new_t1_mems:
        if used_total >= FAM_CAP:
            break
        sid = m_to_c95.get(m, m)
        if used95[sid] >= 2:
            continue
        rec = dict(all_entries[m])
        rec.pop("is_new", None)
        rec["c30_id"] = cid
        rec["c95_id"] = sid
        sel_new_t1.append(rec)
        picked_t1_ids.add(m)
        used95[sid] += 1
        used_total += 1

    # Up to 5 backups per family that got Tier-1 selections (for Stage 2A failure replacement)
    if picked_t1_ids:
        b_rank = 0
        for m in new_t1_mems:
            if m in picked_t1_ids:
                continue
            sid = m_to_c95.get(m, m)
            rec = dict(all_entries[m])
            rec.pop("is_new", None)
            rec["c30_id"] = cid
            rec["c95_id"] = sid
            rec["backup_rank"] = b_rank
            bkp_new_t1.append(rec)
            b_rank += 1
            if b_rank >= 5:
                break

    # New Tier-2 A-grade selection + backups
    new_t2_mems = [m for m in members if all_entries[m]["is_new"] and all_entries[m]["tier"] == 2]
    new_t2_mems.sort(key=lambda m: (0 if all_entries[m]["ec1"] == "7" else 1, 0 if all_entries[m]["has_brenda"] else 1, m))
    picked_t2_ids = set()
    used95_for_t2_bkp = set(k for k, v in used95.items() if v >= 1)
    for m in new_t2_mems:
        if used_total >= FAM_CAP:
            break
        sid = m_to_c95.get(m, m)
        if used95[sid] >= 1:
            continue
        rec = dict(all_entries[m])
        rec.pop("is_new", None)
        rec.pop("seq", None)
        rec["c30_id"] = cid
        rec["c95_id"] = sid
        sel_new_t2.append(rec)
        picked_t2_ids.add(m)
        used95[sid] += 1
        used95_for_t2_bkp.add(sid)
        used_total += 1

    # Retain up to 5 c95-distinct backups for deficit replacement in Stage 2B
    if picked_t2_ids:
        b_rank = 0
        for m in new_t2_mems:
            if m in picked_t2_ids:
                continue
            sid = m_to_c95.get(m, m)
            if sid in used95_for_t2_bkp:
                continue
            rec = dict(all_entries[m])
            rec.pop("is_new", None)
            rec.pop("seq", None)
            rec["c30_id"] = cid
            rec["c95_id"] = sid
            rec["backup_rank"] = b_rank
            bkp_new_t2.append(rec)
            used95_for_t2_bkp.add(sid)
            b_rank += 1
            if b_rank >= 5:
                break


def write_jsonl(path: pathlib.Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


write_jsonl(ST1 / "v4_new_tier1_manifest.jsonl", sel_new_t1)
write_jsonl(ST1 / "v4_new_tier1_backups.jsonl", bkp_new_t1)
write_jsonl(ST1 / "v4_new_tier2_a_manifest.jsonl", sel_new_t2)
write_jsonl(ST1 / "v4_new_tier2_a_backups.jsonl", bkp_new_t2)

print(
    f"EMITTED: new_t1={len(sel_new_t1):,} (backups={len(bkp_new_t1):,}), "
    f"new_t2={len(sel_new_t2):,} (backups={len(bkp_new_t2):,})",
    flush=True,
)
