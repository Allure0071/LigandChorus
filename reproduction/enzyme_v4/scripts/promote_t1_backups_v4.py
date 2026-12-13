#!/usr/bin/env python3
"""Select deficit-replacement Tier-1 backups respecting strict 95%<=2 & 30% cap=10 caps."""
import collections
import json
import pathlib

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
ST1 = ROOT / "stage1"
TMP = ROOT / "tmp"
V3_META = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634/meta.jsonl")

m_to_c30 = {}
with (TMP / "u_c30_cluster.tsv").open(encoding="utf-8") as f:
    for l in f:
        p = l.strip().split("\t")
        if len(p) >= 2:
            m_to_c30[p[1]] = p[0]

m_to_c95 = {}
with (TMP / "u_c95_cluster.tsv").open(encoding="utf-8") as f:
    for l in f:
        p = l.strip().split("\t")
        if len(p) >= 2:
            m_to_c95[p[1]] = p[0]

used_c30 = collections.Counter()
used_c95 = collections.Counter()

for l in V3_META.open(encoding="utf-8"):
    if not l.strip():
        continue
    r = json.loads(l)
    oid = f"OLD_{r['key']}"
    if oid in m_to_c30:
        used_c30[m_to_c30[oid]] += 1
        used_c95[m_to_c95.get(oid, oid)] += 1

ok_keys = set()
dropped_pdbs = set()
res_p = ROOT / "logs/results_new_t1.jsonl"
for l in res_p.open(encoding="utf-8"):
    if not l.strip():
        continue
    r = json.loads(l)
    if r.get("status") == "ok" and (ROOT / r["npz_relpath"]).is_file():
        ok_keys.add(r["id"])
        used_c30[r["c30_id"]] += 1
        used_c95[r["c95_id"]] += 1
    else:
        dropped_pdbs.add(r["pdb_id"].lower())

bkps = [json.loads(l) for l in (ST1 / "v4_new_tier1_backups.jsonl").open(encoding="utf-8") if l.strip()]
bkps.sort(key=lambda r: (r["c30_id"], int(r.get("backup_rank", 0))))

selected_bkp = []
for b in bkps:
    if b["id"] in ok_keys or b["pdb_id"].lower() in dropped_pdbs:
        continue
    cid = b["c30_id"]
    sid = b["c95_id"]
    if used_c30[cid] >= 10:
        continue
    if used_c95[sid] >= 2:
        continue
    selected_bkp.append(b)
    used_c30[cid] += 1
    used_c95[sid] += 1

out_p = ST1 / "v4_new_tier1_deficit_promote.jsonl"
with out_p.open("w", encoding="utf-8") as f:
    for r in selected_bkp:
        f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
print(f"Selected {len(selected_bkp):,} Tier-1 backups to promote for dropped families -> {out_p}", flush=True)
