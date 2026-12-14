#!/usr/bin/env python3
"""Stage 5 Step 1: Fetch official RCSB metadata/dates & build 12 strict T1 test cases + test_v4_general_93."""
import collections
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
V3_ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
V3_MMAP = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634")
V3_RICH_META = V3_ROOT / "manifests/train_enzyme_v3_metadata.jsonl"

ST5 = ROOT / "stage5"
MAN = ROOT / "manifests"
TC_DIR = ROOT / "test_cases/rare_v4"
MMCIF_DIR = ROOT / "mmcif_tmp"
V2_ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130")


def annotate_panel_ec(holdout_panel: list[dict], rare12_panel: list[dict], entry_ecs: dict[str, list[str]]):
    """Keep historical ec1 types, expose a scalar grouping key on every General-93 row."""
    for row in holdout_panel:
        row["primary_ec1"] = row["ec1"]

    for row in rare12_panel:
        pdb = row["pdb_id"].lower()
        # Reviewed entity-level correction. Entry-wide EC lists may span several chains.
        primary = "3" if pdb == "4qbb" else row["primary_ec1"]
        numbers = entry_ecs[pdb]
        if numbers and not any(ec.startswith(primary + ".") for ec in numbers):
            raise ValueError(f"{pdb}: review EC class {primary} against {numbers}")
        row["primary_ec1"] = primary
        row["ec1"] = [primary]
        row["ec_numbers"] = numbers


def fetch_rcsb_meta(pdb_ids: list[str]) -> dict[str, dict]:
    out = {}
    q = (
        "query($ids:[String!]!){entries(entry_ids:$ids){"
        "rcsb_id rcsb_accession_info{initial_release_date} "
        "rcsb_entry_info{resolution_combined experimental_method}"
        "}}"
    )
    for i in range(0, len(pdb_ids), 500):
        chunk = [p.upper() for p in pdb_ids[i:i + 500]]
        body = json.dumps({"query": q, "variables": {"ids": chunk}}).encode("utf-8")
        req = urllib.request.Request("https://data.rcsb.org/graphql", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for e in (data.get("data", {}).get("entries") or []):
            if not e or not e.get("rcsb_id"):
                continue
            pid = e["rcsb_id"].lower()[:4]
            rel = str((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
            ei = e.get("rcsb_entry_info") or {}
            rl = ei.get("resolution_combined") or []
            res = float(rl[0]) if rl and rl[0] is not None else 9.99
            meth = str(ei.get("experimental_method") or "")
            out[pid] = {
                "release_date": rel,
                "resolution": round(res, 3),
                "method": meth,
                "ec_numbers": [],
            }
        if (i // 500 + 1) % 10 == 0 or i + 500 >= len(pdb_ids):
            print(f"  RCSB dates fetched: {min(i+500, len(pdb_ids)):,}/{len(pdb_ids):,}", flush=True)
    return out


def fetch_ec_numbers(pdb_ids: list[str]) -> dict[str, list[str]]:
    out = {}
    q = "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{rcsb_polymer_entity{rcsb_ec_lineage{id}}}}}"
    body = json.dumps({"query": q, "variables": {"ids": [p.upper() for p in pdb_ids]}}).encode("utf-8")
    req = urllib.request.Request("https://data.rcsb.org/graphql", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for e in (data.get("data", {}).get("entries") or []):
        if not e or not e.get("rcsb_id"):
            continue
        pid = e["rcsb_id"].lower()[:4]
        ecs = []
        for pe in (e.get("polymer_entities") or []):
            for ec in ((pe.get("rcsb_polymer_entity") or {}).get("rcsb_ec_lineage") or []):
                eid = str(ec.get("id") or "").strip()
                if eid and eid.count(".") == 3:
                    ecs.append(eid)
        out[pid] = sorted(set(ecs))
    return out


def main():
    for d in (ST5, MAN, TC_DIR, MMCIF_DIR):
        d.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage2_build_tier1_v4 as t1b

    v3_mmap_meta = [json.loads(l) for l in (V3_MMAP / "meta.jsonl").open(encoding="utf-8") if l.strip()]
    v3_rich = {}
    for l in V3_RICH_META.open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v3_rich[r["key"]] = r
    v4_new = [json.loads(l) for l in (ROOT / "stage4_presplit/v4_new_clean_manifest.jsonl").open(encoding="utf-8") if l.strip()]

    # Collect ALL PDBs across V3 (T1 + T2 donor_pdbs) & V4 (T1 + T2 donor_pdbs)
    all_pdbs = set()
    for r in v3_mmap_meta:
        rich = v3_rich.get(r["key"], r)
        pid = str(r.get("pdb_id") or rich.get("pdb_id") or "").lower()[:4]
        if pid and pid not in ("t2_s", "t2_e") and len(pid) == 4:
            all_pdbs.add(pid)
        for dp in (rich.get("donor_pdbs") or []):
            all_pdbs.add(str(dp).lower()[:4])
    for r in v4_new:
        if int(r["tier"]) == 1 and r.get("pdb_id"):
            all_pdbs.add(str(r["pdb_id"]).lower()[:4])
        for dp in (r.get("donor_pdbs") or []):
            all_pdbs.add(str(dp).lower()[:4])

    print(f"Fetching official RCSB dates/metadata for {len(all_pdbs):,} PDBs...", flush=True)
    rcsb_meta = fetch_rcsb_meta(sorted(all_pdbs))
    (ST5 / "rcsb_release_dates.json").write_text(json.dumps(rcsb_meta, indent=2), encoding="utf-8")
    print(f"Fetched {len(rcsb_meta):,}/{len(all_pdbs):,} RCSB records.", flush=True)

    # Map existing V3 families into u_c30
    m_to_c30 = {}
    for l in (ROOT / "tmp/u_c30_cluster.tsv").open(encoding="utf-8"):
        p = l.strip().split("\t")
        if len(p) >= 2:
            m_to_c30[p[1]] = p[0]
    old_c30s = {m_to_c30[f"OLD_{r['key']}"] for r in v3_mmap_meta if f"OLD_{r['key']}" in m_to_c30}

    by_c30 = collections.defaultdict(list)
    for r in v4_new:
        by_c30[r["c30_id"]].append(r)

    # Select strict pre-2025-08 T1 rare test candidates (size <= 2, brand-new family, all members <= 2025-07-31)
    def eligible_bucket(bucket: str):
        cands = []
        for cid, mems in sorted(by_c30.items()):
            if cid in old_c30s or len(mems) > 2:
                continue
            t1_mems = [m for m in mems if int(m["tier"]) == 1]
            if not t1_mems:
                continue
            # Ensure NO member (or donor) in this family is post-2025-07-31
            bad_date = False
            for m in mems:
                if int(m["tier"]) == 1:
                    d = rcsb_meta.get(m["pdb_id"].lower()[:4], {}).get("release_date", "")
                    if not d or d > "2025-07-31":
                        bad_date = True
                else:
                    for dp in (m.get("donor_pdbs") or []):
                        d = rcsb_meta.get(str(dp).lower()[:4], {}).get("release_date", "")
                        if not d or d > "2025-07-31":
                            bad_date = True
            if bad_date:
                continue

            if bucket == "ec7":
                matched = [m for m in t1_mems if str(m.get("ec1")) == "7"]
            else:
                matched = [m for m in t1_mems if m.get("modality") == bucket]
            if not matched:
                continue

            enriched = []
            for m in matched:
                rm = rcsb_meta.get(m["pdb_id"].lower()[:4], {})
                res_val = float(rm.get("resolution") or m.get("resolution") or 9.99)
                enriched.append((-int(m.get("hq_crown", 0)), res_val, m))
            enriched.sort(key=lambda t: (t[0], t[1], t[2]["pdb_id"]))
            rep = enriched[0][2]
            rep_res = enriched[0][1]
            cands.append((-int(rep.get("hq_crown", 0)), rep_res, len(mems), cid, rep))
        cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        return cands

    # Try building exact 3 strict test cases per bucket (12 total)
    used_c30s = set()
    rare12_panel = []
    rare12_refs = []

    for bucket in ("ec7", "covalent", "short_peptide", "multi_ligand"):
        cands = eligible_bucket(bucket)
        picked_here = 0
        for _, rep_res, fam_cnt, cid, rep in cands:
            if picked_here >= 3:
                break
            if cid in used_c30s:
                continue
            pdb = rep["pdb_id"].lower()[:4]
            rec_in = dict(rep)
            rm = rcsb_meta.get(pdb, {})
            rec_in["release_date"] = rm.get("release_date", "")
            rec_in["resolution"] = rep_res
            out = t1b.process_one(rec_in, "test", MMCIF_DIR, V2_ROOT, TC_DIR, True)
            if out.get("status") != "ok":
                print(f"  [test/{bucket}] skipped {pdb} ({cid}): {out.get('status')}", flush=True)
                continue
            ref = out.pop("reference")
            out["key"] = pdb
            out["test_group"] = "enzyme_rare_v4"
            out["test_subset"] = "T1-RareSupplement-V4"
            out["method"] = rm.get("method", "")
            out["primary_ec1"] = str(rep["ec1"])
            out["cluster_rep"] = cid
            out["family_size"] = fam_cnt
            ref["key"] = pdb
            rare12_panel.append(out)
            rare12_refs.append(ref)
            used_c30s.add(cid)
            picked_here += 1
            print(f"  [test/{bucket}] BUILT {pdb} (fam={cid}, mod={out['modality']}, res={rep_res}, date={out['release_date']})", flush=True)
        if picked_here < 3:
            raise RuntimeError(f"Only built {picked_here}/3 strict test cases for bucket={bucket}")

    rare12_ecs = fetch_ec_numbers([r["pdb_id"] for r in rare12_panel])

    # Load existing test_v3_struct_panel + references
    v3_panel = [json.loads(l) for l in (V3_ROOT / "manifests/test_v3_struct_panel.jsonl").open(encoding="utf-8") if l.strip()]
    v3_refs_by_key = {r["key"]: r for r in (json.loads(l) for l in (V3_ROOT / "manifests/test_v3_struct_references.jsonl").open(encoding="utf-8") if l.strip())}

    holdout_panel = [r for r in v3_panel if r.get("test_subset") == "T1-Holdout-V3"]
    annotate_panel_ec(holdout_panel, rare12_panel, rare12_ecs)
    holdout_refs = [v3_refs_by_key[r["key"]] for r in holdout_panel]
    blind_panel = [r for r in v3_panel if r.get("test_subset") in ("T1-Anchor-Post202508", "T1-Modal-Post202508")]
    blind_refs = [v3_refs_by_key[r["key"]] for r in blind_panel]

    def write_jsonl(p: pathlib.Path, rows: list[dict]):
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    write_jsonl(MAN / "test_v4_rare12_panel.jsonl", rare12_panel)
    write_jsonl(MAN / "test_v4_rare12_references.jsonl", rare12_refs)
    write_jsonl(MAN / "test_v4_general_93_panel.jsonl", holdout_panel + rare12_panel)
    write_jsonl(MAN / "test_v4_general_93_references.jsonl", holdout_refs + rare12_refs)
    write_jsonl(MAN / "test_v4_struct_158_panel.jsonl", blind_panel + holdout_panel + rare12_panel)
    write_jsonl(MAN / "test_v4_struct_158_references.jsonl", blind_refs + holdout_refs + rare12_refs)

    (ST5 / "rare12_c30_ids.json").write_text(json.dumps(sorted(used_c30s), indent=2), encoding="utf-8")
    print(f"DONE: rare12={len(rare12_panel)}, general_93={len(holdout_panel)+len(rare12_panel)}, struct_158={len(blind_panel)+len(holdout_panel)+len(rare12_panel)}", flush=True)


if __name__ == "__main__":
    main()
