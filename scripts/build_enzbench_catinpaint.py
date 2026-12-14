#!/usr/bin/env python3
"""Phase 2A-2: Build dedicated, strictly isolated Road B-1 benchmark `EnzBench-CatInpaint`.

Enforces ALL 6 curation red lines:
  1. 100% experimental holo crystal enzymes (no apo, no docking, no AFDB, no buffers/counterions/DNA/RNA).
  2. Strict temporal boundary: release_date <= 2025-07-31 (ZERO overlap with >=2025-08 EnzBench-Blind).
  3. Built via exact `stage2_build_tier1_v3.py --role test` (gemmi biological assembly, nos3>=2 for catalytic
     metals rejecting structural ions, pocket 3..45/4..45, <=100 heavy atoms, sequence-blinded backbone.pdb,
     6-key e18_input.npz, native_eval.npz, alignment.json).
  4. Post-hoc ALL-CHAIN observed sequence 3-mode MMseqs2 (30%/80%) audit against ALL 152,815 sequences
     (train_enzyme_v3 + planA_48485 + val_v3 + EnzBench-Dev + EnzBench-Blind + val128 + test140) +
     internal 30% family deduplication (1 enzyme per independent 30% family).
  5. 100% real-database catalytic-core anchors (BioLiP CSA / M-CSA / UniProt reviewed ACT_SITE / direct
     crystal H/C/D/E metal coordination) with 100% AA-match + local window + 3D ligand proximity verification.
  6. Generates Protenix-Mini-ISM WT input JSON for GPU 0 WT foldability verification + SHA-256 manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .ligand_inventory import component_counts
else:
    from ligand_inventory import component_counts

DB_DIR = Path("/data_raid2/yxhuang/catalytic_db_20261209")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
V2_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v2_20261130")
STAGE2_BUILDER = Path(__file__).resolve().parents[1] / "reproduction/enzyme_v3/stage2_build_tier1_v3.py"
if not STAGE2_BUILDER.is_file():
    STAGE2_BUILDER = V3_ROOT / "scripts/stage2_build_tier1_v3.py"
OUT_ROOT = Path(os.environ.get("LC_CAT_PANEL", "/data_raid2/yxhuang/enzbench_catinpaint_v1"))
MMSEQS_BIN = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"
PYTHON_BIN = "/data_raid2/lyzhao/envs/rlpt/bin/python"

sys.path.insert(0, str(DB_DIR))
from audit_real_catalytic_and_catinpaint import cluster_candidates_30, run_mmseqs_3mode_hits
from build_train_v3_catalytic_cores import (
    AA,
    METAL_COORDINATING_AA,
    METAL_Z,
    compute_vcb,
    load_biolip_csa_sites,
    load_uniprot_sequences_and_actsites,
    map_ref_sites_to_chain_seq,
)

ION_CCDS = {"ZN", "MG", "MN", "FE", "FE2", "CA", "CU", "CU1", "CO", "3CO", "NI", "3NI", "MO", "W", "V", "CD", "HG", "PB", "SR", "BA"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_rcsb_release_dates(pdb_ids: list[str]) -> dict[str, dict]:
    """Batch query RCSB GraphQL for release date & resolution (<= 2025-07-31 temporal gate)."""
    out = {}
    url = "https://data.rcsb.org/graphql"
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_accession_info { initial_release_date }
        rcsb_entry_info { resolution_combined experimental_method }
      }
    }
    """
    for s0 in range(0, len(pdb_ids), 80):
        batch = [p.upper() for p in pdb_ids[s0 : s0 + 80]]
        payload = json.dumps({"query": query, "variables": {"ids": batch}}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "LigandChorus-CatInpaint/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for e in (data.get("data") or {}).get("entries") or []:
            pid = str(e.get("rcsb_id") or "").lower()[:4]
            rel = str((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
            ei = e.get("rcsb_entry_info") or {}
            res_l = ei.get("resolution_combined") or []
            res = float(res_l[0]) if res_l and res_l[0] is not None else 9.99
            method = str(ei.get("experimental_method") or "")
            if pid:
                out[pid] = {"release_date": rel, "resolution": res, "method": method}
    return out


def parse_pdb_ligand_entities_for_protenix(pdb_path: Path, lig_component: str, instances=None) -> list[dict]:
    """Build Protenix ligand/ion entity list from lig_component string (e.g. 'ADP+MG' or 'ZN')."""
    ccds = [c.strip().upper() for c in lig_component.split("+") if c.strip()]
    if not ccds:
        return []
    counts = component_counts(pdb_path, ccds, instances, ION_CCDS)
    entities = []
    for ccd, cnt in counts.items():
        if ccd in ION_CCDS:
            entities.append({"ion": {"ion": ccd, "count": cnt}})
        else:
            entities.append({"ligand": {"ligand": f"CCD_{ccd}", "count": cnt}})
    return entities


def main():
    t0 = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cases_dir = OUT_ROOT / "cases"
    mmcif_dir = OUT_ROOT / "tmp_mmcif"
    audit_dir = OUT_ROOT / "audit_posthoc"
    cases_dir.mkdir(parents=True, exist_ok=True)
    mmcif_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2A-2: Building Dedicated EnzBench-CatInpaint Benchmark ===", flush=True)
    broad_fams = json.loads((DB_DIR / "catinpaint_broad_external_fams.json").read_text(encoding="utf-8"))
    print(f"  Loaded {len(broad_fams)} external 30%-isolated candidate families", flush=True)

    # 1) Temporal gate via RCSB GraphQL (strictly <= 2025-07-31)
    pdbs = sorted({r["pdb"].lower()[:4] for r in broad_fams})
    rcsb_meta = fetch_rcsb_release_dates(pdbs)
    pre_fams = []
    dropped_post = []
    for r in broad_fams:
        pid = r["pdb"].lower()[:4]
        rm = rcsb_meta.get(pid, {})
        rel = rm.get("release_date", "")
        if not rel or rel > "2025-07-31":
            dropped_post.append((pid, rel))
            continue
        r["release_date"] = rel
        r["rcsb_resolution"] = rm.get("resolution", r["res"])
        r["method"] = rm.get("method", "")
        pre_fams.append(r)
    print(f"  Temporal gate (<=2025-07-31): kept {len(pre_fams)}/{len(broad_fams)} (dropped post/missing: {len(dropped_post)})", flush=True)

    # Sort priority: csa_mcsa -> uniprot_actsite -> metal_only, then resolution
    pre_fams.sort(key=lambda x: (x["rank_src"], x["rcsb_resolution"], x["pdb"]))
    fam_by_pdb = {r["pdb"].lower()[:4]: r for r in pre_fams}

    # 2) Write input manifest and invoke teammate's exact stage2_build_tier1_v3.py --role test
    in_manifest = OUT_ROOT / "stage2_builder_input.jsonl"
    with in_manifest.open("w", encoding="utf-8") as f:
        for r in pre_fams:
            rec = {
                "id": f"CI_{r['pdb']}",
                "pdb_id": r["pdb"],
                "modality": r["mod"],
                "ec1": r["ec1"],
                "lig_sig": r["lig"],
                "expected_ccds": [r["lig"]] if r["lig"] != "PEPTIDE" else [],
                "release_date": r["release_date"],
                "resolution": r["rcsb_resolution"],
                "target_chain": r["ch"],
                "source_tag": r["src"],
                "uniprot": r["up"],
            }
            f.write(json.dumps(rec) + "\n")

    builder_res = OUT_ROOT / "stage2_builder_results.jsonl"
    cmd = [
        PYTHON_BIN, str(STAGE2_BUILDER),
        "--manifest-jsonl", str(in_manifest),
        "--role", "test",
        "--mmcif-dir", str(mmcif_dir),
        "--v2-root", str(V2_ROOT),
        "--out-dir", str(cases_dir),
        "--results-jsonl", str(builder_res),
        "--workers", "12",
        "--delete-cif-after",
    ]
    print(f"  Running exact Tier-1 test builder on {len(pre_fams)} candidates...", flush=True)
    subprocess.run(cmd, check=True)

    built_rows = [json.loads(l) for l in builder_res.open("r", encoding="utf-8") if l.strip()]
    ok_rows = [r for r in built_rows if r.get("status") == "ok"]
    drop_reasons = Counter(r.get("status") for r in built_rows if r.get("status") != "ok")
    print(f"  Tier-1 test builder passed: {len(ok_rows)}/{len(built_rows)} | drops: {dict(drop_reasons)}", flush=True)

    # Filter out short_peptide if Protenix CCD doesn't directly apply cleanly, or keep if clean
    # Keep track of modality breakdown before post-hoc audit
    print("  Built ok by modality:", dict(Counter(r["modality"] for r in ok_rows)), flush=True)

    # 3) Post-hoc ALL-CHAIN observed sequence 3-mode MMseqs2 30%/80% zero-leakage audit
    print("  Running post-hoc ALL-CHAIN observed sequence 3-mode MMseqs2 30%/80% audit...", flush=True)
    obs_fa = audit_dir / "catinpaint_observed_allchains.fasta"
    chain_to_pdb = {}
    with obs_fa.open("w", encoding="utf-8") as f:
        for r in ok_rows:
            pid = r["pdb_id"].lower()[:4]
            rec = np.load(r["native_eval_npz"], allow_pickle=False)
            S = rec["S"]
            cl = rec["chain_labels"]
            rm = rec["residue_mask"]
            for cid in np.unique(cl):
                idx = np.where((cl == cid) & (rm > 0.5) & (S >= 0) & (S < 20))[0]
                seq = "".join(AA[int(S[p])] for p in idx)
                if len(seq) >= 30:
                    qid = f"{pid}_ch{int(cid)}"
                    chain_to_pdb[qid] = pid
                    f.write(f">{qid}\n{seq}\n")

    excl_fa = DB_DIR / "tmp_catinpaint_survey/all_exclusions.fasta"
    leak_chain_hits = run_mmseqs_3mode_hits(obs_fa, excl_fa, audit_dir / "mm_vs_excl", threads=24)
    leaked_pdbs = {chain_to_pdb[q] for q in leak_chain_hits if q in chain_to_pdb}
    clean_rows = [r for r in ok_rows if r["pdb_id"].lower()[:4] not in leaked_pdbs]
    print(f"  Post-hoc ALL-CHAIN zero-leakage audit: {len(clean_rows)}/{len(ok_rows)} survived (purged {len(leaked_pdbs)} multimer/helper-chain leaks: {sorted(leaked_pdbs)})", flush=True)

    # Internal 30%/80% deduplication on target native sequences (1 enzyme per independent family)
    tgt_fa = audit_dir / "catinpaint_clean_targets.fasta"
    row_by_pdb = {r["pdb_id"].lower()[:4]: r for r in clean_rows}
    with tgt_fa.open("w", encoding="utf-8") as f:
        for r in clean_rows:
            pid = r["pdb_id"].lower()[:4]
            f.write(f">{pid}\n{r['reference']['native_sequence']}\n")
    m2r = cluster_candidates_30(tgt_fa, audit_dir / "mm_internal_c30", threads=24)
    fam_buckets = defaultdict(list)
    for r in clean_rows:
        pid = r["pdb_id"].lower()[:4]
        fam_buckets[m2r.get(pid, pid)].append(r)

    dedup_rows = []
    for rep, grp in fam_buckets.items():
        grp.sort(key=lambda x: (fam_by_pdb[x["pdb_id"].lower()[:4]]["rank_src"], x.get("resolution", 9.9), x["pdb_id"]))
        dedup_rows.append(grp[0])
    print(f"  Internal 30% family dedup: {len(dedup_rows)} strictly independent families", flush=True)

    # 4) 100% verified catalytic-core anchors & second-shell manifest
    up_sites, up_pdb_map = load_uniprot_sequences_and_actsites(DB_DIR / "uniprot_sprot_actsite.tsv.gz")
    cand_pdbs = {r["pdb_id"].lower()[:4] for r in dedup_rows}
    biolip_entries, biolip_pdb_up = load_biolip_csa_sites(V2_ROOT / "meta/BioLiP.txt.gz", cand_pdbs)

    panel_rows = []
    ref_rows = []
    anchor_entries = []
    protenix_inputs = []
    dropped_no_anchor = []

    for r in dedup_rows:
        pid = r["pdb_id"].lower()[:4]
        meta0 = fam_by_pdb[pid]
        ref = r["reference"]
        native_seq = ref["native_sequence"]
        L_tgt = len(native_seq)
        pocket_pos = sorted(set(int(p) for p in ref["pocket_positions"]))

        rec = np.load(r["native_eval_npz"], allow_pickle=False)
        X_all = rec["X"].astype(np.float32)
        S_all = rec["S"].astype(np.int64)
        cl_all = rec["chain_labels"].astype(np.int64)
        Y = rec["Y"].astype(np.float32)
        Yt = rec["Y_t"].astype(np.int64)

        tgt_cl = int(r["target_chain_label"])
        tgt_idx = np.where(cl_all == tgt_cl)[0]
        assert len(tgt_idx) == L_tgt, f"Target chain length mismatch for {pid}: {len(tgt_idx)} vs {L_tgt}"
        X_tgt = X_all[tgt_idx]
        S_tgt = S_all[tgt_idx]
        obs_seq = "".join(AA[int(x)] for x in S_tgt)
        assert obs_seq == native_seq, f"Native sequence mismatch for {pid}"

        vcb = compute_vcb(X_tgt)
        ca = X_tgt[:, 1, :]
        d_cb_lig = np.linalg.norm(vcb[:, None, :] - Y[None, :, :], axis=-1).min(axis=1)
        d_ca_lig = np.linalg.norm(ca[:, None, :] - Y[None, :, :], axis=-1).min(axis=1)

        mcsa_pos = set()
        metal_pos = set()
        pos_sources = defaultdict(set)

        # BioLiP CSA catalytic sites
        if pid in biolip_entries:
            for ref_seq, ref_sites in biolip_entries[pid]:
                for op, aa in map_ref_sites_to_chain_seq(ref_seq, ref_sites, native_seq):
                    if d_cb_lig[op] <= 8.5 or d_ca_lig[op] <= 9.5:
                        mcsa_pos.add(int(op))
                        pos_sources[int(op)].add("biolip_csa")

        # UniProt reviewed ACT_SITE
        ups = set()
        if meta0.get("up"):
            ups.add(meta0["up"])
        ups.update(up_pdb_map.get(pid, set()))
        ups.update(biolip_pdb_up.get(pid, set()))
        for acc in ups:
            if acc not in up_sites:
                continue
            u_seq, u_sites = up_sites[acc]
            ref_sites = [(p, aa) for p, aa, _ in u_sites]
            for op, aa in map_ref_sites_to_chain_seq(u_seq, ref_sites, native_seq):
                if d_cb_lig[op] <= 8.5 or d_ca_lig[op] <= 9.5:
                    mcsa_pos.add(int(op))
                    pos_sources[int(op)].add("uniprot_actsite")

        # Direct catalytic metal coordination H/C/D/E
        metal_idx = np.where(np.isin(Yt, list(METAL_Z)))[0]
        if metal_idx.size > 0:
            Y_met = Y[metal_idx]
            d_cb_met = np.linalg.norm(vcb[:, None, :] - Y_met[None, :, :], axis=-1)
            d_ca_met = np.linalg.norm(ca[:, None, :] - Y_met[None, :, :], axis=-1)
            u_cb = vcb - ca
            u_cb = u_cb / np.clip(np.linalg.norm(u_cb, axis=-1, keepdims=True), 1e-6, None)
            min_m = d_cb_met.argmin(axis=1)
            min_dcb = d_cb_met[np.arange(L_tgt), min_m]
            min_dca = d_ca_met[np.arange(L_tgt), min_m]
            vec_m = Y_met[min_m] - ca
            u_m = vec_m / np.clip(np.linalg.norm(vec_m, axis=-1, keepdims=True), 1e-6, None)
            cos_m = (u_cb * u_m).sum(axis=-1)
            for op in range(L_tgt):
                if native_seq[op] in METAL_COORDINATING_AA:
                    if (min_dcb[op] <= 4.5 and cos_m[op] > -0.1) or (min_dca[op] <= 5.0 and cos_m[op] > 0.1):
                        metal_pos.add(int(op))
                        pos_sources[int(op)].add("crystal_metal_coord")

        fixed_all = sorted(mcsa_pos | metal_pos)
        max_allowed = min(12, max(1, int(0.10 * L_tgt)))
        if len(fixed_all) > max_allowed:
            fixed_all = sorted(sorted(fixed_all, key=lambda p: float(d_cb_lig[p]))[:max_allowed])
            mcsa_pos &= set(fixed_all)
            metal_pos &= set(fixed_all)

        if not fixed_all:
            dropped_no_anchor.append(pid)
            continue

        # 2nd shell: CA <= 6.5 A from any fixed catalytic core residue, excluding fixed core
        fixed_ca = ca[fixed_all]
        d_to_fixed = np.linalg.norm(ca[:, None, :] - fixed_ca[None, :, :], axis=-1).min(axis=1)
        fixed_set = set(fixed_all)
        second_shell = sorted(int(p) for p in range(L_tgt) if p not in fixed_set and d_to_fixed[p] <= 6.5)
        unfixed_pocket = sorted(int(p) for p in pocket_pos if p not in fixed_set)
        unfixed_chain = [int(p) for p in range(L_tgt) if p not in fixed_set]

        if mcsa_pos and metal_pos:
            atype = "both"
        elif mcsa_pos:
            atype = "mcsa_uniprot"
        else:
            atype = "metal"

        e18_p = Path(r["e18_input_path"])
        bb_p = Path(r["input_path"])
        al_p = Path(r["input_path"]).parent / "alignment.json"
        panel_rows.append({
            "key": pid,
            "pdb_id": pid,
            "group": "enzyme_catinpaint",
            "family_id": f"CI_{pid}",
            "ec1": str(r["ec1"]),
            "modality": str(r["modality"]),
            "lig_sig": str(r["ligand_component"]),
            "ligand_instances": r.get("ligand_instances"),
            "release_date": str(r["release_date"]),
            "is_post_lmpnn": bool(str(r["release_date"]) >= "2023-01-01"),
            "resolution": float(r["resolution"]),
            "source_subset": f"CatInpaint-{meta0['src']}",
            "e18_input_path": str(e18_p),
            "backbone_pdb_path": str(bb_p),
            "alignment_path": str(al_p),
            "e18_input_sha256": sha256_file(e18_p),
            "backbone_pdb_sha256": sha256_file(bb_p),
            "alignment_sha256": sha256_file(al_p),
        })
        ref_rows.append(ref)
        anchor_entries.append({
            "key": pid,
            "modality": str(r["modality"]),
            "ec1": str(r["ec1"]),
            "family_id": f"CI_{pid}",
            "release_date": str(r["release_date"]),
            "resolution": float(r["resolution"]),
            "length": L_tgt,
            "anchor_type": atype,
            "anchor_sources": sorted({s for p in fixed_all for s in pos_sources[p]}),
            "metal_positions_0based": sorted(metal_pos),
            "mcsa_positions_0based": sorted(mcsa_pos),
            "fixed_positions_0based": fixed_all,
            "fixed_residues": [{"pos": p, "aa": native_seq[p]} for p in fixed_all],
            "fixed_frac": round(len(fixed_all) / L_tgt, 5),
            "second_shell_positions_0based": second_shell,
            "unfixed_pocket_positions_0based": unfixed_pocket,
            "unfixed_chain_positions_0based": unfixed_chain,
        })

        # Protenix WT input (only standard non-peptide or clean CCD ligands)
        if str(r["modality"]) != "short_peptide":
            lig_ents = parse_pdb_ligand_entities_for_protenix(
                bb_p, str(r["ligand_component"]), r.get("ligand_instances")
            )
            if not lig_ents:
                raise ValueError(f"Missing ligand inventory for {pid}")
            protenix_inputs.append({
                "name": pid,
                "sequences": [{"proteinChain": {"sequence": native_seq, "count": 1}}] + lig_ents,
            })

    # Write outputs
    panel_path = OUT_ROOT / "enzbench_catinpaint_panel.jsonl"
    refs_path = OUT_ROOT / "enzbench_catinpaint_references.jsonl"
    anchors_path = OUT_ROOT / "enzbench_catinpaint_anchors_manifest.json"
    ptx_path = OUT_ROOT / "protenix_wt_inputs.json"

    panel_path.write_text("\n".join(json.dumps(x) for x in panel_rows) + "\n", encoding="utf-8")
    refs_path.write_text("\n".join(json.dumps(x) for x in ref_rows) + "\n", encoding="utf-8")
    anchors_obj = {
        "benchmark": "EnzBench-CatInpaint-v1 (pre-WT-foldability)",
        "n_enzymes": len(anchor_entries),
        "n_mcsa_uniprot_anchors": sum(1 for e in anchor_entries if e["anchor_type"] in ("mcsa_uniprot", "both")),
        "n_metal_only_anchors": sum(1 for e in anchor_entries if e["anchor_type"] == "metal"),
        "second_shell_cutoff_A": 6.5,
        "entries": anchor_entries,
    }
    anchors_path.write_text(json.dumps(anchors_obj, indent=2) + "\n", encoding="utf-8")
    ptx_path.write_text(json.dumps(protenix_inputs, indent=2) + "\n", encoding="utf-8")

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_broad_input": len(broad_fams),
        "n_pre_202508": len(pre_fams),
        "n_tier1_built_ok": len(ok_rows),
        "n_posthoc_allchain_clean": len(clean_rows),
        "n_posthoc_purged_leaks": len(leaked_pdbs),
        "n_independent_30pct_families": len(dedup_rows),
        "n_final_with_verified_anchors": len(anchor_entries),
        "n_dropped_no_anchor": len(dropped_no_anchor),
        "n_protenix_wt_ready": len(protenix_inputs),
        "by_anchor_type": dict(Counter(e["anchor_type"] for e in anchor_entries)),
        "by_modality": dict(Counter(e["modality"] for e in anchor_entries)),
        "by_ec1": dict(sorted(Counter(e["ec1"] for e in anchor_entries).items())),
        "sha256": {
            "panel": sha256_file(panel_path),
            "references": sha256_file(refs_path),
            "anchors_manifest": sha256_file(anchors_path),
            "protenix_wt_inputs": sha256_file(ptx_path),
        },
    }
    (OUT_ROOT / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== Phase 2A-2 BUILD COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
