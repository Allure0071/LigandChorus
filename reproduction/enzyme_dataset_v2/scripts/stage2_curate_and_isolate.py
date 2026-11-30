#!/usr/bin/env python3
"""Stage 2: Metadata curation, BioLiP2 biological ligand verification, and full MMseqs2 homology isolation.

Produces:
  1. meta/new_test_candidates_selected.json  (100% novel post-2025-08 families, 0 hits vs ALL pre-2025-08 history)
  2. meta/train_v2_candidates_selected.json  (cleaned, deduplicated, cluster-capped enzyme training candidates,
                                              0 PDB overlap with 50k general + val + old_test + new_test,
                                              0 MMseqs2 30%/80% hits [cov-mode 0/1/2] vs val + old_test + new_test families)
  3. manifests/stage2_funnel.json            (full quantitative audit funnel)
"""

import collections
import gzip
import json
import pathlib
import re
import subprocess
import time

WORKDIR = pathlib.Path("/data_raid/lyzhao/enzyme_dataset_v2_20261130")
MMSEQS = "/data_raid/yxhuang/ligandmpnn_data_audit/mmseqs/bin/mmseqs"
KNOWN_REFS_FASTA = pathlib.Path("/data_raid/yxhuang/ligandchorus_raw_mmcif_expansion_20261127.362LWe/known_refs.fasta")
TWO_STAGE_DIR = pathlib.Path("/data_raid/lyzhao/ligandchorus_controls/20261128_two_stage_split")
PLANA_DIR = pathlib.Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129")

METAL_CCDS = {
    "ZN","MG","MN","FE","FE2","CA","CU","CU1","CO","3CO","NI","3NI","MO","W","V","CD","HG","PT","AU","AG",
    "BA","SR","CS","RB","PB","TL","AL","GA","IN","CR","RU","RH","PD","OS","IR","YB","EU","GD","SM","TB","LA",
    "CE","PR","ND","HO","ER","LU","Y","SC","TI","ZR","HF","TA","RE","SE","TE"
}
ARTIFACT_NON_BIOLIP = {
    "HOH","DOD","WAT","SO4","PO4","GOL","EDO","PEG","PGE","1PE","2PE","P6G","PE4","PE8","PG4","7PE","PE5",
    "PE3","P33","MPD","TRS","MES","EPE","HEP","ACT","ACY","CIT","FLC","DMS","FMT","CL","NA","K","BR","IOD",
    "NO3","CO3","SCN","BME","DTT","UNX","UNL","ACE","NH2","NME","IPA","EOH","MOH","ACN","DMF","BU1","PGO",
    "PG0","TLA","TAR","MLI","NAG","NDG","FUC","MAN","GAL","BMA","BOG","LMT","C8E","LDA","SDS","OLC","OLA",
    "PLM","STE","MYR","HEX","OCT","IMD","MRD","DIO","12P","BTB","BIS","MSE","CSO","SEP","TPO","PTR","MPO",
    "NHE","TBU","PEU","CXE","15P","PE7","3PE"
}
HARD_EXCLUDE_ALWAYS = {
    "HOH","DOD","WAT","GOL","EDO","PEG","PGE","1PE","2PE","P6G","PE4","PE8","PG4","7PE","PE5","PE3","P33",
    "MPD","TRS","MES","EPE","HEP","DMS","UNX","UNL","CL","NA","K","BR","IOD","BME","DTT","MRD","DIO","12P","BTB"
}


def formula_has_carbon(formula: str) -> bool:
    if not formula:
        return False
    return bool(re.search(r"(?:^|\s)C(?:\d|\s|$)", formula))


def run_mmseqs_search(query_fa: pathlib.Path, target_fa: pathlib.Path, out_prefix: pathlib.Path, cov_modes=(0, 1, 2), threads=16):
    hit_pdbs = set()
    hit_counts = {}
    for cm in cov_modes:
        out_tsv = out_prefix.parent / f"{out_prefix.name}_cm{cm}.tsv"
        tmp_dir = out_prefix.parent / f"tmp_{out_prefix.name}_cm{cm}"
        if tmp_dir.exists():
            subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        log_path = WORKDIR / "logs" / f"mmseqs_{out_prefix.name}_cm{cm}.log"
        cmd = [
            MMSEQS, "easy-search",
            str(query_fa), str(target_fa), str(out_tsv), str(tmp_dir),
            "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", str(cm),
            "-e", "1e-3", "-s", "7.5", "--alignment-mode", "3",
            "--threads", str(threads),
        ]
        with log_path.open("w", encoding="utf-8") as logf:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=True)
        subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
        cm_hits = set()
        if out_tsv.exists():
            with out_tsv.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        q = line.split("\t", 1)[0]
                        pdb = q.split("|", 1)[0].lower()
                        cm_hits.add(pdb)
                        hit_pdbs.add(pdb)
        hit_counts[f"cov_mode_{cm}_hit_pdbs"] = len(cm_hits)
    return hit_pdbs, hit_counts


def run_mmseqs_cluster(fasta_path: pathlib.Path, out_prefix: pathlib.Path, threads=16):
    tmp_dir = out_prefix.parent / f"tmp_{out_prefix.name}"
    if tmp_dir.exists():
        subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log_path = WORKDIR / "logs" / f"mmseqs_{out_prefix.name}.log"
    cmd = [
        MMSEQS, "easy-cluster",
        str(fasta_path), str(out_prefix), str(tmp_dir),
        "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", "0",
        "-s", "7.5", "--threads", str(threads),
    ]
    with log_path.open("w", encoding="utf-8") as logf:
        subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=True)
    subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
    tsv = pathlib.Path(f"{out_prefix}_cluster.tsv")
    rep_of = {}
    with tsv.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rep, mem = line.rstrip("\n").split("\t")[:2]
                rep_of[mem] = rep
    return rep_of


def load_biolip():
    biolip_by_pdb = collections.defaultdict(list)
    with gzip.open(WORKDIR / "meta/BioLiP.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 20:
                continue
            lig = p[4].strip()
            if lig in ("dna", "rna", "peptide"):
                continue
            biolip_by_pdb[p[0].lower()].append({
                "chain": p[1].strip(),
                "ccd": lig.upper(),
                "lig_chain": p[5].strip(),
                "lig_auth_seq_id": p[19].strip(),
                "has_cat": bool(p[9].strip()),
                "bs_res_count": len(p[7].split()) if p[7].strip() else 0,
                "ec": p[11].strip(),
                "uniprot": p[17].strip(),
            })
    return biolip_by_pdb


def parse_gql_entry(e: dict, biolip_by_pdb: dict, source_pool: str, stats: collections.Counter):
    pdb = e["rcsb_id"].lower()
    rel = ((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
    methods = [m.get("method", "") for m in (e.get("exptl") or [])]
    is_xray = any("X-RAY" in m.upper() for m in methods)
    is_em = any("ELECTRON MICROSCOPY" in m.upper() for m in methods)
    if not (is_xray or is_em):
        stats["drop_method"] += 1
        return None
    res_list = (e.get("rcsb_entry_info") or {}).get("resolution_combined") or []
    res = min(res_list) if res_list else None
    if res is None or (is_xray and res > 3.0) or ((not is_xray) and res > 3.5):
        stats["drop_res"] += 1
        return None
    dep_mon = (e.get("rcsb_entry_info") or {}).get("deposited_polymer_monomer_count") or 0
    if dep_mon > 4096:
        stats["drop_huge_entry"] += 1
        return None

    enz_entities = []
    all_prot_seqs = []
    for pe in (e.get("polymer_entities") or []):
        ep = pe.get("entity_poly") or {}
        if ep.get("rcsb_entity_polymer_type") != "Protein":
            continue
        seq = (ep.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
        ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid = str(ids.get("entity_id") or "")
        if seq:
            all_prot_seqs.append((eid, seq))
        rpe = pe.get("rcsb_polymer_entity") or {}
        ecs = sorted({x["id"] for x in (rpe.get("rcsb_ec_lineage") or []) if x.get("id") and "." in x["id"]})
        if not ecs:
            continue
        max_dots = max(x.count(".") for x in ecs)
        deep_ecs = [x for x in ecs if x.count(".") == max_dots]
        if 80 <= len(seq) <= 800:
            enz_entities.append({
                "entity_id": eid,
                "auth_chains": ids.get("auth_asym_ids") or [],
                "uniprot_ids": ids.get("uniprot_ids") or [],
                "seq": seq,
                "ecs": deep_ecs,
                "ec1": sorted({x.split(".")[0] for x in deep_ecs if x.split(".")[0].isdigit()}),
            })
    if not enz_entities:
        stats["drop_no_enz_chain_80_800"] += 1
        return None

    nonpoly_info = {}
    for np_e in (e.get("nonpolymer_entities") or []):
        cid = ((np_e.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("nonpolymer_comp_id") or "").upper()
        cc = ((np_e.get("nonpolymer_comp") or {}).get("chem_comp") or {})
        ci = ((np_e.get("nonpolymer_comp") or {}).get("rcsb_chem_comp_info") or {})
        if cid:
            nonpoly_info[cid] = {
                "ccd": cid,
                "name": cc.get("name") or "",
                "formula": cc.get("formula") or "",
                "heavy_atoms": ci.get("atom_count_heavy") or 0,
                "has_c": formula_has_carbon(cc.get("formula") or ""),
                "is_metal": cid in METAL_CCDS,
            }

    bl_rows = biolip_by_pdb.get(pdb, [])
    enz_auth_chains = {c for ee in enz_entities for c in ee["auth_chains"]}
    chosen_ligs = []
    source_tag = None

    if bl_rows:
        valid_bl = [r for r in bl_rows if r["chain"] in enz_auth_chains and r["ccd"] not in HARD_EXCLUDE_ALWAYS]
        seen_bl = set()
        for r in valid_bl:
            key = (r["ccd"], r["lig_chain"], r["lig_auth_seq_id"])
            if key in seen_bl:
                continue
            seen_bl.add(key)
            info = nonpoly_info.get(r["ccd"], {"ccd": r["ccd"], "heavy_atoms": 0, "has_c": False, "is_metal": r["ccd"] in METAL_CCDS, "formula": "", "name": ""})
            if info["has_c"] and info["heavy_atoms"] >= 6:
                strat = "organic_ligand"
            elif info["is_metal"] or info["heavy_atoms"] == 1:
                strat = "catalytic_metal_only"
            else:
                strat = "functional_inorganic"
            chosen_ligs.append({
                **info,
                "stratum": strat,
                "biolip": True,
                "has_cat": r["has_cat"],
                "target_chain": r["chain"],
                "lig_chain": r["lig_chain"],
                "lig_auth_seq_id": r["lig_auth_seq_id"],
                "bs_res_count": r["bs_res_count"],
            })
        if chosen_ligs:
            source_tag = "biolip2"

    # For very recent entries not yet in BioLiP2 (release >= 2025-01-01): strict rule-based organic ligand >= 8 heavy atoms
    if not chosen_ligs and rel >= "2025-01-01":
        for cid, info in nonpoly_info.items():
            if cid in ARTIFACT_NON_BIOLIP or cid in HARD_EXCLUDE_ALWAYS:
                continue
            if info["has_c"] and info["heavy_atoms"] >= 8:
                chosen_ligs.append({
                    **info,
                    "stratum": "organic_ligand",
                    "biolip": False,
                    "has_cat": False,
                    "target_chain": None,
                    "lig_chain": None,
                    "lig_auth_seq_id": None,
                    "bs_res_count": 0,
                })
        if chosen_ligs:
            source_tag = "rcsb_rule_organic"

    if not chosen_ligs:
        stats["drop_no_valid_ligand"] += 1
        return None

    def lig_rank(l):
        s_ord = {"organic_ligand": 3, "functional_inorganic": 2, "catalytic_metal_only": 1}[l["stratum"]]
        size_ok = 1 if (10 <= l["heavy_atoms"] <= 75) else 0
        pdb3 = 1 if len(l["ccd"]) <= 3 else 0
        return (s_ord, int(l["biolip"]), int(l["has_cat"]), size_ok, pdb3, min(l["heavy_atoms"], 80))

    chosen_ligs.sort(key=lig_rank, reverse=True)
    best_lig = chosen_ligs[0]
    stats["pass_metadata"] += 1
    stats[f"src_{source_tag}"] += 1
    return {
        "pdb_id": pdb,
        "release_date": rel,
        "method": "X-RAY" if is_xray else "EM",
        "resolution": res,
        "dep_monomers": dep_mon,
        "source_pool": source_pool,
        "source_tag": source_tag,
        "best_lig": best_lig,
        "all_valid_ligs": chosen_ligs[:8],
        "enz_entities": enz_entities,
        "all_prot_seqs": all_prot_seqs,
    }


def main():
    t0 = time.monotonic()
    srv_sets = json.loads((WORKDIR / "meta/server_pdb_sets.json").read_text(encoding="utf-8"))
    rcsb_lists = json.loads((WORKDIR / "meta/rcsb_id_lists_20261130.json").read_text(encoding="utf-8"))

    gen50k_pdbs = {x.lower() for x in srv_sets["general_50k_pdbs"]}
    exist35_pdbs = {x.lower() for x in srv_sets["existing_enz_5044_pdbs"]}
    val128_pdbs = {x.lower() for x in srv_sets["val_128_pdbs"]}
    oldtest140_pdbs = {x.lower() for x in srv_sets["old_test_140_pdbs"]}
    gap_all_pdbs = {x.lower() for x in rcsb_lists["gap_20221217_20250731_all_pdbs"]}

    print("Loading BioLiP2...", flush=True)
    biolip_by_pdb = load_biolip()
    print(f"BioLiP2 loaded ({len(biolip_by_pdb)} PDBs, {time.monotonic()-t0:.1f}s)", flush=True)

    # =========================================================================
    # STEP 1: Build FULL historical sequence reference (pre-2025-08-01) for new temporal test isolation
    # =========================================================================
    ref_hist_fa = WORKDIR / "mmseqs/ref_all_history_pre202508.fasta"
    print("Building full pre-2025-08-01 historical reference FASTA...", flush=True)
    seq_count = 0
    with ref_hist_fa.open("w", encoding="utf-8") as fout:
        # 1a. known_refs.fasta (111,421 pre-2022-12 + existing train/val/test)
        for line in KNOWN_REFS_FASTA.open("r", encoding="utf-8"):
            fout.write(line)
            if line.startswith(">"):
                seq_count += 1
        # 1b. protected_chains.fasta (6,315 observed seqs of 128 val + 140 old test + 5044 enz)
        for line in (TWO_STAGE_DIR / "protected_chains.fasta").open("r", encoding="utf-8"):
            if line.startswith(">"):
                fout.write(f">prot_{line[1:]}")
                seq_count += 1
            else:
                fout.write(line)
        # 1c. ALL 39,902 PDBs in 2022-12-17..2025-07-31
        gap_seqs_added = 0
        with (WORKDIR / "meta/gql_gap_all_seqs.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                pdb = e["rcsb_id"].lower()
                for pe in (e.get("polymer_entities") or []):
                    ep = pe.get("entity_poly") or {}
                    if ep.get("rcsb_entity_polymer_type") != "Protein":
                        continue
                    seq = (ep.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
                    eid = ((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("entity_id") or "")
                    if len(seq) >= 20:
                        fout.write(f">gap_{pdb}|{eid}\n{seq}\n")
                        gap_seqs_added += 1
                        seq_count += 1
        # 1d. ALL sequences from pool73k (covers any pre-2022-12 PDB not in known_refs)
        pool73_seqs_added = 0
        with (WORKDIR / "meta/gql_pool73k.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                pdb = e["rcsb_id"].lower()
                for pe in (e.get("polymer_entities") or []):
                    ep = pe.get("entity_poly") or {}
                    if ep.get("rcsb_entity_polymer_type") != "Protein":
                        continue
                    seq = (ep.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip()
                    eid = ((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("entity_id") or "")
                    if len(seq) >= 20:
                        fout.write(f">p73_{pdb}|{eid}\n{seq}\n")
                        pool73_seqs_added += 1
                        seq_count += 1
        # 1e. Observed unique sequences of the frozen 50k general pool
        gen50k_keys = {json.loads(l)["key"] for l in (PLANA_DIR / "train_general.jsonl").read_text().splitlines() if l.strip()}
        obs_needed = set()
        with (TWO_STAGE_DIR / "observed_chains.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["key"] in gen50k_keys:
                    obs_needed.update(r["chains"])
        gen50k_seqs_added = 0
        cur_id, cur_seq = None, []
        with (TWO_STAGE_DIR / "observed_unique.fasta").open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(">"):
                    if cur_id in obs_needed:
                        s = "".join(cur_seq)
                        if len(s) >= 20:
                            fout.write(f">g50k_{cur_id[:16]}\n{s}\n")
                            gen50k_seqs_added += 1
                            seq_count += 1
                    cur_id = line[1:].strip()
                    cur_seq = []
                else:
                    cur_seq.append(line.strip())
            if cur_id in obs_needed:
                s = "".join(cur_seq)
                if len(s) >= 20:
                    fout.write(f">g50k_{cur_id[:16]}\n{s}\n")
                    gen50k_seqs_added += 1
                    seq_count += 1

    print(f"Built ref_all_history_pre202508.fasta: {seq_count} total seqs (gap={gap_seqs_added}, pool73k={pool73_seqs_added}, gen50k_obs={gen50k_seqs_added})", flush=True)

    # =========================================================================
    # STEP 2: Parse all 3 GraphQL enzyme sources with unified metadata + BioLiP2 gate
    # =========================================================================
    funnel = {}
    post_cands = []
    st_post = collections.Counter()
    with (WORKDIR / "meta/gql_post202508_enzymes.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            st_post["raw"] += 1
            rel = ((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
            if rel < "2025-08-01":
                st_post["drop_date"] += 1
                continue
            c = parse_gql_entry(e, biolip_by_pdb, "post202508", st_post)
            if c:
                post_cands.append(c)
    funnel["post202508"] = dict(st_post)

    gap_cands = []
    st_gap = collections.Counter()
    with (WORKDIR / "meta/gql_gap_enzymes.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            st_gap["raw"] += 1
            c = parse_gql_entry(e, biolip_by_pdb, "gap_20221217_20250731", st_gap)
            if c:
                gap_cands.append(c)
    funnel["gap_enzymes"] = dict(st_gap)

    pool_cands = []
    st_pool = collections.Counter()
    with (WORKDIR / "meta/gql_pool73k.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            st_pool["raw"] += 1
            pdb = e["rcsb_id"].lower()
            src = "existing_5044_cleaned" if pdb in exist35_pdbs else "server_pool_mined"
            c = parse_gql_entry(e, biolip_by_pdb, src, st_pool)
            if c:
                pool_cands.append(c)
    funnel["pool73k"] = dict(st_pool)
    print("Metadata filter funnel:", json.dumps(funnel, indent=2), flush=True)

    # =========================================================================
    # STEP 3: Screen post-2025-08 candidates vs FULL historical reference (cov-mode 0, 1, 2)
    # =========================================================================
    all_hist_pdbs = gen50k_pdbs | exist35_pdbs | val128_pdbs | oldtest140_pdbs | gap_all_pdbs
    post_non_hist_id = [c for c in post_cands if c["pdb_id"] not in all_hist_pdbs]
    post_q_fa = WORKDIR / "mmseqs/post202508_full_query.fasta"
    with post_q_fa.open("w", encoding="utf-8") as fout:
        for c in post_non_hist_id:
            for eid, seq in c["all_prot_seqs"]:
                if len(seq) >= 20:
                    fout.write(f">{c['pdb_id']}|{eid}\n{seq}\n")

    print(f"Screening {len(post_non_hist_id)} post-2025-08 enzyme PDBs against full pre-2025-08 history (cov-mode 0,1,2)...", flush=True)
    hist_hits, hist_hit_stats = run_mmseqs_search(post_q_fa, ref_hist_fa, WORKDIR / "mmseqs/post2025_vs_allhist", cov_modes=(0, 1, 2))
    novel_post = [c for c in post_non_hist_id if c["pdb_id"] not in hist_hits]
    print(f"Truly novel post-2025-08 enzyme PDBs (0 hits vs ALL pre-2025-08 history): {len(novel_post)} (hit stats={hist_hit_stats})", flush=True)

    # Cluster all chains of truly novel post-2025-08 PDBs into connected-component 30% families
    novel_fa = WORKDIR / "mmseqs/novel_post202508.fasta"
    with novel_fa.open("w", encoding="utf-8") as fout:
        for c in novel_post:
            for eid, seq in c["all_prot_seqs"]:
                if len(seq) >= 20:
                    fout.write(f">{c['pdb_id']}|{eid}\n{seq}\n")
    novel_rep_of = run_mmseqs_cluster(novel_fa, WORKDIR / "mmseqs/novel_post202508_c30")

    # Union-Find to group PDBs sharing ANY 30% chain cluster into the same family
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    rep_to_pdbs = collections.defaultdict(list)
    for mem, rep in novel_rep_of.items():
        pdb = mem.split("|", 1)[0]
        rep_to_pdbs[rep].append(pdb)
    for pdbs in rep_to_pdbs.values():
        for p in pdbs[1:]:
            union(pdbs[0], p)

    fam_to_cands = collections.defaultdict(list)
    for c in novel_post:
        fam_to_cands[find(c["pdb_id"])].append(c)

    print(f"Truly novel post-2025-08 independent 30% families: {len(fam_to_cands)} (across {len(novel_post)} PDBs)", flush=True)

    # Rank each PDB inside a novel family for test-set suitability:
    # Prefer: 3-char CCD (PDB-compatible!), organic_ligand, BioLiP2 confirmed, X-ray, high resolution, 10..75 heavy atoms, no X in enz seq
    def test_cand_score(c):
        bl = c["best_lig"]
        ccd3 = 1 if len(bl["ccd"]) <= 3 else 0
        org = 2 if bl["stratum"] == "organic_ligand" else (1 if bl["stratum"] == "functional_inorganic" else 0)
        size_ok = 1 if (8 <= bl["heavy_atoms"] <= 80) else 0
        no_x = 1 if any("X" not in ee["seq"] for ee in c["enz_entities"]) else 0
        xray = 1 if c["method"] == "X-RAY" else 0
        res = c["resolution"] if c["resolution"] is not None else 9.9
        return (ccd3, org, no_x, int(bl["biolip"]), size_ok, xray, -res, c["pdb_id"])

    # Select best representative + up to 2 fallback PDBs per novel family (in case member 0 fails gemmi assembly/contact check)
    test_fam_reps = []
    for fam_id, members in sorted(fam_to_cands.items()):
        members.sort(key=test_cand_score, reverse=True)
        rep = dict(members[0])
        rep["cluster_rep"] = fam_id
        rep["family_size"] = len(members)
        rep["family_pdbs"] = sorted(m["pdb_id"] for m in members)
        rep["fallback_members"] = [m for m in members[1:3] if len(m["best_lig"]["ccd"]) <= 3]
        test_fam_reps.append(rep)

    # Partition novel families:
    # Reserve ALL 3-char-CCD organic/inorganic novel families (capped at 35 per EC1 for EC 1-3 so test set is balanced, keeping ALL EC 4-7!)
    # Wait: let's see how many novel families exist per EC1!
    fam_ec1 = collections.Counter()
    fam_strat = collections.Counter()
    for r in test_fam_reps:
        fam_strat[r["best_lig"]["stratum"]] += 1
        ec1s = sorted({k for ee in r["enz_entities"] for k in ee["ec1"]})
        fam_ec1[ec1s[0] if ec1s else "other"] += 1
    print("All novel post-2025-08 families by primary EC1:", dict(sorted(fam_ec1.items())), flush=True)
    print("All novel post-2025-08 families by best stratum:", dict(fam_strat), flush=True)

    # Select balanced test families: keep ALL eligible EC 4, 5, 6, 7 families, and up to 40 each of EC 1, 2, 3
    # (prioritizing 3-char CCD organic_ligand so gemmi test-builder hits >= 100-150 clean organic test enzymes + balanced EC 1-7!)
    by_ec1 = collections.defaultdict(list)
    for r in test_fam_reps:
        ec1s = sorted({k for ee in r["enz_entities"] for k in ee["ec1"]})
        # Assign rarest EC1 first if multi-EC (e.g. EC 7 > 6 > 5 > 4 > 1 > 2 > 3)
        prio = {"7": 0, "6": 1, "5": 2, "4": 3, "1": 4, "2": 5, "3": 6}
        ec1s.sort(key=lambda x: prio.get(x, 9))
        primary_ec1 = ec1s[0] if ec1s else "other"
        r["primary_ec1"] = primary_ec1
        by_ec1[primary_ec1].append(r)

    ec_test_cap = {"1": 40, "2": 45, "3": 45, "4": 999, "5": 999, "6": 999, "7": 999}
    selected_test_fams = []
    reserved_test_fam_ids = set()
    for ec1, rows in sorted(by_ec1.items()):
        rows.sort(key=test_cand_score, reverse=True)
        # Keep only PDB-3char compatible organic/functional_inorganic/metal candidates for test
        eligible = [r for r in rows if len(r["best_lig"]["ccd"]) <= 3]
        picked = eligible[:ec_test_cap.get(ec1, 30)]
        for r in picked:
            selected_test_fams.append(r)
            reserved_test_fam_ids.add(r["cluster_rep"])

    # Blacklist ALL PDBs and ALL chains belonging to ANY reserved test family!
    test_family_pdbs = set()
    for fid in reserved_test_fam_ids:
        for m in fam_to_cands[fid]:
            test_family_pdbs.add(m["pdb_id"])

    print(f"Reserved {len(selected_test_fams)} independent novel families ({len(test_family_pdbs)} total PDBs in those families) for new_temporal_enzyme_test", flush=True)
    (WORKDIR / "meta/new_test_candidates_selected.json").write_text(json.dumps(selected_test_fams), encoding="utf-8")

    # =========================================================================
    # STEP 4: Build Protected Evaluation FASTA (128 val + 140 old test + ALL reserved new_test families)
    # =========================================================================
    prot_eval_fa = WORKDIR / "mmseqs/protected_eval_all.fasta"
    val_test_pdbs = val128_pdbs | oldtest140_pdbs | test_family_pdbs
    eval_seq_cnt = 0
    covered_val = set()
    covered_oldtest = set()
    with prot_eval_fa.open("w", encoding="utf-8") as fout:
        for fn in ("scoring_references_enzyme.jsonl", "scoring_references_nonenzyme.jsonl"):
            for line in (PLANA_DIR / fn).read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                seq = r.get("native_sequence") or ""
                if len(seq) >= 20:
                    fout.write(f">oldtest_{r['key']}\n{seq}\n")
                    covered_oldtest.add(r["key"][:4].lower())
                    eval_seq_cnt += 1
        import sys as _sys
        _sys.path.insert(0, "/data/lyzhao/projects/LigandChorus")
        import numpy as np
        from ligandchorus.records import RecordStore
        AA_ARR = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWYX", dtype="S1")
        val_manifest = PLANA_DIR / "validation_structures.jsonl"
        store = RecordStore(val_manifest, pathlib.Path("/data_raid/yxhuang/ligandmpnn_formal_abc/data"))
        for line in val_manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rec = store.read(row)
            for cl in np.unique(rec["chain_labels"]):
                seq = AA_ARR[rec["S"][rec["chain_labels"] == cl]].tobytes().decode().replace("X", "")
                if len(seq) >= 20:
                    fout.write(f">val_{row['key']}_c{int(cl)}\n{seq}\n")
                    covered_val.add(row["pdb_id"].lower())
                    eval_seq_cnt += 1
        cur_hdr, cur_buf = None, []
        def flush_kr():
            nonlocal eval_seq_cnt
            if cur_hdr is not None:
                p4 = cur_hdr[:4].lower()
                if p4 in val128_pdbs or p4 in oldtest140_pdbs:
                    s = "".join(cur_buf)
                    if len(s) >= 20:
                        fout.write(f">kr_{cur_hdr}\n{s}\n")
                        eval_seq_cnt += 1
        with KNOWN_REFS_FASTA.open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(">"):
                    flush_kr()
                    cur_hdr = line[1:].strip().split()[0]
                    cur_buf = []
                else:
                    cur_buf.append(line.strip())
            flush_kr()
        for fid in reserved_test_fam_ids:
            for m in fam_to_cands[fid]:
                for eid, seq in m["all_prot_seqs"]:
                    if len(seq) >= 20:
                        fout.write(f">newtest_{m['pdb_id']}|{eid}\n{seq}\n")
                        eval_seq_cnt += 1

    assert covered_val == val128_pdbs, f"Missing val PDBs in protected_eval: {val128_pdbs - covered_val}"
    assert covered_oldtest == oldtest140_pdbs, f"Missing oldtest PDBs in protected_eval: {oldtest140_pdbs - covered_oldtest}"
    print(f"Built protected_eval_all.fasta: {eval_seq_cnt} sequences (100% of 128 val + 140 old test + {len(test_family_pdbs)} new_test family PDBs)", flush=True)

    # =========================================================================
    # STEP 5: Merge & Deduplicate ALL Training Candidates, Enforce PDB + MMseqs2 Isolation
    # =========================================================================
    # Priority when same PDB appears in multiple GraphQL pulls: post202508 > gap > existing_5044 > server_pool_mined
    merged_by_pdb = {}
    for src_list in (pool_cands, gap_cands, post_cands):
        for c in src_list:
            pdb = c["pdb_id"]
            if pdb in gen50k_pdbs or pdb in val_test_pdbs:
                continue
            prev = merged_by_pdb.get(pdb)
            if prev is None or (prev["source_pool"] == "server_pool_mined" and c["source_pool"] != "server_pool_mined"):
                merged_by_pdb[pdb] = c

    train_pre_mmseqs = list(merged_by_pdb.values())
    print(f"Merged unique training candidate PDBs (disjoint from 50k general + val + old/new test): {len(train_pre_mmseqs)}", flush=True)

    train_q_fa = WORKDIR / "mmseqs/train_v2_query.fasta"
    with train_q_fa.open("w", encoding="utf-8") as fout:
        for c in train_pre_mmseqs:
            for eid, seq in c["all_prot_seqs"]:
                if len(seq) >= 20:
                    fout.write(f">{c['pdb_id']}|{eid}\n{seq}\n")

    print("Screening training candidates against protected_eval_all.fasta (cov-mode 0, 1, 2)...", flush=True)
    eval_hits, eval_hit_stats = run_mmseqs_search(train_q_fa, prot_eval_fa, WORKDIR / "mmseqs/train_vs_eval", cov_modes=(0, 1, 2))
    train_isolated = [c for c in train_pre_mmseqs if c["pdb_id"] not in eval_hits]
    print(f"Training PDBs surviving strict 30%/80% isolation from ALL eval sets: {len(train_isolated)} / {len(train_pre_mmseqs)} ({eval_hit_stats})", flush=True)

    # =========================================================================
    # STEP 6: Cluster Isolated Training PDBs at 30% Identity & Apply Diversity-Aware Cluster Capping
    # =========================================================================
    train_iso_fa = WORKDIR / "mmseqs/train_v2_isolated_enz.fasta"
    with train_iso_fa.open("w", encoding="utf-8") as fout:
        for c in train_isolated:
            # Primary enzyme chain sequence (longest EC chain in 80-800)
            ee = max(c["enz_entities"], key=lambda x: len(x["seq"]))
            fout.write(f">{c['pdb_id']}\n{ee['seq']}\n")

    print(f"Clustering {len(train_isolated)} isolated training enzyme PDBs at 30% identity...", flush=True)
    train_rep_of = run_mmseqs_cluster(train_iso_fa, WORKDIR / "mmseqs/train_v2_c30")

    clusters = collections.defaultdict(list)
    for c in train_isolated:
        rep = train_rep_of.get(c["pdb_id"], c["pdb_id"])
        c["cluster_rep"] = rep
        clusters[rep].append(c)

    # Count raw EC1 distribution across clusters
    cl_ec1 = collections.Counter()
    for rep, members in clusters.items():
        ec1s = sorted({k for m in members for ee in m["enz_entities"] for k in ee["ec1"]})
        cl_ec1[ec1s[0] if ec1s else "other"] += 1
    print(f"Isolated training 30% clusters: {len(clusters)}; by primary EC1: {dict(sorted(cl_ec1.items()))}", flush=True)

    # Diversity-aware cluster capping:
    # - Max 1 assembly per PDB (enforced by deduplicating by PDB)
    # - Cap per 30% cluster: max 3 PDBs for EC 1-3, max 4 PDBs for rarer EC 4-7 (so EC 4-7 gets richer structural/ligand coverage)
    # - Within each cluster, greedily prioritize DISTINCT ligand CCDs first, then organic > functional_inorganic > catalytic_metal,
    #   then M-CSA catalytic annotation, BioLiP2 confirmation, X-ray resolution!
    def train_rank(c):
        bl = c["best_lig"]
        s_ord = {"organic_ligand": 3, "functional_inorganic": 2, "catalytic_metal_only": 1}[bl["stratum"]]
        size_ok = 1 if (10 <= bl["heavy_atoms"] <= 75) else 0
        xray = 1 if c["method"] == "X-RAY" else 0
        res = c["resolution"] if c["resolution"] is not None else 9.9
        return (s_ord, int(bl["has_cat"]), int(bl["biolip"]), size_ok, xray, -res, c["pdb_id"])

    selected_train = []
    sel_ec1 = collections.Counter()
    sel_strat = collections.Counter()
    sel_src = collections.Counter()
    for rep, members in sorted(clusters.items()):
        members.sort(key=train_rank, reverse=True)
        ec1s = {k for m in members for ee in m["enz_entities"] for k in ee["ec1"]}
        cap = 4 if any(x in ("4", "5", "6", "7") for x in ec1s) else 3
        picked = []
        used_ccds = set()
        # Pass 1: distinct ligand CCDs
        for m in members:
            if len(picked) >= cap:
                break
            ccd = m["best_lig"]["ccd"]
            if ccd not in used_ccds:
                picked.append(m)
                used_ccds.add(ccd)
        # Pass 2: fill remaining slots up to cap with highest quality
        picked_ids = {m["pdb_id"] for m in picked}
        for m in members:
            if len(picked) >= cap:
                break
            if m["pdb_id"] not in picked_ids:
                picked.append(m)
                picked_ids.add(m["pdb_id"])
        for m in picked:
            selected_train.append(m)
            sel_strat[m["best_lig"]["stratum"]] += 1
            sel_src[m["source_pool"]] += 1
            for k in sorted({x for ee in m["enz_entities"] for x in ee["ec1"]}):
                sel_ec1[k] += 1

    print(f"Selected training candidates after cluster capping: {len(selected_train)} PDBs across {len(clusters)} 30% clusters", flush=True)
    print("  By stratum:", dict(sel_strat), flush=True)
    print("  By source_pool:", dict(sel_src), flush=True)
    print("  By EC1 (multi-label):", dict(sorted(sel_ec1.items())), flush=True)

    (WORKDIR / "meta/train_v2_candidates_selected.json").write_text(json.dumps(selected_train), encoding="utf-8")

    stage2_summary = {
        "metadata_funnel": funnel,
        "ref_all_history_seqs": seq_count,
        "post202508_vs_all_history": {
            "eligible_after_meta_and_id": len(post_non_hist_id),
            **hist_hit_stats,
            "truly_novel_pdbs": len(novel_post),
            "truly_novel_30pct_families": len(fam_to_cands),
            "novel_families_by_primary_ec1": dict(sorted(fam_ec1.items())),
            "novel_families_by_stratum": dict(fam_strat),
            "reserved_test_families": len(selected_test_fams),
            "reserved_test_family_total_pdbs": len(test_family_pdbs),
        },
        "train_v2_selection": {
            "merged_disjoint_pdbs": len(train_pre_mmseqs),
            **eval_hit_stats,
            "isolated_pdbs": len(train_isolated),
            "isolated_30pct_clusters": len(clusters),
            "selected_after_cluster_cap": len(selected_train),
            "selected_by_stratum": dict(sel_strat),
            "selected_by_source_pool": dict(sel_src),
            "selected_by_ec1": dict(sorted(sel_ec1.items())),
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (WORKDIR / "manifests/stage2_funnel.json").write_text(json.dumps(stage2_summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 2 COMPLETE ===", flush=True)
    print(json.dumps(stage2_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
