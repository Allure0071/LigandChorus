#!/usr/bin/env python3
"""Stage 5 Step 2: Filter V3+V4 (<2025-08, -Cat190, -Rare12 & donor cascades) and stream-pack V4 MmapPool."""
import collections
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213")
V3_ROOT = pathlib.Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
V3_MMAP = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634")
V3_RICH_META = V3_ROOT / "manifests/train_enzyme_v3_metadata.jsonl"
OUT_MMAP = pathlib.Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v4_pre202508")
MAN_DIR = ROOT / "manifests"
ST5 = ROOT / "stage5"
TMP = ROOT / "tmp/stage5_tmp"
TMP.mkdir(parents=True, exist_ok=True)
MAN_DIR.mkdir(parents=True, exist_ok=True)

MMSEQS = "/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs"
PROT_FA = ROOT / "tmp/protected_strict_v3plus.fasta"
V3_OBS_FA = V3_ROOT / "audit_stage4/audit_train_v3_observed.fasta"
NEW_OBS_FA = ROOT / "tmp/stage4_tmp/v4_new_observed_chains.fasta"

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"


def decode_seq(arr: np.ndarray) -> str:
    return "".join(AA_LIST[i] if 0 <= int(i) < 20 else "X" for i in arr)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_mmseqs_3mode(q_fa: pathlib.Path, t_fa: pathlib.Path, tag: str, min_id: float = 0.3) -> set[str]:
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
    rcsb_meta = json.loads((ST5 / "rcsb_release_dates.json").read_text(encoding="utf-8"))
    rare12_c30s = set(json.loads((ST5 / "rare12_c30_ids.json").read_text(encoding="utf-8")))
    rare12_panel = [json.loads(l) for l in (MAN_DIR / "test_v4_rare12_panel.jsonl").open(encoding="utf-8") if l.strip()]
    s4_sum = json.loads((ROOT / "stage4_presplit/v4_presplit_summary.json").read_text(encoding="utf-8"))
    cat190_keys = set(s4_sum["v3_existing_vs_catinpaint48_hits"])

    # Decode observed sequences of the 12 newly built T1 test cases for strict 3-mode MMseqs2 exclusion
    rare12_fa = TMP / "rare12_observed_allchains.fasta"
    with rare12_fa.open("w", encoding="utf-8") as fout:
        for r in rare12_panel:
            z = np.load(r["native_eval_npz"], allow_pickle=False)
            S = z["S"]
            cl = z["chain_labels"]
            for ch in sorted(set(int(c) for c in cl.tolist())):
                idx = np.where(cl == ch)[0]
                if len(idx) >= 30:
                    fout.write(f">RARE12_{r['key']}|{ch}\n{decode_seq(S[idx])}\n")

    # Save extended 7-set protected FASTA (6 protected sets + Rare12) for Stage 5 final audit
    prot7_fa = ROOT / "tmp/protected_strict_v4_all7.fasta"
    prot7_fa.write_text(
        PROT_FA.read_text(encoding="utf-8", errors="replace") + "\n" + rare12_fa.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    v3_hit_prot7 = run_mmseqs_3mode(V3_OBS_FA, prot7_fa, "v3_obs_vs_prot7", 0.3)
    new_hit_rare12 = run_mmseqs_3mode(NEW_OBS_FA, rare12_fa, "new_obs_vs_rare12", 0.3)
    print(f"Observed MMseqs2 hits against Prot7/Rare12: V3={len(v3_hit_prot7)}, V4_new={len(new_hit_rare12)}", flush=True)

    # Protected PDBs union (6 sets + Rare12 + CatInpaint-48) to catch any protected Tier-2 donor PDB
    prot_json = json.loads((V3_ROOT / "manifests_stage1/protected_eval_ONLY_pdbs_v3.json").read_text(encoding="utf-8"))
    prot_pdbs_all = set()
    if isinstance(prot_json, list):
        prot_pdbs_all.update(str(x)[:4].lower() for x in prot_json)
    elif isinstance(prot_json, dict):
        for v in prot_json.values():
            if isinstance(v, list):
                prot_pdbs_all.update(str(x)[:4].lower() for x in v)
    for r in rare12_panel:
        prot_pdbs_all.add(str(r["pdb_id"]).lower()[:4])
    for x in json.loads((ROOT / "meta/catinpaint_48.json").read_text(encoding="utf-8")).get("per_enzyme", []):
        if x.get("key"):
            prot_pdbs_all.add(str(x["key"])[:4].lower())

    # Unified cluster mapping
    m_to_c30 = {}
    for l in (ROOT / "tmp/u_c30_cluster.tsv").open(encoding="utf-8"):
        p = l.strip().split("\t")
        if len(p) >= 2:
            m_to_c30[p[1]] = p[0]

    # Load V3 metadata + rich metadata
    v3_mmap_meta = [json.loads(l) for l in (V3_MMAP / "meta.jsonl").open(encoding="utf-8") if l.strip()]
    v3_rich = {}
    for l in V3_RICH_META.open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v3_rich[r["key"]] = r

    # Identify bad Tier-1 PDBs (post-2025-07-31, missing date, cat190, rare12)
    bad_v3_pdbs = set()
    bad_v3_keys = set()
    v3_reason = collections.Counter()

    for r in v3_mmap_meta:
        k = r["key"]
        rich = v3_rich.get(k, r)
        if k in cat190_keys:
            bad_v3_keys.add(k)
            v3_reason["cat190"] += 1
            if int(r["tier"]) == 1 and r.get("pdb_id"):
                bad_v3_pdbs.add(str(r["pdb_id"]).lower()[:4])
        if k in v3_hit_prot7:
            bad_v3_keys.add(k)
            v3_reason["hit_prot7"] += 1
            if int(r["tier"]) == 1 and r.get("pdb_id"):
                bad_v3_pdbs.add(str(r["pdb_id"]).lower()[:4])
        if int(r["tier"]) == 1:
            pid = str(r.get("pdb_id") or rich.get("pdb_id") or "").lower()[:4]
            d = str(r.get("release_date") or "") or rcsb_meta.get(pid, {}).get("release_date", "")
            if not d or d > "2025-07-31":
                bad_v3_keys.add(k)
                v3_reason["post_20250731_or_nodate_t1"] += 1
                if pid:
                    bad_v3_pdbs.add(pid)

    # Also check V3 Tier-2 donor_pdbs / donor_key cascade
    for r in v3_mmap_meta:
        k = r["key"]
        if k in bad_v3_keys or int(r["tier"]) != 2:
            continue
        rich = v3_rich.get(k, r)
        dk = str(rich.get("donor_key") or "")
        dps = [str(x).lower()[:4] for x in (rich.get("donor_pdbs") or [])]
        bad_donor = (dk in bad_v3_keys) or any((dp in bad_v3_pdbs or dp in prot_pdbs_all) for dp in dps)
        if not bad_donor:
            for dp in dps:
                dd = rcsb_meta.get(dp, {}).get("release_date", "")
                if not dd or dd > "2025-07-31":
                    bad_donor = True
                    break
        if bad_donor:
            bad_v3_keys.add(k)
            v3_reason["v3_t2_bad_donor_cascade"] += 1

    # Load V4 new clean rows & filter strict <= 2025-07-31 + Rare12 + donor cascades
    v4_new = [json.loads(l) for l in (ROOT / "stage4_presplit/v4_new_clean_manifest.jsonl").open(encoding="utf-8") if l.strip()]
    bad_new_keys = set()
    bad_new_pdbs = set()
    new_reason = collections.Counter()

    for r in v4_new:
        k = r["key"]
        if r["c30_id"] in rare12_c30s or k in new_hit_rare12 or r["id"] in new_hit_rare12:
            bad_new_keys.add(k)
            new_reason["rare12_fam_or_hit"] += 1
            if int(r["tier"]) == 1:
                bad_new_pdbs.add(str(r["pdb_id"]).lower()[:4])
        if int(r["tier"]) == 1:
            pid = str(r["pdb_id"]).lower()[:4]
            d = rcsb_meta.get(pid, {}).get("release_date", "")
            if not d or d > "2025-07-31":
                bad_new_keys.add(k)
                bad_new_pdbs.add(pid)
                new_reason["post_20250731_or_nodate_t1"] += 1

    for r in v4_new:
        k = r["key"]
        if k in bad_new_keys or int(r["tier"]) != 2:
            continue
        dk = str(r.get("donor_key") or "")
        dk_norm = f"NEWT1_{dk[3:]}" if dk.startswith("T1_") else dk
        dps = [str(x).lower()[:4] for x in (r.get("donor_pdbs") or [])]
        bad_donor = (
            (dk in bad_v3_keys) or (dk in bad_new_keys) or (dk_norm in bad_new_keys)
            or any((dp in bad_v3_pdbs or dp in bad_new_pdbs or dp in prot_pdbs_all) for dp in dps)
        )
        if not bad_donor:
            for dp in dps:
                dd = rcsb_meta.get(dp, {}).get("release_date", "")
                if not dd or dd > "2025-07-31":
                    bad_donor = True
                    break
        if bad_donor:
            bad_new_keys.add(k)
            new_reason["new_t2_bad_donor_cascade"] += 1

    kept_v3_idx = [i for i, r in enumerate(v3_mmap_meta) if r["key"] not in bad_v3_keys]
    kept_new_rows = [r for r in v4_new if r["key"] not in bad_new_keys]
    print(f"V3 kept: {len(kept_v3_idx):,}/{len(v3_mmap_meta):,} (removed {dict(v3_reason)})", flush=True)
    print(f"V4 new kept: {len(kept_new_rows):,}/{len(v4_new):,} (removed {dict(new_reason)})", flush=True)

    # Stream-write 10-file MmapPool
    OUT_MMAP.mkdir(parents=True, exist_ok=True)
    v3_off = np.load(V3_MMAP / "offsets.npy")
    v3_L, v3_A = int(v3_off[-1, 0]), int(v3_off[-1, 1])
    v3_X = np.memmap(V3_MMAP / "X.bin", dtype=np.float32, mode="r", shape=(v3_L, 4, 3))
    v3_S = np.memmap(V3_MMAP / "S.bin", dtype=np.int8, mode="r", shape=(v3_L,))
    v3_rm = np.memmap(V3_MMAP / "residue_mask.bin", dtype=np.uint8, mode="r", shape=(v3_L,))
    v3_cl = np.memmap(V3_MMAP / "chain_labels.bin", dtype=np.int16, mode="r", shape=(v3_L,))
    v3_lm = np.memmap(V3_MMAP / "loss_mask.bin", dtype=np.uint8, mode="r", shape=(v3_L,))
    v3_Y = np.memmap(V3_MMAP / "Y.bin", dtype=np.float32, mode="r", shape=(v3_A, 3))
    v3_Yt = np.memmap(V3_MMAP / "Y_t.bin", dtype=np.uint8, mode="r", shape=(v3_A,))

    fX = (OUT_MMAP / "X.bin").open("wb")
    fS = (OUT_MMAP / "S.bin").open("wb")
    frm = (OUT_MMAP / "residue_mask.bin").open("wb")
    fcl = (OUT_MMAP / "chain_labels.bin").open("wb")
    flm = (OUT_MMAP / "loss_mask.bin").open("wb")
    fY = (OUT_MMAP / "Y.bin").open("wb")
    fYt = (OUT_MMAP / "Y_t.bin").open("wb")
    fmeta = (OUT_MMAP / "meta.jsonl").open("w", encoding="utf-8")
    frich = (MAN_DIR / "train_enzyme_v4_metadata.jsonl").open("w", encoding="utf-8")

    offsets = [(0, 0)]
    cur_L = 0
    cur_A = 0
    tier_cnt = collections.Counter()
    mod_cnt = collections.Counter()
    ec_cnt = collections.Counter()
    unified_fams = set()

    # 1. Copy kept V3 entries (backfilling exact release_date on Tier-1)
    for idx in kept_v3_idx:
        r = dict(v3_mmap_meta[idx])
        rich = dict(v3_rich.get(r["key"], r))
        if int(r["tier"]) == 1 and r.get("pdb_id"):
            pid = str(r["pdb_id"]).lower()[:4]
            if not r.get("release_date") and pid in rcsb_meta:
                r["release_date"] = rcsb_meta[pid]["release_date"]
                rich["release_date"] = rcsb_meta[pid]["release_date"]
        ucid = m_to_c30.get(f"OLD_{r['key']}", r.get("c30_id", ""))
        r["unified_c30_id"] = ucid
        unified_fams.add(ucid)

        r0, a0 = int(v3_off[idx, 0]), int(v3_off[idx, 1])
        r1, a1 = int(v3_off[idx + 1, 0]), int(v3_off[idx + 1, 1])
        fX.write(np.asarray(v3_X[r0:r1], dtype=np.float32).tobytes())
        fS.write(np.asarray(v3_S[r0:r1], dtype=np.int8).tobytes())
        frm.write(np.asarray(v3_rm[r0:r1], dtype=np.uint8).tobytes())
        fcl.write(np.asarray(v3_cl[r0:r1], dtype=np.int16).tobytes())
        flm.write(np.asarray(v3_lm[r0:r1], dtype=np.uint8).tobytes())
        fY.write(np.asarray(v3_Y[a0:a1], dtype=np.float32).tobytes())
        fYt.write(np.asarray(v3_Yt[a0:a1], dtype=np.uint8).tobytes())

        cur_L += (r1 - r0)
        cur_A += (a1 - a0)
        offsets.append((cur_L, cur_A))
        tier_cnt[int(r["tier"])] += 1
        mod_cnt[str(r.get("modality") or "")] += 1
        ec_cnt[str(r.get("ec1") or "")] += 1
        fmeta.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        frich.write(json.dumps(rich, ensure_ascii=False, separators=(",", ":")) + "\n")

    # 2. Append kept V4 new entries
    for r_in in kept_new_rows:
        z = np.load(ROOT / r_in["npz_relpath"], allow_pickle=False)
        X = z["X"].astype(np.float32)
        S = z["S"].astype(np.int8)
        rm = (z["residue_mask"] > 0.5).astype(np.uint8)
        cl = z["chain_labels"].astype(np.int16)
        tcl = r_in.get("target_chain_labels") or [int(r_in.get("primary_target_chain_label", 0))]
        lm = ((rm > 0) & (S >= 0) & (S < 20) & np.isin(cl, tcl)).astype(np.uint8)
        Y = z["Y"].astype(np.float32)
        Yt = z["Y_t"].astype(np.uint8)

        L, A = int(X.shape[0]), int(Y.shape[0])
        sup_res = int(lm.sum())
        rel_date = ""
        res_val = r_in.get("resolution", 9.99)
        if int(r_in["tier"]) == 1:
            pid = str(r_in["pdb_id"]).lower()[:4]
            rmeta = rcsb_meta.get(pid, {})
            rel_date = rmeta.get("release_date", "")
            if rmeta.get("resolution") and float(res_val) >= 9.9:
                res_val = rmeta["resolution"]

        m_out = {
            "key": r_in["key"],
            "pdb_id": r_in.get("pdb_id") or ("t2_a" if int(r_in["tier"]) == 2 else ""),
            "tier": int(r_in["tier"]),
            "sample_weight": float(r_in.get("sample_weight", 1.0 if int(r_in["tier"]) == 1 else 0.5)),
            "release_date": rel_date,
            "src": r_in.get("src", ""),
            "ec1": str(r_in.get("ec1", "")),
            "modality": str(r_in.get("modality", "")),
            "c30_id": str(r_in.get("c30_id", "")),
            "unified_c30_id": str(r_in.get("c30_id", "")),
            "c95_id": str(r_in.get("c95_id", "")),
            "residues": L,
            "atoms": A,
            "supervised_residues": sup_res,
            "target_chain_labels": tcl,
        }
        rich_out = dict(r_in)
        rich_out["release_date"] = rel_date
        rich_out["resolution"] = res_val
        rich_out["supervised_residues"] = sup_res
        if "donor_key" in rich_out and str(rich_out["donor_key"]).startswith("T1_"):
            cand_dk = f"NEWT1_{rich_out['donor_key'][3:]}"
            if (ROOT / f"npz_new_t1/{cand_dk}.npz").is_file():
                rich_out["donor_key"] = cand_dk

        unified_fams.add(m_out["unified_c30_id"])
        fX.write(X.tobytes())
        fS.write(S.tobytes())
        frm.write(rm.tobytes())
        fcl.write(cl.tobytes())
        flm.write(lm.tobytes())
        fY.write(Y.tobytes())
        fYt.write(Yt.tobytes())

        cur_L += L
        cur_A += A
        offsets.append((cur_L, cur_A))
        tier_cnt[m_out["tier"]] += 1
        mod_cnt[m_out["modality"]] += 1
        ec_cnt[m_out["ec1"]] += 1
        fmeta.write(json.dumps(m_out, ensure_ascii=False, separators=(",", ":")) + "\n")
        frich.write(json.dumps(rich_out, ensure_ascii=False, separators=(",", ":")) + "\n")

    for fh in (fX, fS, frm, fcl, flm, fY, fYt, fmeta, frich):
        fh.close()

    off_arr = np.asarray(offsets, dtype=np.int64)
    np.save(OUT_MMAP / "offsets.npy", off_arr)

    bin_files = ["X.bin", "S.bin", "residue_mask.bin", "chain_labels.bin", "loss_mask.bin", "Y.bin", "Y_t.bin", "offsets.npy"]
    file_bytes = {fn: (OUT_MMAP / fn).stat().st_size for fn in bin_files}
    file_sha = {fn: sha256_file(OUT_MMAP / fn) for fn in bin_files}
    header = {
        "count": len(offsets) - 1,
        "total_residues": cur_L,
        "total_atoms": cur_A,
        "total_bytes": sum(file_bytes.values()),
        "file_bytes": file_bytes,
        "file_sha256": file_sha,
        "source": "Enzyme Dataset V4 (pre-2025-08 strict, -CatInpaint190, -Rare12)",
        "tier1_count": int(tier_cnt[1]),
        "tier2_count": int(tier_cnt[2]),
        "unified_c30_families": len(unified_fams),
        "post202508_count": 0,
        "modalities": dict(mod_cnt),
        "ec1": dict(sorted(ec_cnt.items())),
        "v3_kept": len(kept_v3_idx),
        "v4_new_kept": len(kept_new_rows),
        "removed_v3": dict(v3_reason),
        "removed_new": dict(new_reason),
    }
    (OUT_MMAP / "header.json").write_text(json.dumps(header, indent=2), encoding="utf-8")

    # Smoke-test MmapPool load & 20 diverse forward feature dicts
    sys.path.insert(0, "/data_raid2/lyzhao/projects/LigandChorus")
    import torch
    from ligandchorus.data.mmap_dataset import MmapPool
    pool = MmapPool(OUT_MMAP)
    sample_idxs = sorted({0, len(pool) - 1} | set(range(0, len(pool), max(1, len(pool) // 20))))[:20]
    for si in sample_idxs:
        feat, lm_t, meta = pool.fetch_on_device(si, torch.device("cpu"), include_ctx48=True)
        assert feat["X"].shape[1] == meta["residues"]
        assert torch.isfinite(feat["X"]).all() and torch.isfinite(feat["Y"]).all()
        assert lm_t.sum().item() > 0

    print(f"PACKED V4 MmapPool in {time.monotonic()-t0:.1f}s -> {OUT_MMAP}", flush=True)
    print(json.dumps({k: v for k, v in header.items() if k != "file_sha256"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
