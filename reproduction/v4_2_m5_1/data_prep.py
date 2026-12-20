#!/usr/bin/env python3
"""Build strictly isolated V4.2-M5.1 Tier-1 pools from MmapPool and precompute 4-judge Evo caches.

Stages:
  --stage build_pools     Freeze evo_pool.jsonl (all strict Evo C30s), qm_pool.jsonl (strict subset of Pack C30s), pool_audit.json
  --stage precompute_evo  Seed verified cache_600 hits and compute assigned disjoint shard (--shard-id / --num-shards)
  --stage verify_evo      Verify 100% cache completeness, exact shapes, and finite values
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from m5_1_core import AA20, ATOMIC_NUM_TO_SYM, METALS_Z, MOD_LIMITS

AA1_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
REQUIRED_CACHE_KEYS = ("vespag_v2", "thermompnn25", "esm3_st", "prosst_ss")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RawEnzymeMmap:
    """Direct raw-index reader for Enzyme V4.1 MmapPool (avoids missing standalone NPZs)."""

    def __init__(self, mmap_dir: Path):
        self.mmap_dir = Path(mmap_dir)
        self.header = json.loads((self.mmap_dir / "header.json").read_text(encoding="utf-8"))
        self.offsets = np.load(self.mmap_dir / "offsets.npy")
        total_L = int(self.offsets[-1, 0])
        total_A = int(self.offsets[-1, 1])
        self.X = np.memmap(self.mmap_dir / "X.bin", dtype=np.float32, mode="r", shape=(total_L, 4, 3))
        self.S = np.memmap(self.mmap_dir / "S.bin", dtype=np.int8, mode="r", shape=(total_L,))
        self.rm = np.memmap(self.mmap_dir / "residue_mask.bin", dtype=np.uint8, mode="r", shape=(total_L,))
        self.cl = np.memmap(self.mmap_dir / "chain_labels.bin", dtype=np.int16, mode="r", shape=(total_L,))
        self.Y = np.memmap(self.mmap_dir / "Y.bin", dtype=np.float32, mode="r", shape=(total_A, 3))
        self.Yt = np.memmap(self.mmap_dir / "Y_t.bin", dtype=np.uint8, mode="r", shape=(total_A,))
        self.meta = [
            json.loads(ln)
            for ln in (self.mmap_dir / "meta.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if len(self.meta) != len(self.offsets) - 1:
            raise ValueError(f"Mmap meta len {len(self.meta)} != offsets-1 {len(self.offsets)-1}")

    def get_numpy_record(self, raw_idx: int) -> dict[str, np.ndarray]:
        r0, a0 = int(self.offsets[raw_idx, 0]), int(self.offsets[raw_idx, 1])
        r1, a1 = int(self.offsets[raw_idx + 1, 0]), int(self.offsets[raw_idx + 1, 1])
        return {
            "X": np.array(self.X[r0:r1], copy=True, dtype=np.float32),
            "S": np.array(self.S[r0:r1], copy=True, dtype=np.int64),
            "residue_mask": np.array(self.rm[r0:r1], copy=True, dtype=np.float32),
            "chain_labels": np.array(self.cl[r0:r1], copy=True, dtype=np.int64),
            "Y": np.array(self.Y[a0:a1], copy=True, dtype=np.float32),
            "Y_t": np.array(self.Yt[a0:a1], copy=True, dtype=np.int64),
        }


def _read_tsv_pdbs(path: Path, col: str) -> set[str]:
    lines = [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr = lines[0].split("\t")
    idx = hdr.index(col)
    return {ln.split("\t")[idx].strip().lower()[:4] for ln in lines[1:] if len(ln.split("\t")) > idx}


def _is_valid_cache_file(path: Path, expected_len: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as z:
            if not set(REQUIRED_CACHE_KEYS).issubset(set(z.files)):
                return False
            for f in ("vespag_v2", "thermompnn25"):
                arr = z[f]
                if arr.shape != (expected_len, 20) or not np.isfinite(arr).all():
                    return False
            for f in ("prosst_ss", "esm3_st"):
                arr = z[f]
                if arr.shape != (expected_len,) or not np.isfinite(arr).all():
                    return False
        return True
    except Exception:
        return False


def _native_pocket_0based(X: np.ndarray, Y: np.ndarray) -> list[int]:
    if len(Y) == 0 or not np.isfinite(Y).all():
        return []
    ca = X[:, 1, :]
    d = np.linalg.norm(ca[:, None, :] - Y[None, :, :], axis=-1).min(axis=-1)
    return [int(i) for i in np.flatnonzero(d <= 7.5)]


def stage_build_pools(args) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    fp = cfg["fingerprints"]
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gate 1: Verify index and S.bin fingerprints
    train_idx_sha = sha256_file(args.train_indices)
    val_idx_sha = sha256_file(args.val_indices)
    s_sha = sha256_file(args.enzyme_mmap / "S.bin")
    assert train_idx_sha == fp["train_indices_sha256"], f"train_indices SHA mismatch: {train_idx_sha}"
    assert val_idx_sha == fp["val_indices_sha256"], f"val_indices SHA mismatch: {val_idx_sha}"
    assert s_sha == fp["enzyme_s_sha256"], f"S.bin SHA mismatch: {s_sha}"

    train_idx = np.load(args.train_indices)
    val_idx = np.load(args.val_indices)
    assert len(train_idx) == int(fp["enzyme_train_count"]) == len(set(train_idx.tolist()))
    assert len(val_idx) == int(fp["enzyme_val_count"]) == len(set(val_idx.tolist()))
    assert not (set(train_idx.tolist()) & set(val_idx.tolist()))
    assert set(train_idx.tolist()) | set(val_idx.tolist()) == set(range(int(fp["enzyme_raw_count"])))

    # Read public frozen test panels for zero-overlap assertions (Blind-65 is NEVER read)
    ds_root = REPO_ROOT / "reproduction" / "dataset_v4_1"
    forb_pdbs = (
        _read_tsv_pdbs(ds_root / "test" / "general93.tsv", "pdb_id")
        | _read_tsv_pdbs(ds_root / "test" / "clean64.tsv", "pdb_id")
        | _read_tsv_pdbs(ds_root / "test" / "nonenzyme60.tsv", "pdb")
        | _read_tsv_pdbs(REPO_ROOT / "reproduction" / "road_a_rare12_20261218" / "results" / "road_a_wt74.tsv", "pdb_id")
    )

    val_rows = [json.loads(ln) for ln in args.val_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_keys = {r["key"] for r in val_rows}
    val_c95 = {str(r["c95_id"]) for r in val_rows}
    val_novel_c30 = {str(r["c30_id"]) for r in val_rows if r.get("val_subset") == "novel_family"}
    val_pdbs = {str(r["pdb_id"]).lower()[:4] for r in val_rows}

    mm = RawEnzymeMmap(args.enzyme_mmap)
    v4_detail = {}
    for ln in args.detail_metadata.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            v4_detail[r["key"]] = r

    legacy_cache = args.legacy_cache_dir if (args.legacy_cache_dir and args.legacy_cache_dir.is_dir()) else None

    drops = Counter()
    evo_by_c30 = defaultdict(list)
    pack_by_c30 = defaultdict(list)
    all_t1_rows = 0
    all_t1_c30 = set()
    evo_rows_n = 0
    pack_rows_n = 0

    for raw_i in train_idx.tolist():
        m = mm.meta[int(raw_i)]
        if int(m.get("tier") or 0) != 1:
            continue
        all_t1_rows += 1
        key = m["key"]
        c30 = str(m.get("c30_id") or "")
        c95 = str(m.get("c95_id") or "")
        pdb = str(m.get("pdb_id") or "").lower()[:4]
        all_t1_c30.add(c30)

        assert key not in val_keys, f"Val key leak: {key}"
        assert c95 not in val_c95, f"Val C95 leak: {key}"
        assert c30 not in val_novel_c30, f"Val novel C30 leak: {key}"
        assert pdb not in val_pdbs, f"Val PDB leak: {pdb}"
        assert pdb not in forb_pdbs, f"Public panel PDB leak: {pdb}"

        rm = v4_detail.get(key)
        if rm is None:
            drops["missing_detail_meta"] += 1
            continue
        mod = str(rm.get("modality") or m.get("modality") or "")
        rel = str(rm.get("release_date") or "9999-99-99")
        res = float(rm.get("resolution") if rm.get("resolution") is not None else 9.9)
        if rm.get("role") != "train" or rm.get("status") != "ok":
            drops["role_or_status"] += 1
            continue
        if mod not in MOD_LIMITS:
            drops["bad_modality"] += 1
            continue
        if rel > "2025-07-31":
            drops["release_date_gt_20250731"] += 1
            continue
        if res > 2.5:
            drops["res_gt_2.5"] += 1
            continue

        rec = mm.get_numpy_record(int(raw_i))
        X, S, rmask, Y, Yt = rec["X"], rec["S"], rec["residue_mask"], rec["Y"], rec["Y_t"]
        L = int(len(S))
        if int((rmask > 0.5).sum()) != L:
            drops["partial_rmask"] += 1
            continue
        if not np.isfinite(X).all():
            drops["nonfinite_X"] += 1
            continue
        if np.any((S < 0) | (S >= 20)):
            drops["nonstd_aa"] += 1
            continue
        if not (80 <= L <= 450):
            drops["len_gt_450" if L > 450 else "len_lt_80"] += 1
            continue

        cache_hit = bool(legacy_cache and _is_valid_cache_file(legacy_cache / f"{key}.npz", L))
        seq = "".join(AA20[int(x)] for x in S)
        entry = {
            "key": key,
            "raw_index": int(raw_i),
            "pdb_id": pdb,
            "c30_id": c30,
            "c95_id": c95,
            "ec1": str(rm.get("ec1") or m.get("ec1") or "0"),
            "modality": mod,
            "resolution": round(res, 3),
            "length": L,
            "n_lig_atoms": int(len(Yt)),
            "legacy_cache_hit": cache_hit,
            "sequence": seq,
        }
        evo_rows_n += 1
        evo_by_c30[c30].append(entry)

        lo, hi = MOD_LIMITS[mod]
        yt_list = [int(z) for z in Yt]
        elem_ok = all(z in ATOMIC_NUM_TO_SYM for z in yt_list)
        metal_ok = (mod != "catalytic_metal") or any(z in METALS_Z for z in yt_list)
        lig_ok = lo <= len(yt_list) <= hi
        pkt_0 = _native_pocket_0based(X, Y)
        pkt_ok = 6 <= len(pkt_0) <= 22
        if not lig_ok:
            drops["pack:lig_oob"] += 1
        if not elem_ok:
            drops["pack:unknown_elem"] += 1
        if not metal_ok:
            drops["pack:metal_missing"] += 1
        if not pkt_ok:
            drops["pack:pkt_gt_22" if len(pkt_0) > 22 else "pack:pkt_lt_6"] += 1
        if lig_ok and elem_ok and metal_ok and pkt_ok:
            pack_rows_n += 1
            pack_by_c30[c30].append({**entry, "shell_positions": pkt_0, "fixed_pocket_res_1based": [p + 1 for p in pkt_0]})

    # Prefer legacy_cache_hit -> lowest resolution -> deterministic key
    rank_key = lambda r: (0 if r["legacy_cache_hit"] else 1, float(r["resolution"]), r["key"])
    evo_pool = []
    qm_pool = []
    for c30 in sorted(evo_by_c30.keys()):
        if c30 in pack_by_c30:
            rep = sorted(pack_by_c30[c30], key=rank_key)[0]
            qm_pool.append(rep)
            evo_pool.append({k: v for k, v in rep.items() if k not in ("shell_positions", "fixed_pocket_res_1based")})
        else:
            rep = sorted(evo_by_c30[c30], key=rank_key)[0]
            evo_pool.append(rep)

    # Confirm strict subset invariant
    evo_keys = {r["key"] for r in evo_pool}
    assert {r["key"] for r in qm_pool}.issubset(evo_keys)
    assert len(evo_keys) == len(evo_pool) == len(evo_by_c30)
    assert len({r["c30_id"] for r in qm_pool}) == len(qm_pool) == len(pack_by_c30)

    evo_path = out_dir / "evo_pool.jsonl"
    qm_path = out_dir / "qm_pool.jsonl"
    evo_path.write_text("\n".join(json.dumps(r) for r in evo_pool) + "\n", encoding="utf-8")
    qm_path.write_text("\n".join(json.dumps(r) for r in qm_pool) + "\n", encoding="utf-8")

    audit = {
        "train_indices_sha256": train_idx_sha,
        "val_indices_sha256": val_idx_sha,
        "enzyme_s_sha256": s_sha,
        "tier1_train_rows": all_t1_rows,
        "tier1_train_c30": len(all_t1_c30),
        "evo_eligible_rows": evo_rows_n,
        "evo_pool_c30": len(evo_pool),
        "evo_pool_legacy_hits": sum(1 for r in evo_pool if r["legacy_cache_hit"]),
        "evo_pool_modalities": dict(Counter(r["modality"] for r in evo_pool)),
        "evo_pool_prefixes": dict(Counter("NEWT1_" if r["key"].startswith("NEWT1_") else "T1_" for r in evo_pool)),
        "pack_eligible_rows": pack_rows_n,
        "qm_pool_c30": len(qm_pool),
        "qm_pool_modalities": dict(Counter(r["modality"] for r in qm_pool)),
        "qm_pool_prefixes": dict(Counter("NEWT1_" if r["key"].startswith("NEWT1_") else "T1_" for r in qm_pool)),
        "row_drop_counts": dict(sorted(drops.items())),
        "zero_leakage_checked": ["V4.1-val.1(key/C95/PDB/novelC30)", "General-93", "Clean-64", "Non-enzyme-60", "WT74"],
        "blind65_accessed": False,
        "evo_pool_sha256": sha256_file(evo_path),
        "qm_pool_sha256": sha256_file(qm_path),
    }
    (out_dir / "pool_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


def _atomic_save_cache(cache_dir: Path, key: str, data: dict[str, np.ndarray], tmp_dir: Path) -> None:
    target = cache_dir / f"{key}.npz"
    tmp = tmp_dir / f".{key}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, target)


def _write_backbone_pdb(X: np.ndarray, seq: str, out_path: Path) -> None:
    lines = []
    aid = 1
    for i, aa in enumerate(seq, 1):
        res3 = AA1_TO_3.get(aa, "ALA")
        for j, (an, el) in enumerate(zip(("N", "CA", "C", "O"), ("N", "C", "C", "O"))):
            x, y, z = X[i - 1, j]
            lines.append(f"ATOM  {aid:5d}  {an:<3s} {res3} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {el}")
            aid += 1
    out_path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


@torch.inference_mode()
def stage_precompute_evo(args) -> None:
    t_all = time.monotonic()
    device = torch.device(args.device)
    scorers = Path(args.scorers_dir)
    cache_dir = args.out_dir.resolve() / "evo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool = [json.loads(ln) for ln in (args.out_dir / "evo_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Disjoint shard assignment by key index so no two processes ever touch the same file
    shard_items = [it for i, it in enumerate(pool) if i % args.num_shards == args.shard_id]
    print(f"[EvoShard {args.shard_id}/{args.num_shards}] assigned={len(shard_items)} / total={len(pool)}", flush=True)

    # First copy & validate legacy cache_600 hits (read-only on source)
    copied = 0
    todo = []
    legacy_dir = args.legacy_cache_dir if (args.legacy_cache_dir and args.legacy_cache_dir.is_dir()) else None
    for it in shard_items:
        dst = cache_dir / f"{it['key']}.npz"
        if _is_valid_cache_file(dst, int(it["length"])):
            continue
        if legacy_dir is not None:
            src = legacy_dir / f"{it['key']}.npz"
            if _is_valid_cache_file(src, int(it["length"])):
                tmp_cp = cache_dir / f".copy_{it['key']}.{os.getpid()}.npz"
                shutil.copy2(src, tmp_cp)
                os.replace(tmp_cp, dst)
                copied += 1
                continue
        todo.append(it)
    print(f"[EvoShard {args.shard_id}] copied_legacy={copied}, to_compute={len(todo)}", flush=True)
    if not todo:
        print(f"[EvoShard {args.shard_id}] All done!", flush=True)
        return

    mm = RawEnzymeMmap(args.enzyme_mmap)
    tmp_root = cache_dir / f"_tmp_shard_{args.shard_id}_{os.getpid()}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    computed: dict[str, dict[str, np.ndarray]] = {it["key"]: {} for it in todo}

    # 1. VespaG v2 [L, 20]
    t0 = time.monotonic()
    from transformers import EsmForProteinFolding
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
    vg_ckpt = torch.load(scorers / "VespaG/model_weights/v2/esm2.pt", map_location="cpu", weights_only=False)
    vg_net = nn.Sequential(nn.Linear(2560, 256), nn.LeakyReLU(), nn.Dropout(0.2), nn.Linear(256, 20))
    vg_net.load_state_dict({k[4:] if k.startswith("net.") else k: v for k, v in vg_ckpt.items()}, strict=True)
    vg_net = vg_net.to(device).eval()
    ef = EsmForProteinFolding.from_pretrained(str(scorers / "esmfold_v1"), local_files_only=True)
    esm2_3b = ef.esm.to(device, dtype=torch.bfloat16).eval()
    del ef
    torch.cuda.empty_cache()
    tok = EsmSequenceTokenizer()
    for idx, it in enumerate(todo, 1):
        ids = torch.tensor([tok.encode(it["sequence"])], dtype=torch.long, device=device)
        emb = esm2_3b(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0, 1:-1].float()
        arr = vg_net(emb).cpu().numpy().astype(np.float16)
        assert arr.shape == (int(it["length"]), 20) and np.isfinite(arr).all()
        computed[it["key"]]["vespag_v2"] = arr
        if idx == 1 or idx % 100 == 0 or idx == len(todo):
            print(f"  [S{args.shard_id} VespaG] {idx}/{len(todo)} ({time.monotonic()-t0:.1f}s)", flush=True)
    del esm2_3b, vg_net
    torch.cuda.empty_cache()

    # 2. ThermoMPNN-2025-ens3 [L, 20]
    t0 = time.monotonic()
    if "wandb" not in sys.modules:
        sys.modules["wandb"] = types.ModuleType("wandb")
    sys.path.insert(0, str(scorers / "ThermoMPNN-D"))
    sys.path.insert(0, str(scorers / "ThermoMPNN"))
    from thermompnn.model.modules import LightAttention
    from protein_mpnn_utils import ProteinMPNN
    mpnn_a2i = {a: i for i, a in enumerate("ACDEFGHIKLMNPQRSTVWYX")}

    class PureThermoMPNN25(nn.Module):
        def __init__(self, sd):
            super().__init__()
            self.prot_mpnn = ProteinMPNN(
                ca_only=False, num_letters=21, node_features=128, edge_features=128,
                hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3, k_neighbors=48, augment_eps=0.0,
            )
            self.light_attention = LightAttention(embeddings_dim=384, kernel_size=1)
            self.ddg_out = nn.Sequential(nn.ReLU(), nn.Linear(384, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 21))
            self.load_state_dict({k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}, strict=True)

        def score_arr(self, X_np: np.ndarray, seq: str) -> np.ndarray:
            L = len(seq)
            X = torch.from_numpy(X_np.astype(np.float32))[None, ...].to(device)
            S = torch.tensor([[mpnn_a2i.get(c, 20) for c in seq]], dtype=torch.long, device=device)
            ones = torch.ones((1, L), dtype=torch.float32, device=device)
            ridx = torch.arange(L, dtype=torch.long, device=device)[None, :]
            all_h, emb, _ = self.prot_mpnn(X, S, ones, ones, ridx, ones, None)
            lin = torch.cat([torch.cat(all_h[:2], dim=-1)[0], emb[0]], dim=-1)
            la = self.light_attention(lin.unsqueeze(-1))
            if la.ndim == 1:
                la = la.unsqueeze(0)
            ddg = self.ddg_out(la)
            wt_v = ddg[torch.arange(L, device=device), S[0].clamp(0, 20)].unsqueeze(-1)
            return (-(ddg - wt_v)[:, :20]).cpu().numpy()

    td_dir = scorers / "ThermoMPNN-D"
    models = [
        PureThermoMPNN25(torch.load(td_dir / f"model_weights/ThermoMPNN-ens{i}.ckpt", map_location="cpu", weights_only=False)["state_dict"]).to(device).eval()
        for i in (1, 2, 3)
    ]
    for idx, it in enumerate(todo, 1):
        X_np = mm.get_numpy_record(int(it["raw_index"]))["X"]
        arr = np.mean([m.score_arr(X_np, it["sequence"]) for m in models], axis=0).astype(np.float16)
        assert arr.shape == (int(it["length"]), 20) and np.isfinite(arr).all()
        computed[it["key"]]["thermompnn25"] = arr
        if idx == 1 or idx % 100 == 0 or idx == len(todo):
            print(f"  [S{args.shard_id} ThermoMPNN] {idx}/{len(todo)} ({time.monotonic()-t0:.1f}s)", flush=True)
    del models
    torch.cuda.empty_cache()

    # 3. ESM3-open 3D VQ-VAE tokens [L]
    t0 = time.monotonic()
    from esm.models.vqvae import StructureTokenEncoder
    senc = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
    senc.load_state_dict(torch.load(scorers / "esm3-sm-open-v1/data/weights/esm3_structure_encoder_v0.pth", map_location="cpu", weights_only=False), strict=True)
    senc = senc.to(device, dtype=torch.float32).eval()
    for idx, it in enumerate(todo, 1):
        X_np = mm.get_numpy_record(int(it["raw_index"]))["X"].astype(np.float32)
        L = X_np.shape[0]
        atom37 = np.full((L, 37, 3), np.nan, dtype=np.float32)
        atom37[:, 0, :] = X_np[:, 0, :]
        atom37[:, 1, :] = X_np[:, 1, :]
        atom37[:, 2, :] = X_np[:, 2, :]
        atom37[:, 4, :] = X_np[:, 3, :]
        _, stoks = senc.encode(torch.from_numpy(atom37)[None, ...].to(device))
        arr = stoks[0].cpu().numpy().astype(np.int16)
        assert arr.shape == (L,) and np.isfinite(arr).all()
        computed[it["key"]]["esm3_st"] = arr
        if idx == 1 or idx % 100 == 0 or idx == len(todo):
            print(f"  [S{args.shard_id} ESM3-3D] {idx}/{len(todo)} ({time.monotonic()-t0:.1f}s)", flush=True)
    del senc
    torch.cuda.empty_cache()

    # 4. ProSST-2048 3D structure tokens [L] (pure-PyTorch torch_scatter shim)
    t0 = time.monotonic()
    if "torch_scatter" not in sys.modules:
        ts_mod = types.ModuleType("torch_scatter")

        def _scatter_add(src, index, dim=0, out=None, dim_size=None):
            if dim < 0:
                dim += src.ndim
            if dim_size is None:
                dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
            shape = list(src.shape)
            shape[dim] = dim_size
            if out is None:
                out = src.new_zeros(shape)
            idx = index
            while idx.ndim < src.ndim:
                idx = idx.unsqueeze(-1)
            return out.scatter_add_(dim, idx.expand_as(src), src)

        def _scatter_mean(src, index, dim=0, out=None, dim_size=None):
            s = _scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
            cnt = _scatter_add(torch.ones_like(src), index, dim=dim, dim_size=s.shape[dim]).clamp(min=1)
            return s / cnt

        def _scatter_max(src, index, dim=0, out=None, dim_size=None):
            if dim < 0:
                dim += src.ndim
            if dim_size is None:
                dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
            shape = list(src.shape)
            shape[dim] = dim_size
            if out is None:
                out = torch.full(shape, -1e9, dtype=src.dtype, device=src.device)
            idx = index
            while idx.ndim < src.ndim:
                idx = idx.unsqueeze(-1)
            return out.scatter_reduce(dim, idx.expand_as(src), src, reduce="amax", include_self=False), None

        ts_mod.scatter_add = _scatter_add
        ts_mod.scatter_mean = _scatter_mean
        ts_mod.scatter_max = _scatter_max
        sys.modules["torch_scatter"] = ts_mod

    import joblib
    import biotite.structure as _bs
    if not hasattr(_bs, "filter_backbone") and hasattr(_bs, "filter_peptide_backbone"):
        _bs.filter_backbone = _bs.filter_peptide_backbone
    from torch_geometric.data import Batch
    prosst_repo = scorers / "ProSST-repo"
    sys.path.insert(0, str(prosst_repo))
    from prosst.structure.encoder.gvp import AutoGraphEncoder
    from prosst.structure.build_graph import generate_graph
    from prosst.structure.build_subgraph import generate_pos_subgraph
    from prosst.structure.utils.data_utils import convert_graph

    ae = AutoGraphEncoder(node_in_dim=(20, 3), node_h_dim=(256, 32), edge_in_dim=(32, 1), edge_h_dim=(64, 2), num_layers=6)
    ae.load_state_dict(torch.load(prosst_repo / "prosst/structure/static/AE.pt", map_location="cpu", weights_only=False))
    ae = ae.to(device).eval()
    kmeans = joblib.load(prosst_repo / "prosst/structure/static/2048.joblib")
    centers = torch.from_numpy(np.asarray(kmeans.cluster_centers_, dtype=np.float32)).to(device)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        td_p = Path(td)
        for idx, it in enumerate(todo, 1):
            X_np = mm.get_numpy_record(int(it["raw_index"]))["X"].astype(np.float32)
            pdb_tmp = td_p / f"{it['key']}.pdb"
            _write_backbone_pdb(X_np, it["sequence"], pdb_tmp)
            graph = generate_graph(str(pdb_tmp))
            pdb_tmp.unlink(missing_ok=True)
            subgraphs = generate_pos_subgraph(graph, anchor_nodes=list(range(len(it["sequence"]))), max_distance=10.0)
            sg_list = [subgraphs[k] for k in sorted(subgraphs.keys())] if isinstance(subgraphs, dict) else list(subgraphs)
            data_list = [convert_graph(sg) for sg in sg_list]
            toks_out = []
            for s0 in range(0, len(data_list), 128):
                batch = Batch.from_data_list(data_list[s0:s0 + 128]).to(device)
                node_emb = ae.get_embedding((batch.node_s, batch.node_v), batch.edge_index, (batch.edge_s, batch.edge_v))
                g_emb = sys.modules["torch_scatter"].scatter_mean(node_emb, batch.batch, dim=0)
                g_emb = F.normalize(g_emb.float(), p=2, dim=1)
                toks_out.extend(torch.cdist(g_emb, centers).argmin(dim=-1).cpu().tolist())
            arr = np.asarray(toks_out, dtype=np.int16)
            assert arr.shape == (int(it["length"]),) and np.isfinite(arr).all()
            computed[it["key"]]["prosst_ss"] = arr
            _atomic_save_cache(cache_dir, it["key"], computed[it["key"]], tmp_root)
            if idx == 1 or idx % 50 == 0 or idx == len(todo):
                print(f"  [S{args.shard_id} ProSST-3D] {idx}/{len(todo)} ({time.monotonic()-t0:.1f}s)", flush=True)
    del ae
    torch.cuda.empty_cache()
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[EvoShard {args.shard_id}] DONE computed={len(todo)} copied={copied} ({time.monotonic()-t_all:.1f}s)", flush=True)


def stage_verify_evo(args) -> None:
    cache_dir = args.out_dir.resolve() / "evo_cache"
    pool = [json.loads(ln) for ln in (args.out_dir / "evo_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = []
    for it in pool:
        p = cache_dir / f"{it['key']}.npz"
        if not _is_valid_cache_file(p, int(it["length"])):
            bad.append(it["key"])
    summary = {
        "total_pool": len(pool),
        "valid_all4": len(pool) - len(bad),
        "bad_count": len(bad),
        "bad_keys": bad[:20],
    }
    (args.out_dir / "evo_cache_verify.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if bad:
        raise RuntimeError(f"{len(bad)} evo cache entries failed verification")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["build_pools", "precompute_evo", "verify_evo"], required=True)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "v4_2_m5_1.json")
    ap.add_argument("--enzyme-mmap", type=Path, required=True)
    ap.add_argument("--train-indices", type=Path, required=True)
    ap.add_argument("--val-indices", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, required=True)
    ap.add_argument("--detail-metadata", type=Path, required=True)
    ap.add_argument("--legacy-cache-dir", type=Path, default=None)
    ap.add_argument("--scorers-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.stage == "build_pools":
        stage_build_pools(args)
    elif args.stage == "precompute_evo":
        if args.scorers_dir is None:
            raise ValueError("--scorers-dir is required for precompute_evo")
        stage_precompute_evo(args)
    else:
        stage_verify_evo(args)


if __name__ == "__main__":
    main()
