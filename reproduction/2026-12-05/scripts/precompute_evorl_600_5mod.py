#!/usr/bin/env python3
"""Track 1 Step 1.1: Select 600 zero-leakage 5-modality Tier-1 crystal enzymes and precompute:
  1. VespaG v2 [L, 20] exact single-site table (ESM-2 3B from local esmfold_v1 + VespaG v2)
  2. ProSST-2048 [L] authentic 3D structure tokens (AE.pt + 2048.joblib via pure-PyTorch scatter shim)
  3. ESM3-open 1.4B [L] authentic 3D VQ-VAE structure tokens (esm3_structure_encoder_v0.pth)
  4. ThermoMPNN-2025-ens3 [L, 20] stability table (-ddG, 3-model ensemble)

Saves one atomic {key}.npz per enzyme under /data_raid2/lyzhao/v23_evorl_nextgen_20261205/cache_600/
plus manifest pool_600.jsonl. 100% resumable!
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = torch.device("cuda:0")

# Install lightweight pure-PyTorch torch_scatter shim (exact scatter_add / scatter_mean for ProSST GVP)
if "torch_scatter" not in sys.modules:
    ts_mod = types.ModuleType("torch_scatter")
    def scatter_add(src, index, dim=0, out=None, dim_size=None):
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
        idx = idx.expand_as(src)
        return out.scatter_add_(dim, idx, src)

    def scatter_mean(src, index, dim=0, out=None, dim_size=None):
        s = scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
        cnt = scatter_add(torch.ones_like(src), index, dim=dim, dim_size=s.shape[dim]).clamp(min=1)
        return s / cnt

    def scatter_max(src, index, dim=0, out=None, dim_size=None):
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
        idx = idx.expand_as(src)
        out = out.scatter_reduce(dim, idx, src, reduce="amax", include_self=False)
        return out, None

    ts_mod.scatter_add = scatter_add
    ts_mod.scatter_mean = scatter_mean
    ts_mod.scatter_max = scatter_max
    sys.modules["torch_scatter"] = ts_mod

V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
TRAIN_META = V3_ROOT / "manifests/train_enzyme_v3_metadata.jsonl"
SCORERS = Path("/data_raid2/lyzhao/rl_scorers")
OUT_DIR = Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205")
CACHE_DIR = OUT_DIR / "cache_600"
POOL_FILE = OUT_DIR / "pool_600.jsonl"

FORBIDDEN_FILES = [
    V3_ROOT / "manifests/val_v3.jsonl",
    V3_ROOT / "manifests/test_v3_struct_panel.jsonl",
    Path("/data_raid2/yxhuang/data_10666/planA/validation.jsonl"),
    Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140/common_panel.jsonl"),
    Path("/data_raid2/yxhuang/data_10666/enzyme_dataset_v2/manifests/new_temporal_enzyme_test_panel.jsonl"),
    Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl"),
    Path("/data_raid2/lyzhao/enzbench_v1/manifests/enzbench_dev.jsonl"),
    Path("/data_raid2/lyzhao/enzbench_v1/manifests/enzbench_blind.jsonl"),
]

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA1_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
SEED = 20261205
TARGET_N = 600
# Balanced quotas across all 5 modalities (rare modalities take all clean Tier-1, organic fills rest)
MOD_QUOTAS = {
    "short_peptide": 120,
    "multi_ligand": 120,
    "covalent": 120,
    "catalytic_metal": 120,
    "organic_small_mol": 300,
}


def load_forbidden():
    pdbs, c30s = set(), set()
    for p in FORBIDDEN_FILES:
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("pdb_id") or r.get("key", "").split("_")[0]).lower()[:4]
            if len(pid) == 4:
                pdbs.add(pid)
            c30 = r.get("c30_id")
            if c30:
                c30s.add(str(c30))
    return pdbs, c30s


def select_pool_600():
    if POOL_FILE.is_file():
        items = [json.loads(ln) for ln in POOL_FILE.read_text().splitlines() if ln.strip()]
        if len(items) >= 500:
            print(f"[Pool] Reusing existing {len(items)} enzymes from {POOL_FILE}", flush=True)
            return items

    forb_pdbs, forb_c30 = load_forbidden()
    by_mod = defaultdict(list)
    seen_c30 = set()
    for ln in TRAIN_META.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("role") != "train" or r.get("status") != "ok" or int(r.get("tier") or 0) != 1:
            continue
        mod = r.get("modality")
        if mod not in MOD_QUOTAS:
            continue
        if str(r.get("release_date") or "9999-99-99") > "2025-07-31":
            continue
        if float(r.get("resolution") or 9.9) > 2.5:
            continue
        n_res = int(r.get("residues") or 0)
        if not (80 <= n_res <= 450):
            continue
        pid = str(r.get("pdb_id") or "").lower()[:4]
        c30 = str(r.get("c30_id") or "")
        if pid in forb_pdbs or (c30 and c30 in forb_c30):
            continue
        if c30 and c30 in seen_c30:
            continue
        npz_p = V3_ROOT / str(r.get("npz_relpath") or "")
        if not npz_p.is_file():
            continue
        if c30:
            seen_c30.add(c30)
        by_mod[mod].append({
            "key": r["key"], "pdb_id": pid, "c30_id": c30, "ec1": str(r.get("ec1") or "0"),
            "modality": mod, "residues": n_res, "npz_path": str(npz_p),
        })

    rng = random.Random(SEED)
    for m in by_mod:
        rng.shuffle(by_mod[m])

    selected = []
    counts = defaultdict(int)
    for mod in ("short_peptide", "multi_ligand", "covalent", "catalytic_metal", "organic_small_mol"):
        cap = MOD_QUOTAS[mod]
        if mod == "organic_small_mol":
            cap = max(cap, TARGET_N - len(selected))
        for meta in by_mod[mod]:
            if counts[mod] >= cap or len(selected) >= TARGET_N:
                break
            try:
                npz = np.load(meta["npz_path"], allow_pickle=True)
                X = npz["X"]  # [L, 4, 3]
                S = npz["S"]  # [L]
                mask = npz["mask"] if "mask" in npz else np.ones(len(S), dtype=np.float32)
                cm = npz["chain_mask"] if "chain_mask" in npz else mask
                if int((mask > 0.5).sum()) != len(S) or int((cm > 0.5).sum()) != len(S):
                    continue
                if np.isnan(X).any() or len(S) < 80 or len(S) > 450:
                    continue
                if any(int(x) < 0 or int(x) >= 20 for x in S):
                    continue
                seq = "".join(AA20[int(x)] for x in S)
            except Exception:
                continue
            counts[mod] += 1
            selected.append({**meta, "length": len(seq), "sequence": seq})

    POOL_FILE.write_text("\n".join(json.dumps(x) for x in selected) + "\n", encoding="utf-8")
    print(f"[Pool] Selected {len(selected)} clean 5-mod crystal enzymes (0 overlap): {dict(counts)}", flush=True)
    return selected


def save_field(key: str, field: str, arr: np.ndarray):
    p = CACHE_DIR / f"{key}.npz"
    data = {}
    if p.is_file():
        with np.load(p) as ex:
            data.update({k: ex[k] for k in ex.files})
    data[field] = arr
    tmp = CACHE_DIR / f".{key}.tmp.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(p)


def need_field(items, field):
    todo = []
    for it in items:
        p = CACHE_DIR / f"{it['key']}.npz"
        if p.is_file():
            with np.load(p) as ex:
                if field in ex.files:
                    continue
        todo.append(it)
    return todo


def write_backbone_pdb(X: np.ndarray, seq: str, out_path: Path):
    lines = []
    aid = 1
    names = ("N", "CA", "C", "O")
    elems = ("N", "C", "C", "O")
    for i, aa in enumerate(seq, 1):
        res3 = AA1_TO_3.get(aa, "ALA")
        for j, (an, el) in enumerate(zip(names, elems)):
            x, y, z = X[i - 1, j]
            lines.append(f"ATOM  {aid:5d}  {an:<3s} {res3} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {el}")
            aid += 1
    out_path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


# ==================== 1. VespaG v2 [L, 20] ====================
@torch.inference_mode()
def precompute_vespag(items):
    todo = need_field(items, "vespag_v2")
    if not todo:
        print("[VespaG v2] All cached!", flush=True); return
    t0 = time.time()
    from transformers import EsmForProteinFolding
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    vg_ckpt = torch.load(SCORERS / "VespaG/model_weights/v2/esm2.pt", map_location="cpu", weights_only=False)
    vg_net = nn.Sequential(nn.Linear(2560, 256), nn.LeakyReLU(), nn.Dropout(0.2), nn.Linear(256, 20))
    vg_net.load_state_dict({k[4:] if k.startswith("net.") else k: v for k, v in vg_ckpt.items()}, strict=True)
    vg_net = vg_net.to(DEVICE).eval()

    ef = EsmForProteinFolding.from_pretrained(str(SCORERS / "esmfold_v1"), local_files_only=True)
    esm2_3b = ef.esm.to(DEVICE, dtype=torch.bfloat16).eval()
    del ef
    torch.cuda.empty_cache()

    tok = EsmSequenceTokenizer()
    for idx, it in enumerate(todo, 1):
        seq = it["sequence"]
        ids = torch.tensor([tok.encode(seq)], dtype=torch.long, device=DEVICE)
        out = esm2_3b(input_ids=ids, attention_mask=torch.ones_like(ids))
        emb = out.last_hidden_state[0, 1:-1].float()
        scores = vg_net(emb).cpu().numpy().astype(np.float16)  # [L, 20], AA20 order
        save_field(it["key"], "vespag_v2", scores)
        if idx == 1 or idx % 100 == 0 or idx == len(todo):
            print(f"  [VespaG v2] {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    del esm2_3b, vg_net
    torch.cuda.empty_cache()


# ==================== 2. ThermoMPNN-2025-ens3 [L, 20] ====================
@torch.inference_mode()
def precompute_thermompnn25(items):
    todo = need_field(items, "thermompnn25")
    if not todo:
        print("[ThermoMPNN-2025] All cached!", flush=True); return
    t0 = time.time()
    if "wandb" not in sys.modules:
        sys.modules["wandb"] = types.ModuleType("wandb")
    td_dir = SCORERS / "ThermoMPNN-D"
    t1_dir = SCORERS / "ThermoMPNN"
    sys.path.insert(0, str(td_dir))
    sys.path.insert(0, str(t1_dir))
    from thermompnn.model.modules import LightAttention
    from protein_mpnn_utils import ProteinMPNN

    MPNN_A2I = {a: i for i, a in enumerate("ACDEFGHIKLMNPQRSTVWYX")}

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

        def score_arr(self, X_np, seq):
            L = len(seq)
            X = torch.from_numpy(X_np.astype(np.float32))[None, ...].to(DEVICE)
            S = torch.tensor([[MPNN_A2I.get(c, 20) for c in seq]], dtype=torch.long, device=DEVICE)
            mask = torch.ones((1, L), dtype=torch.float32, device=DEVICE)
            chain_M = torch.ones((1, L), dtype=torch.float32, device=DEVICE)
            residue_idx = torch.arange(L, dtype=torch.long, device=DEVICE)[None, :]
            chain_enc = torch.ones((1, L), dtype=torch.float32, device=DEVICE)
            all_h, emb, _ = self.prot_mpnn(X, S, mask, chain_M, residue_idx, chain_enc, None)
            lin = torch.cat([torch.cat(all_h[:2], dim=-1)[0], emb[0]], dim=-1)
            la = self.light_attention(lin.unsqueeze(-1))
            if la.ndim == 1:
                la = la.unsqueeze(0)
            ddg = self.ddg_out(la)
            wt_v = ddg[torch.arange(L, device=DEVICE), S[0].clamp(0, 20)].unsqueeze(-1)
            return (-(ddg - wt_v)[:, :20]).cpu().numpy()

    models = [PureThermoMPNN25(torch.load(td_dir / f"model_weights/ThermoMPNN-ens{i}.ckpt", map_location="cpu", weights_only=False)["state_dict"]).to(DEVICE).eval() for i in (1, 2, 3)]
    for idx, it in enumerate(todo, 1):
        X_np = np.load(it["npz_path"], allow_pickle=True)["X"]
        tab = np.mean([m.score_arr(X_np, it["sequence"]) for m in models], axis=0).astype(np.float16)
        save_field(it["key"], "thermompnn25", tab)
        if idx == 1 or idx % 100 == 0 or idx == len(todo):
            print(f"  [ThermoMPNN-2025] {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    del models
    torch.cuda.empty_cache()


# ==================== 3. ESM3-open 3D VQ-VAE structure tokens [L] ====================
@torch.inference_mode()
def precompute_esm3_struct(items):
    todo = need_field(items, "esm3_st")
    if not todo:
        print("[ESM3-3D] All cached!", flush=True); return
    t0 = time.time()
    from esm.models.vqvae import StructureTokenEncoder

    senc = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
    senc.load_state_dict(torch.load(SCORERS / "esm3-sm-open-v1/data/weights/esm3_structure_encoder_v0.pth", map_location="cpu", weights_only=False), strict=True)
    senc = senc.to(DEVICE, dtype=torch.float32).eval()

    # Atom37 indices for N, CA, C, O are 0, 1, 2, 4 (all other atoms NaN -> ignored by ESM3 encoder)
    for idx, it in enumerate(todo, 1):
        X_np = np.load(it["npz_path"], allow_pickle=True)["X"].astype(np.float32)  # [L, 4, 3]
        L = X_np.shape[0]
        atom37 = np.full((L, 37, 3), np.nan, dtype=np.float32)
        atom37[:, 0, :] = X_np[:, 0, :]  # N
        atom37[:, 1, :] = X_np[:, 1, :]  # CA
        atom37[:, 2, :] = X_np[:, 2, :]  # C
        atom37[:, 4, :] = X_np[:, 3, :]  # O
        coords = torch.from_numpy(atom37)[None, ...].to(DEVICE)
        _, stoks = senc.encode(coords)  # [1, L]
        save_field(it["key"], "esm3_st", stoks[0].cpu().numpy().astype(np.int16))
        if idx == 1 or idx % 100 == 0 or idx == len(todo):
            print(f"  [ESM3-3D] {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    del senc
    torch.cuda.empty_cache()


# ==================== 4. ProSST-2048 3D structure tokens [L] ====================
@torch.inference_mode()
def precompute_prosst_struct(items):
    todo = need_field(items, "prosst_ss")
    if not todo:
        print("[ProSST-2048 3D] All cached!", flush=True); return
    t0 = time.time()
    import joblib
    import biotite.structure as _bs
    if not hasattr(_bs, "filter_backbone") and hasattr(_bs, "filter_peptide_backbone"):
        _bs.filter_backbone = _bs.filter_peptide_backbone
    from torch_geometric.data import Batch
    prosst_repo = SCORERS / "ProSST-repo"
    sys.path.insert(0, str(prosst_repo))
    from prosst.structure.encoder.gvp import AutoGraphEncoder
    from prosst.structure.build_graph import generate_graph
    from prosst.structure.build_subgraph import generate_pos_subgraph
    from prosst.structure.utils.data_utils import convert_graph

    ae_path = prosst_repo / "prosst/structure/static/AE.pt"
    km_path = prosst_repo / "prosst/structure/static/2048.joblib"
    ae = AutoGraphEncoder(node_in_dim=(20, 3), node_h_dim=(256, 32), edge_in_dim=(32, 1), edge_h_dim=(64, 2), num_layers=6)
    ae.load_state_dict(torch.load(ae_path, map_location="cpu", weights_only=False))
    ae = ae.to(DEVICE).eval()
    kmeans = joblib.load(km_path)
    centers = torch.from_numpy(np.asarray(kmeans.cluster_centers_, dtype=np.float32)).to(DEVICE)  # [2048, D]
    print(f"[ProSST-2048 3D] Loaded AE.pt + 2048.joblib (centers={tuple(centers.shape)}) in {time.time()-t0:.1f}s", flush=True)

    with tempfile.TemporaryDirectory(dir="/data_raid2/lyzhao/tmp") as td:
        td_p = Path(td)
        for idx, it in enumerate(todo, 1):
            X_np = np.load(it["npz_path"], allow_pickle=True)["X"].astype(np.float32)
            pdb_tmp = td_p / f"{it['key']}.pdb"
            write_backbone_pdb(X_np, it["sequence"], pdb_tmp)
            graph = generate_graph(str(pdb_tmp))
            pdb_tmp.unlink(missing_ok=True)
            subgraphs = generate_pos_subgraph(graph, anchor_nodes=list(range(len(it["sequence"]))), max_distance=10.0)
            sg_list = [subgraphs[k] for k in sorted(subgraphs.keys())] if isinstance(subgraphs, dict) else list(subgraphs)
            data_list = [convert_graph(sg) for sg in sg_list]
            toks_out = []
            for s0 in range(0, len(data_list), 128):
                batch = Batch.from_data_list(data_list[s0:s0 + 128]).to(DEVICE)
                h_V = (batch.node_s, batch.node_v)
                h_E = (batch.edge_s, batch.edge_v)
                node_emb = ae.get_embedding(h_V, batch.edge_index, h_E)
                g_emb = sys.modules["torch_scatter"].scatter_mean(node_emb, batch.batch, dim=0)
                g_emb = F.normalize(g_emb.float(), p=2, dim=1)
                dists = torch.cdist(g_emb, centers)
                toks_out.extend(dists.argmin(dim=-1).cpu().tolist())
            assert len(toks_out) == len(it["sequence"]), f"len mismatch {len(toks_out)} vs {len(it['sequence'])}"
            save_field(it["key"], "prosst_ss", np.asarray(toks_out, dtype=np.int16))
            if idx == 1 or idx % 50 == 0 or idx == len(todo):
                print(f"  [ProSST-2048 3D] {idx}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    del ae
    torch.cuda.empty_cache()


def main():
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    items = select_pool_600()
    precompute_vespag(items)
    precompute_thermompnn25(items)
    precompute_esm3_struct(items)
    precompute_prosst_struct(items)
    print(f"DONE Track1-1.1 precompute ({len(items)} enzymes, 4 caches) in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
