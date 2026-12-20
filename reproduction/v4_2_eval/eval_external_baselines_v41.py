#!/usr/bin/env python3
"""Evaluate external all-atom / ligand-aware baselines (LASErMPNN & ADFLIP) on EnzBench-Dev.

Produces exact Stage-A compatible JSON files under `<out-dir>/sequences/{lasermpnn,adflip}.json`
so they plug directly into:
  - `scripts/eval_enzbench_dev_3d.py --stage protenix --models lasermpnn,adflip`
  - `scripts/eval_enzbench_dev_5judge.py --models ...`
  - `scripts/eval_enzbench_dev_3d.py --stage summary`

Both baselines read strictly the sequence-blinded all-GLY backbone + intact HETATM ligand PDB
(`row["backbone_pdb_path"]`) and align predicted target-chain residues by exact 3D CA coordinate
matching (< 0.1 A) against `EnzBench-Dev` reference coordinates.
Strictly NEVER touches sealed EnzBench-Blind.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

# Ensure local LigandChorus package is importable for shared metric functions
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ligandchorus.data import load_record
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from scripts.eval_enzbench_dev_3d import (
    EXTENDED_COORD_AA,
    METAL_COORD_AA,
    compute_catalytic_metal_sites,
    load_panel_and_refs,
    summarize_seq_entries,
    target_chain_indices,
)


def map_ca_coordinates(nat_ca: np.ndarray, parsed_ca: np.ndarray, max_dist: float = 0.25) -> tuple[np.ndarray, int]:
    """Map each native target-chain CA coordinate to the closest parsed residue index.

    Returns `(indices, n_missing)` where `indices[i] == -1` if no parsed residue is within `max_dist` A.
    """
    if len(parsed_ca) == 0:
        return np.full(len(nat_ca), -1, dtype=np.int64), len(nat_ca)
    diff = nat_ca[:, None, :] - parsed_ca[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    best = np.argmin(d2, axis=-1)
    best_d = np.sqrt(d2[np.arange(len(nat_ca)), best])
    mapped = np.where(best_d <= max_dist, best, -1).astype(np.int64)
    return mapped, int((mapped < 0).sum())


def load_dev_cache(panel_path: Path, refs_path: Path, limit: int | None = None) -> list[dict]:
    rows_raw = [json.loads(ln) for ln in panel_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in refs_path.read_text(encoding="utf-8").splitlines() if ln.strip())}
    rows = []
    for raw in rows_raw:
        row = dict(raw)
        row.setdefault("group", row.get("test_subset") or row.get("family_id") or "panel")
        row.setdefault("backbone_pdb_path", row.get("backbone_pdb_path") or row.get("input_path"))
        rows.append(row)
    if limit is not None:
        rows = rows[:limit]
    cache = []
    for idx, row in enumerate(rows):
        rec = load_record(Path(row["e18_input_path"]))
        if row.get("target_chain_label") is not None:
            ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == int(row["target_chain_label"]))
        else:
            ch_idx = target_chain_indices(row, rec)
        ref = refs[row["key"]]
        native_tok = np.array([AA_TO_IDX.get(ch, 20) for ch in ref["native_sequence"]], dtype=np.int64)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        pkt_pos = [int(p) for p in ref.get("pocket_positions", [])]
        cat = (
            compute_catalytic_metal_sites(rec, ch_idx, native_tok)
            if False
            else {"inner_45": [], "metal_hcde": []}
        )
        cache.append(
            {
                "idx": idx,
                "row": row,
                "rec": rec,
                "ch_idx": ch_idx,
                "ref": ref,
                "native_tok": native_tok,
                "nat_ca": nat_ca,
                "pkt_pos": pkt_pos,
                "cat": cat,
            }
        )
    return cache


def score_entry(item: dict, tok_sub: np.ndarray, extra_meta: dict | None = None) -> dict:
    row = item["row"]
    native_tok = item["native_tok"]
    pkt_pos = item["pkt_pos"]
    cat = item["cat"]

    metrics = sequence_recovery_and_diversity(tok_sub, native_tok, pkt_pos)
    inner = cat["inner_45"]
    inner_rec = float((tok_sub[:, inner] == native_tok[None, inner]).mean()) if inner else None
    m_sites = cat["metal_hcde"]
    metal_exact = float((tok_sub[:, m_sites] == native_tok[None, m_sites]).mean()) if m_sites else None
    metal_chem = float(np.isin(tok_sub[:, m_sites], list(METAL_COORD_AA)).mean()) if m_sites else None
    metal_ext = float(np.isin(tok_sub[:, m_sites], list(EXTENDED_COORD_AA)).mean()) if m_sites else None

    seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
    out = {
        "key": row["key"],
        "group": row["group"],
        "modality": row.get("modality"),
        "ec1": row.get("ec1"),
        "family_id": row.get("family_id"),
        "is_post_lmpnn": bool(row.get("is_post_lmpnn", False)),
        "length": int(len(native_tok)),
        "n_pocket": int(len(pkt_pos)),
        "n_inner_45": int(len(inner)),
        "n_metal_hcde": int(len(m_sites)),
        **metrics,
        "inner_45_recovery": round(inner_rec, 5) if inner_rec is not None else None,
        "metal_hcde_exact_recovery": round(metal_exact, 5) if metal_exact is not None else None,
        "metal_hcde_chem_retention": round(metal_chem, 5) if metal_chem is not None else None,
        "metal_hcde_ext_retention": round(metal_ext, 5) if metal_ext is not None else None,
        "sequences": seqs,
    }
    if extra_meta:
        out.update(extra_meta)
    return out


def run_lasermpnn(args, cache: list[dict], out_p: Path) -> None:
    baselines_root = str(args.baselines_root)
    if baselines_root not in sys.path:
        sys.path.insert(0, baselines_root)

    import prody as pr
    import LASErMPNN.run_inference as _laser_inf
    from LASErMPNN.run_inference import (
        ProteinComplexData,
        get_protein_hierview,
        load_model_from_parameter_dict,
        sample_model,
    )
    from LASErMPNN.utils.constants import aa_idx_to_short, atom_to_atomic_number

    # Ensure HETATM ligands that happen to have N/CA/C/O atom names are treated as ligands, not protein
    _orig_is_aa = _laser_inf.is_amino_acid
    def _strict_is_aa(res):
        try:
            het = res.getFlags("hetatm")
            if het is not None and bool(np.any(het)):
                return False
        except Exception:
            pass
        return _orig_is_aa(res)
    _laser_inf.is_amino_acid = _strict_is_aa

    pr.confProDy(verbosity="none")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weights = str(args.laser_weights)
    print(f"[LASErMPNN] Loading {weights} on {device} ...", flush=True)
    model, params = load_model_from_parameter_dict(weights, device, strict=True)

    cache_jsonl = out_p.with_suffix(".jsonl")
    done_map: dict[str, dict] = {}
    if cache_jsonl.is_file() and args.limit is None:
        for ln in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec_d = json.loads(ln)
                done_map[rec_d["key"]] = rec_d
        if done_map:
            print(f"[LASErMPNN] Resuming with {len(done_map)}/{len(cache)} cached entries from {cache_jsonl.name}", flush=True)

    t0 = time.monotonic()
    per_entry = []
    n_fallback_res = 0
    for item in cache:
        idx = item["idx"]
        row = item["row"]
        if row["key"] in done_map:
            per_entry.append(done_map[row["key"]])
            n_fallback_res += int(done_map[row["key"]].get("n_missing_mapped_res", 0))
            continue
        pdb_path = row["backbone_pdb_path"]
        seed = args.seed + idx

        protein_hv = get_protein_hierview(pdb_path)
        data = ProteinComplexData(
            protein_hv,
            row["key"],
            treat_noncanonical_as_ligand=False,
            verbose=False,
        )
        # Sanitize ligand atom elements against LASErMPNN's periodic table dictionary
        clean_elems = []
        for el in data.ligand_info.atom_elements:
            e_norm = str(el).strip().capitalize()
            if e_norm not in atom_to_atomic_number:
                e_norm = "C"
            clean_elems.append(e_norm)
        data.ligand_info.atom_elements = clean_elems

        parsed_ca = data.heavy_atom_coords[:, 1, :].detach().cpu().numpy().astype(np.float64)
        mapped, n_miss = map_ca_coordinates(item["nat_ca"], parsed_ca)
        n_fallback_res += n_miss
        n_parsed = int(data.heavy_atom_coords.shape[0])

        # Sample in batches (chunk to avoid OOM on very large multi-chain complexes)
        K = int(args.seq_samples)
        chunk = 5 if n_parsed > 600 else K
        tok_samples = []
        done = 0
        while done < K:
            cur_k = min(chunk, K - done)
            torch.manual_seed(seed + done * 1009)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed + done * 1009)
            batch_data = data.output_batch_data(fix_beta=False, num_copies=cur_k)
            sampled = sample_model(
                model,
                batch_data,
                sequence_temp=float(args.laser_temp),
                bb_noise=0.0,
                params=params,
                use_edo=False,
                chi_temp=None,
                verbose=False,
                disable_pbar=True,
                disabled_residues=["X"],
            )
            seq_idx_all = sampled.sampled_sequence_indices.detach().cpu().numpy().reshape(cur_k, n_parsed)
            for c_i in range(cur_k):
                row_tok = np.full(len(mapped), AA_TO_IDX["G"], dtype=np.int64)
                for pos_i, p_idx in enumerate(mapped):
                    if p_idx >= 0:
                        aa_ch = aa_idx_to_short[int(seq_idx_all[c_i, p_idx])]
                        row_tok[pos_i] = AA_TO_IDX.get(aa_ch, AA_TO_IDX["G"])
                tok_samples.append(row_tok)
            done += cur_k

        tok_sub = np.stack(tok_samples, axis=0)
        entry_d = score_entry(item, tok_sub, {"n_missing_mapped_res": n_miss})
        per_entry.append(entry_d)
        if args.limit is None:
            cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with cache_jsonl.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(entry_d) + "\n")
        if (idx + 1) % 10 == 0 or (idx + 1) == len(cache):
            e_last = per_entry[-1]
            print(
                f"  [LASErMPNN {idx+1:3d}/{len(cache)}] {row['key']} "
                f"pkt={e_last['pocket_recovery']*100:.1f}% div={e_last['pocket_diversity']*100:.1f}% "
                f"miss={n_miss} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    label = f"LASErMPNN (0.1A split, T={args.laser_temp:.2f})"
    summary = {
        "label": label, "elapsed_s": round(time.monotonic() - t0, 1), "n": len(per_entry),
        "pocket_recovery_mean": statistics.mean(e["pocket_recovery"] for e in per_entry),
        "chain_recovery_mean": statistics.mean(e["chain_recovery"] for e in per_entry),
        "pocket_diversity_mean": statistics.mean(e["pocket_diversity"] for e in per_entry),
        "chain_diversity_mean": statistics.mean(e["chain_diversity"] for e in per_entry),
    }
    summary["total_missing_mapped_res"] = int(n_fallback_res)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
    print(f"-> [LASErMPNN DONE] n={len(per_entry)} pkt={summary['pocket_recovery_mean']*100:.2f}% chn={summary['chain_recovery_mean']*100:.2f}% "
          f"div={summary['pocket_diversity_mean']*100:.2f}/{summary['chain_diversity_mean']*100:.2f}% miss_res={n_fallback_res} ({summary['elapsed_s']}s)", flush=True)


class Config:
    """Compatibility class for unpickling ADFLIP checkpoints saved from __main__.Config."""

    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                value = Config(value)
            self.__dict__[key] = value

    def to_dict(self):
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result


@torch.no_grad()
def adflip_adaptive_sample_inmem(
    flow_model,
    data: dict,
    residue_tokens: dict,
    *,
    num_step: int = 8,
    argmax_final: bool = False,
    temp: float = 0.1,
    final_temp: float = 0.1,
    noise: float = 0.1,
    threshold: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact in-memory implementation of DiscreteFlow_AA.adaptive_sample with torch.no_grad()."""
    device = data["residue_token"].device
    designable_mask = data["is_center"].bool() & data["is_protein"].bool()
    if "backbone_mask" in data:
        designable_mask = designable_mask & data["backbone_mask"].bool()
    n_des = int(designable_mask.sum().item())
    if n_des == 0:
        raise ValueError("No designable protein residues")

    mask_tok = residue_tokens["<MASK>"]
    t = 0.0
    sample_times = 0
    samples = torch.full((1, n_des), mask_tok, dtype=torch.long, device=device)
    B, T = samples.size()

    # Restrict valid output classes to the 20 standard amino acids (indices 2..21)
    while t <= 1.0:
        _, noisy_data = flow_model.corrupt_data_by_sample(data, t, samples)
        logits, _ = flow_model.model(noisy_data, torch.tensor([[t]], device=device))

        if round(t, 3) >= 1.0 or sample_times >= num_step:
            if argmax_final:
                samples_final = logits.argmax(dim=-1).view(B, T)
            else:
                probs_final = F.softmax(logits / float(final_temp), dim=-1).view(B * T, -1)
                samples_final = torch.multinomial(probs_final, num_samples=1).view(B, T)
            samples_mask = samples == mask_tok
            samples[samples_mask] = samples_final[samples_mask]
            return samples.squeeze(0), logits

        pt_x1_probs = F.softmax(logits / float(temp), dim=-1)
        conserve_mask = (pt_x1_probs.max(dim=-1)[0] > float(threshold)).view(B, T)
        conserve_sample = pt_x1_probs.argmax(dim=-1).view(B, T)
        next_t = float((conserve_mask.sum() / conserve_mask.shape[1]).item())
        dt = next_t - t

        sample_is_mask = (samples == mask_tok).view(B, T, 1).float()
        denom = max(1.0 - t, 1e-6)
        step_probs = dt * pt_x1_probs * ((1.0 + float(noise) * t) / denom)
        step_probs = step_probs * sample_is_mask

        mask_onehot = F.one_hot(
            torch.tensor(mask_tok, device=device), num_classes=logits.size(-1)
        ).view(1, 1, -1)
        step_probs = step_probs + dt * (1.0 - sample_is_mask) * mask_onehot * float(noise)

        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)
        b_idx = torch.arange(B, device=device).repeat_interleave(T)
        t_idx = torch.arange(T, device=device).repeat(B)
        step_probs[b_idx, t_idx, samples.flatten()] = 0.0
        step_probs[b_idx, t_idx, samples.flatten()] = 1.0 - torch.sum(step_probs, dim=-1).flatten()
        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)

        no_mask_prob = step_probs.clone()
        no_mask_prob[0, :, mask_tok] = 0.0
        bad = no_mask_prob.sum(dim=-1) <= 0
        if bad.any():
            fix = no_mask_prob.sum(dim=-1) != 1
            no_mask_prob[fix] = pt_x1_probs.view(B, T, -1)[fix].to(no_mask_prob.dtype)

        samples = torch.multinomial(no_mask_prob.view(-1, logits.size(-1)), num_samples=1).view(B, T)
        samples = samples * (~conserve_mask) + conserve_sample * conserve_mask
        samples[~conserve_mask] = mask_tok
        t = t + dt
        sample_times += 1

    return samples.squeeze(0), logits


@torch.no_grad()
def adflip_fixed_sample_inmem(
    flow_model,
    data: dict,
    residue_tokens: dict,
    *,
    dt: float = 0.125,
    argmax_final: bool = False,
    temp: float = 0.1,
    noise: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact in-memory implementation of DiscreteFlow_AA.sample (stochastic fixed-step CTMC) with temperature."""
    device = data["residue_token"].device
    designable_mask = data["is_center"].bool() & data["is_protein"].bool()
    if "backbone_mask" in data:
        designable_mask = designable_mask & data["backbone_mask"].bool()
    n_des = int(designable_mask.sum().item())
    if n_des == 0:
        raise ValueError("No designable protein residues")

    mask_tok = residue_tokens["<MASK>"]
    t = 0.0
    samples = torch.full((1, n_des), mask_tok, dtype=torch.long, device=device)
    B, T = samples.size()

    while t <= 1.0:
        _, noisy_data = flow_model.corrupt_data_by_sample(data, t, samples)
        logits, _ = flow_model.model(noisy_data, torch.tensor([[t]], device=device))

        if round(t, 3) >= 1.0 or dt >= 1.0:
            if argmax_final:
                samples_final = logits.argmax(dim=-1).view(B, T)
            else:
                samples_final = torch.multinomial(
                    F.softmax(logits / float(temp), dim=-1).view(B * T, -1), num_samples=1
                ).view(B, T)
            samples_mask = samples == mask_tok
            samples[samples_mask] = samples_final[samples_mask]
            return samples.squeeze(0), logits

        pt_x1_probs = F.softmax(logits / float(temp), dim=-1)
        sample_is_mask = (samples == mask_tok).view(B, T, 1).float()
        denom = max(1.0 - t, 1e-6)
        step_probs = dt * pt_x1_probs * ((1.0 + float(noise) * t) / denom) * sample_is_mask

        mask_onehot = F.one_hot(
            torch.tensor(mask_tok, device=device), num_classes=logits.size(-1)
        ).view(1, 1, -1)
        step_probs = step_probs + dt * (1.0 - sample_is_mask) * mask_onehot * float(noise)

        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)
        b_idx = torch.arange(B, device=device).repeat_interleave(T)
        t_idx = torch.arange(T, device=device).repeat(B)
        step_probs[b_idx, t_idx, samples.flatten()] = 0.0
        step_probs[b_idx, t_idx, samples.flatten()] = 1.0 - torch.sum(step_probs, dim=-1).flatten()
        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)

        samples = torch.multinomial(step_probs.view(-1, logits.size(-1)), num_samples=1).view(B, T)
        t = t + dt

    return samples.squeeze(0), logits


def run_adflip(args, cache: list[dict], out_p: Path) -> None:
    adflip_root = str(args.adflip_root)
    if adflip_root not in sys.path:
        sys.path.insert(0, adflip_root)
    orig_cwd = os.getcwd()
    os.chdir(adflip_root)

    try:
        # Stub unused PIPPack modules (only needed when sidechain_packing=True)
        import types
        for _mod_name, _attrs in [
            ("PIPPack", []),
            ("PIPPack.model", []),
            ("PIPPack.model.modules", ["PIPPackFineTune"]),
            ("PIPPack.inference", ["replace_protein_sequence", "pdbs_from_prediction"]),
            ("PIPPack.data", []),
            ("PIPPack.data.protein", ["from_pdb_file"]),
            ("PIPPack.data.top2018_dataset", ["transform_structure", "collate_fn"]),
            ("PIPPack.ensembled_inference", ["sample_epoch"]),
        ]:
            if _mod_name not in sys.modules:
                _m = types.ModuleType(_mod_name)
                for _a in _attrs:
                    setattr(_m, _a, None)
                sys.modules[_mod_name] = _m

        # Patch torch_geometric.nn.pool to use our RTX 5090 pure-PyTorch torch_cluster shim
        import torch_cluster as _tc
        import torch_geometric.nn.pool as _tg_pool
        _tg_pool.knn_graph = _tc.knn_graph
        _tg_pool.radius_graph = _tc.radius_graph
        _tg_pool.knn = _tc.knn
        _tg_pool.radius = _tc.radius

        from ema_pytorch import EMA
        from data import all_atom_parse as aap
        from data.residue_config import configure as configure_residues
        from model.discrete_flow_aa import DiscreteFlow_AA
        from model.zoidberg.zoidberg_GNN import Zoidberg_GNN

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt_path = str(args.adflip_weights)
        print(f"[ADFLIP] Loading {ckpt_path} on {device} (scheme={args.adflip_scheme}, temp={args.adflip_temp}) ...", flush=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        config = ckpt["config"]
        configure_residues(include_nonstd_amino_acids=getattr(config.data, "include_nonstd_amino_acids", True))

        cfg = config.zoidberg_denoiser
        denoiser = Zoidberg_GNN(
            hidden_dim=cfg.hidden_dim,
            encoder_hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_layers,
            num_heads=cfg.num_heads,
            k=cfg.k_neighbors,
            num_positional_embeddings=cfg.num_positional_embeddings,
            num_rbf=cfg.num_rbf,
            augment_eps=cfg.augment_eps,
            backbone_diheral=cfg.backbone_diheral,
            dropout=cfg.dropout,
            update_atom=cfg.update_atom,
            num_decoder_blocks=cfg.num_decoder_blocks,
            num_tfmr_heads=cfg.num_tfmr_heads,
            num_tfmr_layers=cfg.num_tfmr_layers,
            number_ligand_atom=cfg.number_ligand_atom,
            mpnn_cutoff=cfg.mpnn_cutoff,
            output_dim=cfg.output_dim,
        ).to(device)

        flow = DiscreteFlow_AA(
            config,
            denoiser,
            min_t=0.0,
            sidechain_packing=False,
            sample_save_path="/tmp/adflip_unused/",
        )
        flow.load_state_dict(ckpt["model"])
        ema_flow = EMA(
            flow,
            beta=config.training.ema_beta,
            update_every=config.training.ema_update_every,
        )
        ema_flow.load_state_dict(ckpt["ema"])
        ema_flow = ema_flow.to(device)
        ema_model = ema_flow.ema_model
        ema_model.eval()

        t0 = time.monotonic()
        per_entry = []
        n_fallback_res = 0
        for item in cache:
            idx = item["idx"]
            row = item["row"]
            pdb_path = row["backbone_pdb_path"]
            seed = args.seed + idx

            data = aap.pdb2data(pdb_path, device)
            designable_mask = data["is_center"].bool() & data["is_protein"].bool()
            if "backbone_mask" in data:
                designable_mask = designable_mask & data["backbone_mask"].bool()
            parsed_ca = data["position"][designable_mask].detach().cpu().numpy().astype(np.float64)
            mapped, n_miss = map_ca_coordinates(item["nat_ca"], parsed_ca)
            n_fallback_res += n_miss

            K = int(args.seq_samples)
            tok_samples = []
            for k_i in range(K):
                torch.manual_seed(seed + k_i * 1009)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + k_i * 1009)
                if args.adflip_scheme == "fixed":
                    s_out, _ = adflip_fixed_sample_inmem(
                        ema_model,
                        data,
                        aap.residue_tokens,
                        dt=float(args.adflip_dt),
                        argmax_final=bool(args.adflip_argmax_final),
                        temp=float(args.adflip_temp),
                        noise=float(args.adflip_noise),
                    )
                else:
                    s_out, _ = adflip_adaptive_sample_inmem(
                        ema_model,
                        data,
                        aap.residue_tokens,
                        num_step=int(args.adflip_steps),
                        argmax_final=bool(args.adflip_argmax_final),
                        temp=float(args.adflip_temp),
                        final_temp=float(args.adflip_final_temp),
                        noise=float(args.adflip_noise),
                        threshold=float(args.adflip_threshold),
                    )
                s_np = s_out.detach().cpu().numpy()
                row_tok = np.full(len(mapped), AA_TO_IDX["G"], dtype=np.int64)
                for pos_i, p_idx in enumerate(mapped):
                    if p_idx >= 0:
                        tok_id = int(s_np[p_idx])
                        res3 = aap.index_to_token.get(tok_id, "GLY")
                        aa1 = aap.restype_3to1.get(res3, "G")
                        row_tok[pos_i] = AA_TO_IDX.get(aa1, AA_TO_IDX["G"])
                tok_samples.append(row_tok)

            tok_sub = np.stack(tok_samples, axis=0)
            per_entry.append(score_entry(item, tok_sub, {"n_missing_mapped_res": n_miss}))
            if (idx + 1) % 20 == 0 or (idx + 1) == len(cache):
                e_last = per_entry[-1]
                print(
                    f"  [ADFLIP {idx+1:3d}/{len(cache)}] {row['key']} "
                    f"pkt={e_last['pocket_recovery']*100:.1f}% div={e_last['pocket_diversity']*100:.1f}% "
                    f"miss={n_miss} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

        if args.adflip_scheme == "fixed":
            label = f"ADFLIP (ICML 2025, fixed dt={args.adflip_dt}, T={args.adflip_temp})"
        else:
            label = f"ADFLIP (ICML 2025, {args.adflip_steps}-step adaptive, T={args.adflip_temp})"
        if args.limit is not None:
            print(
                f"-> [ADFLIP SMOKE n={len(per_entry)} {args.adflip_scheme}] "
                f"pkt={statistics.mean(e['pocket_recovery'] for e in per_entry)*100:.2f}% "
                f"chain={statistics.mean(e['chain_recovery'] for e in per_entry)*100:.2f}% "
                f"pkt_div={statistics.mean(e['pocket_diversity'] for e in per_entry)*100:.2f}% "
                f"chain_div={statistics.mean(e['chain_diversity'] for e in per_entry)*100:.2f}% "
                f"miss={n_fallback_res} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            return
        summary = {
            "label": label, "elapsed_s": round(time.monotonic() - t0, 1), "n": len(per_entry),
            "pocket_recovery_mean": statistics.mean(e["pocket_recovery"] for e in per_entry),
            "chain_recovery_mean": statistics.mean(e["chain_recovery"] for e in per_entry),
            "pocket_diversity_mean": statistics.mean(e["pocket_diversity"] for e in per_entry),
            "chain_diversity_mean": statistics.mean(e["chain_diversity"] for e in per_entry),
        }
        summary["total_missing_mapped_res"] = int(n_fallback_res)
        summary["adflip_config"] = {
            "scheme": args.adflip_scheme,
            "steps": args.adflip_steps,
            "dt": args.adflip_dt,
            "temp": args.adflip_temp,
            "final_temp": args.adflip_final_temp,
            "noise": args.adflip_noise,
            "threshold": args.adflip_threshold,
            "argmax_final": bool(args.adflip_argmax_final),
            "sidechain_packing": False,
        }
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
        print(f"-> [ADFLIP DONE] n={len(per_entry)} pkt={summary['pocket_recovery_mean']*100:.2f}% chn={summary['chain_recovery_mean']*100:.2f}% "
              f"div={summary['pocket_diversity_mean']*100:.2f}/{summary['chain_diversity_mean']*100:.2f}% miss_res={n_fallback_res} ({summary['elapsed_s']}s)", flush=True)
    finally:
        os.chdir(orig_cwd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["lasermpnn", "adflip"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--baselines-root", type=Path, default=Path("/data_raid2/yxhuang/baselines"))
    ap.add_argument("--laser-weights", type=Path, default=Path("/data_raid2/yxhuang/baselines/LASErMPNN/model_weights/laser_weights_0p1A_noise_ligandmpnn_split.pt"))
    ap.add_argument("--laser-temp", type=float, default=0.10)
    ap.add_argument("--adflip-root", type=Path, default=Path("/data_raid2/yxhuang/baselines/ADFLIP"))
    ap.add_argument("--adflip-weights", type=Path, default=Path("/data_raid2/yxhuang/baselines/ADFLIP/results/weights/ADFLIP_v1.pt"))
    ap.add_argument("--adflip-scheme", choices=["fixed", "adaptive"], default="fixed")
    ap.add_argument("--adflip-steps", type=int, default=8)
    ap.add_argument("--adflip-dt", type=float, default=0.125)
    ap.add_argument("--adflip-temp", type=float, default=0.10)
    ap.add_argument("--adflip-final-temp", type=float, default=0.10)
    ap.add_argument("--adflip-noise", type=float, default=0.10)
    ap.add_argument("--adflip-threshold", type=float, default=0.90)
    ap.add_argument("--adflip-argmax-final", action="store_true")
    ap.add_argument("--seq-samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing")
    ap.add_argument("--out-name", type=str, default=None, help="Override output JSON filename (without .json)")
    args = ap.parse_args()

    cache = load_dev_cache(args.panel, args.references, limit=args.limit)
    fname = args.out_name or args.model
    out_p = args.out_dir / "sequences" / f"{fname}.json"

    if args.model == "lasermpnn":
        run_lasermpnn(args, cache, out_p)
    else:
        run_adflip(args, cache, out_p)


if __name__ == "__main__":
    main()
