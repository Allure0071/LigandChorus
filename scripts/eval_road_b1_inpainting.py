#!/usr/bin/env python3
"""Road B-1 Benchmark: Catalytic-Site Scaffolding / Inpainting on EnzBench-Dev.

Locks ONLY verified catalytic core residues F (1-3% of chain length: M-CSA / UniProt ACT_SITE
and/or direct catalytic-metal coordinating H/C/D/E sites) and redesigns the 2nd-shell support
network, remaining binding pocket, and outer scaffold across all baselines under an identical
pure-backbone + ligand + fixed-AA-identity contract (zero fixed-residue sidechain coordinates):

  Baselines:
    - proteinmpnn      : Official ProteinMPNN (v_48_020, T=0.10, no ligand)
    - official_ar      : Official LigandMPNN (AR, T=0.10, use_side_chain_context=False)
    - lasermpnn        : LASErMPNN (0.1A split, T=0.10, fix_beta=True on backbone-only PDB)
    - adflip           : ADFLIP (ICML 2025, fixed 8-step CTMC inpainting, T=0.10)
  LigandChorus:
    - v3_m5_warm_8p2   : V3-M5 On-Policy (8+2, 0.26/0.32, sb=-0.15, BF16)
    - v3_m5_co_8p2     : V3-M5 On-Policy (8+2, 0.26/0.32, sb=0.00, BF16)
    - v3_m5_strict_3p1 : V3-M5 On-Policy (3+1, 0.30/0.36, sb=0.00, BF16)
    - (optional) v3_stage2_8p2

Stages:
  - seq      : Catalytic-core-locked sequence design (K=10) + 2nd-shell / unfixed-pocket metrics
               + internal Road-A ablation delta_inpaint (computed on exact same unfixed sites).
  - protenix : True-Holo Protenix-Mini-ISM v0.5.0 (-e 5, K=2) on WT-foldable Road B-1 enzymes,
               measuring motif_bb_RMSD (N/CA/C/O), motif_cb_RMSD, motif-ligand distance error,
               heavy-atom ligand_RMSD, clash-free rate, and strict Holo pass rate.
  - summary  : Unified Road B-1 report + 10,000-resample Paired Bootstrap 95% CIs vs Official AR
               and Road A free-design delta_inpaint comparison.

Strictly NEVER touches sealed EnzBench-Blind.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ligandchorus._vendor.model_utils import ProteinMPNN
from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import kabsch_rmsd_and_tm, paired_bootstrap_ci
from ligandchorus.infer import infer_record
from ligandchorus.models import DecodingPreset, load_checkpoint, load_decoding_presets
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence

from road_b1_quality import (
    compute_clashes_detailed,
    coverage,
    entity_count,
    index_families,
    inventory,
    protein_elements_from_res_heavy,
    quality_report,
    summary_with_quality,
)
from ligand_inventory import check_cached_context, save_context
from eval_enzbench_dev_3d import (
    compute_catalytic_metal_sites,
    kabsch_full,
    load_official_proteinmpnn,
    load_panel_and_refs,
    target_chain_indices,
    thermal_guard,
)
from eval_road_a_v31_audit import (
    compute_clashes,
    match_ligand_entities,
    parse_cif_full,
    parse_native_hetatm_entities,
)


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
            result[key] = value.to_dict() if isinstance(value, Config) else value
        return result


def map_ca_coordinates(nat_ca: np.ndarray, parsed_ca: np.ndarray, max_dist: float = 0.25) -> tuple[np.ndarray, int]:
    """Map each native target-chain CA coordinate to the closest parsed residue index."""
    if len(parsed_ca) == 0:
        return np.full(len(nat_ca), -1, dtype=np.int64), len(nat_ca)
    diff = nat_ca[:, None, :] - parsed_ca[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    best = np.argmin(d2, axis=-1)
    best_d = np.sqrt(d2[np.arange(len(nat_ca)), best])
    mapped = np.where(best_d <= max_dist, best, -1).astype(np.int64)
    return mapped, int((mapped < 0).sum())

AA1_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
POLAR_HBOND_AA = {AA_TO_IDX[a] for a in ("C", "D", "E", "H", "K", "N", "Q", "R", "S", "T", "W", "Y")}

DEFAULT_MODELS = [
    "proteinmpnn",
    "official_ar",
    "lasermpnn",
    "adflip",
    "v3_m5_warm_8p2",
    "v3_m5_co_8p2",
    "v3_m5_strict_3p1",
]


def compute_virtual_cb(X: np.ndarray) -> np.ndarray:
    """Compute virtual CB coordinates from backbone [L, 4, 3] (N, CA, C, O)."""
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


def compute_second_shell_positions(
    X_ch: np.ndarray,
    fixed_local: list[int],
    *,
    cutoff: float = 6.5,
) -> list[int]:
    """Identify unfixed 2nd-shell support residues within `cutoff` A (CA/vCB) of any fixed anchor."""
    L = X_ch.shape[0]
    if not fixed_local or L == 0:
        return []
    fixed_set = set(int(p) for p in fixed_local)
    ca = X_ch[:, 1, :]
    cb = compute_virtual_cb(X_ch)
    f_idx = sorted(fixed_set)
    f_ca = ca[f_idx]
    f_cb = cb[f_idx]

    d_ca_ca = np.linalg.norm(ca[:, None, :] - f_ca[None, :, :], axis=-1)
    d_cb_cb = np.linalg.norm(cb[:, None, :] - f_cb[None, :, :], axis=-1)
    d_cb_ca = np.linalg.norm(cb[:, None, :] - f_ca[None, :, :], axis=-1)
    d_ca_cb = np.linalg.norm(ca[:, None, :] - f_cb[None, :, :], axis=-1)
    d_min = np.minimum(np.minimum(d_ca_ca, d_cb_cb), np.minimum(d_cb_ca, d_ca_cb)).min(axis=-1)
    return [int(i) for i in np.flatnonzero(d_min <= cutoff) if int(i) not in fixed_set]


def build_anchor_entry(
    row: dict,
    rec: dict,
    ch_idx: np.ndarray,
    ref: dict,
    mcsa_entry: dict | None,
    *,
    second_shell_cutoff: float = 6.5,
) -> dict | None:
    """Build Road B-1 catalytic anchor & 2nd-shell specification for one enzyme, or None if no anchors."""
    native_seq = ref["native_sequence"]
    native_tok = np.array([AA_TO_IDX.get(ch, 20) for ch in native_seq], dtype=np.int64)
    L = len(native_tok)
    X_ch = np.asarray(rec["X"], dtype=np.float64)[ch_idx]

    cat_metal = compute_catalytic_metal_sites(rec, ch_idx, native_tok)
    metal_pos = sorted({int(p) for p in cat_metal["metal_hcde"] if 0 <= int(p) < L})
    mcsa_pos = sorted(
        {
            int(p)
            for p in (
                mcsa_entry.get("catalytic_positions_0based", mcsa_entry.get("mcsa_positions_0based", []))
                if mcsa_entry
                else []
            )
            if 0 <= int(p) < L
        }
    )

    fixed_local = sorted(set(metal_pos) | set(mcsa_pos))
    if not fixed_local:
        return None

    if metal_pos and mcsa_pos:
        anchor_type = "both"
    elif metal_pos:
        anchor_type = "metal"
    else:
        anchor_type = "mcsa_uniprot"

    fixed_set = set(fixed_local)
    pkt_pos = sorted({int(p) for p in ref.get("pocket_positions", []) if 0 <= int(p) < L})
    unfixed_pkt = [p for p in pkt_pos if p not in fixed_set]
    unfixed_chain = [i for i in range(L) if i not in fixed_set]
    second_shell = compute_second_shell_positions(X_ch, fixed_local, cutoff=second_shell_cutoff)

    return {
        "key": row["key"],
        "modality": row.get("modality"),
        "ec1": row.get("ec1"),
        "family_id": row.get("family_id"),
        "is_post_lmpnn": bool(row.get("is_post_lmpnn", False)),
        "length": L,
        "anchor_type": anchor_type,
        "metal_positions_0based": metal_pos,
        "mcsa_positions_0based": mcsa_pos,
        "fixed_positions_0based": fixed_local,
        "fixed_residues": [{"pos": p, "aa": native_seq[p]} for p in fixed_local],
        "fixed_frac": round(len(fixed_local) / max(1, L), 5),
        "second_shell_positions_0based": second_shell,
        "unfixed_pocket_positions_0based": unfixed_pkt,
        "unfixed_chain_positions_0based": unfixed_chain,
    }


def _subset_recovery_and_diversity(tokens: np.ndarray, native: np.ndarray, positions: list[int]) -> tuple[float | None, float | None]:
    """Mean sequence recovery and pairwise diversity strictly on `positions`."""
    if not positions:
        return None, None
    idx = np.asarray(positions, dtype=np.int64)
    sub = tokens[:, idx]
    rec = float((sub == native[None, idx]).mean())
    n_k = sub.shape[0]
    if n_k < 2:
        div = 0.0
    else:
        diff = (sub[:, None, :] != sub[None, :, :]).mean(axis=-1)
        iu = np.triu_indices(n_k, k=1)
        div = float(diff[iu].mean())
    return rec, div


def score_inpainting_tokens(
    tok_sub: np.ndarray,
    native_tok: np.ndarray,
    anchor: dict,
    *,
    require_locked: bool = True,
) -> dict:
    """Compute Road B-1 sequence metrics strictly on unfixed regions + verify 100% anchor lock."""
    fixed_pos = anchor["fixed_positions_0based"]
    sec_pos = anchor["second_shell_positions_0based"]
    upkt_pos = anchor["unfixed_pocket_positions_0based"]
    uchn_pos = anchor["unfixed_chain_positions_0based"]

    fixed_match = float((tok_sub[:, fixed_pos] == native_tok[None, fixed_pos]).mean())
    if require_locked and fixed_match < 1.0 - 1e-12:
        raise AssertionError(
            f"Fixed catalytic anchor violation on {anchor['key']}: "
            f"lock_rate={fixed_match:.4f} (expected 1.0000 on positions {fixed_pos})"
        )

    sec_rec, sec_div = _subset_recovery_and_diversity(tok_sub, native_tok, sec_pos)
    upkt_rec, upkt_div = _subset_recovery_and_diversity(tok_sub, native_tok, upkt_pos)
    uchn_rec, uchn_div = _subset_recovery_and_diversity(tok_sub, native_tok, uchn_pos)

    # Polar / H-bond support preservation on natively polar 2nd-shell positions
    sec_polar_pos = [p for p in sec_pos if int(native_tok[p]) in POLAR_HBOND_AA]
    if sec_polar_pos:
        sec_polar_ret = float(np.isin(tok_sub[:, sec_polar_pos], list(POLAR_HBOND_AA)).mean())
    else:
        sec_polar_ret = None

    return {
        "anchor_lock_rate": round(fixed_match, 5),
        "n_fixed": int(len(fixed_pos)),
        "n_second_shell": int(len(sec_pos)),
        "n_second_shell_polar": int(len(sec_polar_pos)),
        "n_unfixed_pocket": int(len(upkt_pos)),
        "second_shell_recovery": round(sec_rec, 5) if sec_rec is not None else None,
        "second_shell_diversity": round(sec_div, 5) if sec_div is not None else None,
        "second_shell_polar_retention": round(sec_polar_ret, 5) if sec_polar_ret is not None else None,
        "unfixed_pocket_recovery": round(upkt_rec, 5) if upkt_rec is not None else None,
        "unfixed_pocket_diversity": round(upkt_div, 5) if upkt_div is not None else None,
        "unfixed_chain_recovery": round(uchn_rec, 5) if uchn_rec is not None else None,
        "unfixed_chain_diversity": round(uchn_div, 5) if uchn_div is not None else None,
    }


def load_official_ar_no_sidechain(weights_path: Path, device: torch.device) -> ProteinMPNN:
    """Load Official LigandMPNN with `ligand_mpnn_use_side_chain_context=False` (strict Road B-1 contract)."""
    model = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=32,
        device=device,
        atom_context_num=25,
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=False,
    ).to(device)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def sample_ar_inpaint(
    model: ProteinMPNN,
    rec: dict,
    device: torch.device,
    *,
    full_fixed_positions: list[int],
    fixed_token_map: dict[int, int],
    samples: int,
    temperature: float,
    seed: int,
) -> torch.Tensor:
    """Sample Official LigandMPNN / ProteinMPNN with catalytic anchors locked (chain_mask=0, S=native)."""
    feat = structure_to_feature_dict(rec, device, include_ctx48=False)
    L = feat["S"].shape[1]

    # Blind all non-fixed positions to <MASK>=20 and inject native tokens ONLY at fixed anchors
    S_in = torch.full((1, L), 20, dtype=torch.long, device=device)
    chain_mask = feat["chain_mask"].clone()
    for pos in full_fixed_positions:
        S_in[0, pos] = int(fixed_token_map[pos])
        chain_mask[0, pos] = 0.0

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    f = dict(feat)
    f["S"] = S_in
    f["chain_mask"] = chain_mask
    f["batch_size"] = samples
    f["temperature"] = float(temperature)
    f["randn"] = torch.randn((samples, L), device=device)
    bias = feat["bias"].clone()
    bias[:, :, 20] = -1e8
    f["bias"] = bias
    out = model.sample(f)
    return out["S"]


def sample_v3_inpaint(
    model,
    kind: str,
    rec: dict,
    device: torch.device,
    preset: DecodingPreset,
    *,
    full_fixed_positions: list[int],
    fixed_token_map: dict[int, int],
    samples: int,
    seed: int,
) -> torch.Tensor:
    """Sample LigandChorus V3 / V3-M5 with explicit catalytic anchor tokens (blind elsewhere)."""
    L = int(len(rec["S"]))
    ft = torch.full((1, L), 20, dtype=torch.long, device=device)
    for pos in full_fixed_positions:
        ft[0, pos] = int(fixed_token_map[pos])
    return infer_record(
        model,
        kind,
        rec,
        device,
        preset,
        samples=samples,
        seed=seed,
        fixed_positions=full_fixed_positions,
        fixed_tokens=ft,
    )


def write_fixed_beta_backbone_pdb(
    src_pdb: Path,
    dst_pdb: Path,
    fixed_ca_to_res3: list[tuple[np.ndarray, str]],
    *,
    max_dist: float = 0.25,
) -> int:
    """Create a backbone-only PDB for LASErMPNN (`fix_beta=True`):
      - All non-fixed protein ATOM lines get B-factor = 0.00 (designable, all-GLY intact).
      - Fixed catalytic residues (matched by 3D CA coord < max_dist A) get resname = native 3-letter AA
        and B-factor = 1.00 (locked identity, backbone atoms only, ZERO sidechain coords).
      - All HETATM ligand/ion lines are copied verbatim.

    Returns the number of matched fixed residues.
    """
    lines = src_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
    # First pass: locate CA coordinates per residue key (chain, resseq, icode)
    res_ca: dict[tuple[str, str, str], np.ndarray] = {}
    for ln in lines:
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            key = (ln[21:22], ln[22:26], ln[26:27])
            res_ca[key] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)

    res_keys = list(res_ca.keys())
    ca_arr = np.stack([res_ca[k] for k in res_keys], axis=0) if res_keys else np.zeros((0, 3), dtype=np.float64)

    fixed_res_map: dict[tuple[str, str, str], str] = {}
    for target_ca, res3 in fixed_ca_to_res3:
        if len(ca_arr) == 0:
            continue
        dists = np.linalg.norm(ca_arr - target_ca[None, :], axis=-1)
        best = int(np.argmin(dists))
        if float(dists[best]) <= max_dist:
            fixed_res_map[res_keys[best]] = res3

    out_lines = []
    for ln in lines:
        if ln.startswith("ATOM  "):
            padded = ln.ljust(66)
            key = (padded[21:22], padded[22:26], padded[26:27])
            if key in fixed_res_map:
                res3 = fixed_res_map[key].rjust(3)[:3]
                new_ln = padded[:17] + res3 + padded[20:60] + "  1.00" + padded[66:]
            else:
                new_ln = padded[:60] + "  0.00" + padded[66:]
            out_lines.append(new_ln.rstrip())
        else:
            out_lines.append(ln)

    dst_pdb.parent.mkdir(parents=True, exist_ok=True)
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(fixed_res_map)


@torch.no_grad()
def adflip_fixed_sample_inpaint(
    flow_model,
    data: dict,
    residue_tokens: dict,
    *,
    fixed_indices: list[int],
    fixed_token_ids: list[int],
    dt: float = 0.125,
    argmax_final: bool = False,
    temp: float = 0.10,
    noise: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-step CTMC discrete-flow inpainting for ADFLIP with pinned catalytic anchors."""
    device = data["residue_token"].device
    designable_mask = data["is_center"].bool() & data["is_protein"].bool()
    if "backbone_mask" in data:
        designable_mask = designable_mask & data["backbone_mask"].bool()
    n_des = int(designable_mask.sum().item())
    if n_des == 0:
        raise ValueError("No designable protein residues")

    mask_tok = residue_tokens["<MASK>"]
    samples = torch.full((1, n_des), mask_tok, dtype=torch.long, device=device)
    fixed_mask = torch.zeros((1, n_des), dtype=torch.bool, device=device)
    fixed_vals = torch.full((1, n_des), mask_tok, dtype=torch.long, device=device)
    for idx_f, tok_f in zip(fixed_indices, fixed_token_ids):
        samples[0, idx_f] = int(tok_f)
        fixed_mask[0, idx_f] = True
        fixed_vals[0, idx_f] = int(tok_f)

    B, T = samples.size()
    t = 0.0
    while t <= 1.0:
        # Clock passed to denoiser reflects true known fraction >= t
        known_frac = float((samples != mask_tok).float().mean().item())
        t_model = max(t, known_frac) if t < 1.0 else 1.0
        _, noisy_data = flow_model.corrupt_data_by_sample(data, t_model, samples)
        logits, _ = flow_model.model(noisy_data, torch.tensor([[t_model]], device=device))

        if round(t, 3) >= 1.0 or dt >= 1.0:
            if argmax_final:
                samples_final = logits.argmax(dim=-1).view(B, T)
            else:
                samples_final = torch.multinomial(
                    F.softmax(logits / float(temp), dim=-1).view(B * T, -1), num_samples=1
                ).view(B, T)
            samples_mask = (samples == mask_tok) & (~fixed_mask)
            samples[samples_mask] = samples_final[samples_mask]
            samples = torch.where(fixed_mask, fixed_vals, samples)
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

        sampled_next = torch.multinomial(step_probs.view(-1, logits.size(-1)), num_samples=1).view(B, T)
        samples = torch.where(fixed_mask, fixed_vals, sampled_next)
        t = t + dt

    samples = torch.where(fixed_mask, fixed_vals, samples)
    return samples.squeeze(0), logits


def build_road_b1_cache(
    panel_path: Path,
    refs_path: Path,
    mcsa_manifest_path: Path,
    *,
    second_shell_cutoff: float = 6.5,
    limit: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build ordered Road B-1 cache of EnzBench-Dev enzymes with verified catalytic anchors."""
    rows, refs = load_panel_and_refs(panel_path, refs_path)
    mcsa_data = json.loads(mcsa_manifest_path.read_text(encoding="utf-8"))
    mcsa_by_key = {e["key"]: e for e in mcsa_data.get("entries", [])}

    cache = []
    manifest_entries = []
    for row in rows:
        if not str(row.get("group", "")).startswith("enzyme"):
            continue
        rec = load_record(Path(row["e18_input_path"]))
        ch_idx = target_chain_indices(row, rec)
        ref = refs[row["key"]]
        anchor = build_anchor_entry(
            row,
            rec,
            ch_idx,
            ref,
            mcsa_by_key.get(row["key"]),
            second_shell_cutoff=second_shell_cutoff,
        )
        if anchor is None:
            continue
        native_tok = np.array([AA_TO_IDX.get(ch, 20) for ch in ref["native_sequence"]], dtype=np.int64)
        nat_x = np.asarray(rec["X"], dtype=np.float64)[ch_idx]  # [L, 4, 3]
        nat_ca = nat_x[:, 1, :]
        full_fixed = [int(ch_idx[p]) for p in anchor["fixed_positions_0based"]]
        fixed_tok_map = {int(ch_idx[p]): int(native_tok[p]) for p in anchor["fixed_positions_0based"]}
        cache.append(
            {
                "idx": len(cache),
                "row": row,
                "rec": rec,
                "ch_idx": ch_idx,
                "ref": ref,
                "native_tok": native_tok,
                "nat_x": nat_x,
                "nat_ca": nat_ca,
                "anchor": anchor,
                "full_fixed": full_fixed,
                "fixed_tok_map": fixed_tok_map,
            }
        )
        manifest_entries.append(anchor)
        if limit is not None and len(cache) >= limit:
            break
    return cache, manifest_entries


def run_lasermpnn_inpaint(args, cache: list[dict], out_p: Path) -> None:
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
    print(f"[Road B-1 | LASErMPNN] Loading {args.laser_weights} on {device} ...", flush=True)
    model, params = load_model_from_parameter_dict(str(args.laser_weights), device, strict=True)

    cache_jsonl = out_p.with_suffix(".jsonl")
    done_map: dict[str, dict] = {}
    if cache_jsonl.is_file() and not args.overwrite and args.limit is None:
        for ln in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                done_map[d["key"]] = d
        if done_map:
            print(f"[Road B-1 | LASErMPNN] Resuming {len(done_map)}/{len(cache)} cached entries", flush=True)

    t0 = time.monotonic()
    per_entry = []
    with tempfile.TemporaryDirectory(prefix="road_b1_laser_") as tmpdir:
        tmp_root = Path(tmpdir)
        for item in cache:
            idx = item["idx"]
            row = item["row"]
            anchor = item["anchor"]
            if row["key"] in done_map:
                per_entry.append(done_map[row["key"]])
                continue

            fixed_ca_res3 = [
                (item["nat_ca"][p], AA1_TO_3[item["ref"]["native_sequence"][p]])
                for p in anchor["fixed_positions_0based"]
            ]
            mod_pdb = tmp_root / f"{row['key']}_fixbeta.pdb"
            n_matched = write_fixed_beta_backbone_pdb(Path(row["backbone_pdb_path"]), mod_pdb, fixed_ca_res3)
            if n_matched != len(fixed_ca_res3):
                raise RuntimeError(
                    f"[LASErMPNN] Only matched {n_matched}/{len(fixed_ca_res3)} fixed CA coords on {row['key']}"
                )

            protein_hv = get_protein_hierview(str(mod_pdb))
            data = ProteinComplexData(
                protein_hv,
                row["key"],
                treat_noncanonical_as_ligand=False,
                verbose=False,
            )
            clean_elems = []
            for el in data.ligand_info.atom_elements:
                e_norm = str(el).strip().capitalize()
                if e_norm not in atom_to_atomic_number:
                    e_norm = "C"
                clean_elems.append(e_norm)
            data.ligand_info.atom_elements = clean_elems

            parsed_ca = data.heavy_atom_coords[:, 1, :].detach().cpu().numpy().astype(np.float64)
            mapped, n_miss = map_ca_coordinates(item["nat_ca"], parsed_ca)
            n_parsed = int(data.heavy_atom_coords.shape[0])

            K = int(args.seq_samples)
            chunk = 5 if n_parsed > 600 else K
            tok_samples = []
            done = 0
            seed = args.seed + idx
            while done < K:
                cur_k = min(chunk, K - done)
                torch.manual_seed(seed + done * 1009)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + done * 1009)
                batch_data = data.output_batch_data(fix_beta=True, num_copies=cur_k)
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
            entry_d = _build_seq_entry_record(item, tok_sub, extra={"n_missing_mapped_res": n_miss})
            per_entry.append(entry_d)
            if args.limit is None:
                cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with cache_jsonl.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(entry_d) + "\n")
            if (idx + 1) % 5 == 0 or (idx + 1) == len(cache):
                print(
                    f"  [LASErMPNN {idx+1:2d}/{len(cache)}] {row['key']} ({anchor['anchor_type']}) "
                    f"lock={entry_d['anchor_lock_rate']*100:.0f}% "
                    f"sec2={_fmt_pct(entry_d['second_shell_recovery'])} "
                    f"upkt={_fmt_pct(entry_d['unfixed_pocket_recovery'])} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    summary = summarize_b1_seq_entries(per_entry, f"LASErMPNN (fix_beta, T={args.laser_temp:.2f})", round(time.monotonic() - t0, 1))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")


def run_adflip_inpaint(args, cache: list[dict], out_p: Path) -> None:
    adflip_root = str(args.adflip_root)
    if adflip_root not in sys.path:
        sys.path.insert(0, adflip_root)
    orig_cwd = os.getcwd()
    os.chdir(adflip_root)
    try:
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

        # Register Config in __main__ if needed for torch.load unpickling
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and not hasattr(main_mod, "Config"):
            setattr(main_mod, "Config", Config)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[Road B-1 | ADFLIP] Loading {args.adflip_weights} on {device} ...", flush=True)
        ckpt = torch.load(str(args.adflip_weights), map_location="cpu", weights_only=False)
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
        ema_model = ema_flow.to(device).ema_model.eval()

        t0 = time.monotonic()
        per_entry = []
        for item in cache:
            idx = item["idx"]
            row = item["row"]
            anchor = item["anchor"]
            seed = args.seed + idx

            data = aap.pdb2data(row["backbone_pdb_path"], device)
            designable_mask = data["is_center"].bool() & data["is_protein"].bool()
            if "backbone_mask" in data:
                designable_mask = designable_mask & data["backbone_mask"].bool()
            parsed_ca = data["position"][designable_mask].detach().cpu().numpy().astype(np.float64)
            mapped, n_miss = map_ca_coordinates(item["nat_ca"], parsed_ca)

            fixed_indices, fixed_token_ids = [], []
            for p in anchor["fixed_positions_0based"]:
                p_idx = int(mapped[p])
                if p_idx < 0:
                    raise RuntimeError(f"[ADFLIP] Failed to map fixed position {p} on {row['key']}")
                aa1 = item["ref"]["native_sequence"][p]
                res3 = AA1_TO_3[aa1]
                fixed_indices.append(p_idx)
                fixed_token_ids.append(int(aap.residue_tokens[res3]))

            K = int(args.seq_samples)
            tok_samples = []
            for k_i in range(K):
                torch.manual_seed(seed + k_i * 1009)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + k_i * 1009)
                s_out, _ = adflip_fixed_sample_inpaint(
                    ema_model,
                    data,
                    aap.residue_tokens,
                    fixed_indices=fixed_indices,
                    fixed_token_ids=fixed_token_ids,
                    dt=float(args.adflip_dt),
                    argmax_final=False,
                    temp=float(args.adflip_temp),
                    noise=float(args.adflip_noise),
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
            entry_d = _build_seq_entry_record(item, tok_sub, extra={"n_missing_mapped_res": n_miss})
            per_entry.append(entry_d)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(cache):
                print(
                    f"  [ADFLIP {idx+1:2d}/{len(cache)}] {row['key']} ({anchor['anchor_type']}) "
                    f"lock={entry_d['anchor_lock_rate']*100:.0f}% "
                    f"sec2={_fmt_pct(entry_d['second_shell_recovery'])} "
                    f"upkt={_fmt_pct(entry_d['unfixed_pocket_recovery'])} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

        summary = summarize_b1_seq_entries(
            per_entry,
            f"ADFLIP (ICML 2025, fixed dt={args.adflip_dt}, T={args.adflip_temp})",
            round(time.monotonic() - t0, 1),
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
    finally:
        os.chdir(orig_cwd)


def _fmt_pct(v: float | None) -> str:
    return f"{v*100:.1f}%" if v is not None else "n/a"


def _build_seq_entry_record(item: dict, tok_sub: np.ndarray, extra: dict | None = None) -> dict:
    anchor = item["anchor"]
    metrics = score_inpainting_tokens(tok_sub, item["native_tok"], anchor, require_locked=True)
    seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
    out = {
        "key": anchor["key"],
        "modality": anchor["modality"],
        "ec1": anchor["ec1"],
        "family_id": anchor["family_id"],
        "is_post_lmpnn": anchor["is_post_lmpnn"],
        "length": anchor["length"],
        "anchor_type": anchor["anchor_type"],
        "fixed_positions_0based": anchor["fixed_positions_0based"],
        **metrics,
        "sequences": seqs,
    }
    if extra:
        out.update(extra)
    return out


def summarize_b1_seq_entries(entries: list[dict], label: str, elapsed_s: float) -> dict:
    def _mean_nonnull(xs: list[dict], key: str) -> float | None:
        vals = [e[key] for e in xs if e.get(key) is not None]
        return round(statistics.mean(vals), 5) if vals else None

    def _median_nonnull(xs: list[dict], key: str) -> float | None:
        vals = [e[key] for e in xs if e.get(key) is not None]
        return round(statistics.median(vals), 5) if vals else None

    def _agg(xs: list[dict]) -> dict:
        if not xs:
            return {"n": 0}
        return {
            "n": len(xs),
            "anchor_lock_rate": _mean_nonnull(xs, "anchor_lock_rate"),
            "second_shell_recovery_mean": _mean_nonnull(xs, "second_shell_recovery"),
            "second_shell_recovery_median": _median_nonnull(xs, "second_shell_recovery"),
            "second_shell_diversity_mean": _mean_nonnull(xs, "second_shell_diversity"),
            "second_shell_polar_retention_mean": _mean_nonnull(xs, "second_shell_polar_retention"),
            "unfixed_pocket_recovery_mean": _mean_nonnull(xs, "unfixed_pocket_recovery"),
            "unfixed_pocket_recovery_median": _median_nonnull(xs, "unfixed_pocket_recovery"),
            "unfixed_pocket_diversity_mean": _mean_nonnull(xs, "unfixed_pocket_diversity"),
            "unfixed_chain_recovery_mean": _mean_nonnull(xs, "unfixed_chain_recovery"),
            "unfixed_chain_diversity_mean": _mean_nonnull(xs, "unfixed_chain_diversity"),
        }

    metal_xs = [e for e in entries if e["anchor_type"] in ("metal", "both")]
    nonmetal_mcsa_xs = [e for e in entries if e["anchor_type"] == "mcsa_uniprot"]
    mcsa_all_xs = [e for e in entries if e["anchor_type"] in ("mcsa_uniprot", "both")]
    post_xs = [e for e in entries if e["is_post_lmpnn"]]

    return {
        "label": label,
        "elapsed_s": elapsed_s,
        "all_anchors": _agg(entries),
        "metal_anchors": _agg(metal_xs),
        "mcsa_nonmetal_anchors": _agg(nonmetal_mcsa_xs),
        "mcsa_all_anchors": _agg(mcsa_all_xs),
        "post_lmpnn": _agg(post_xs),
    }


def evaluate_road_a_baseline_on_b1_anchors(
    road_a_seq_path: Path,
    cache: list[dict],
) -> dict[str, dict]:
    """Re-score Road A free-design sequences on exact Road B-1 unfixed sites for apples-to-apples delta_inpaint."""
    if not road_a_seq_path.is_file():
        return {}
    ra_data = json.loads(road_a_seq_path.read_text(encoding="utf-8"))
    by_key = {e["key"]: e for e in ra_data.get("entries", [])}
    out = {}
    for item in cache:
        k = item["anchor"]["key"]
        if k not in by_key:
            continue
        seqs = by_key[k]["sequences"]
        tok_sub = np.array([[AA_TO_IDX.get(c, 20) for c in s] for s in seqs], dtype=np.int64)
        out[k] = score_inpainting_tokens(tok_sub, item["native_tok"], item["anchor"], require_locked=False)
    return out


def build_b1_model_specs(args) -> list[dict]:
    preset_cfg = args.preset_config
    if preset_cfg is None:
        default_cfg = REPO_ROOT / "configs" / "decoding_presets.json"
        if default_cfg.is_file():
            preset_cfg = default_cfg
    presets = load_decoding_presets(preset_cfg)

    def _fmt(prefix: str, p: DecodingPreset) -> str:
        return f"{prefix} ({p.rounds}+{p.refine_rounds}, {p.inside:.2f}/{p.outside:.2f}, sb={p.shell_bonus:+.2f})"

    specs = [
        {
            "name": "proteinmpnn",
            "label": "Official ProteinMPNN (v_48_020, T=0.10)",
            "kind": "proteinmpnn",
            "weights": args.proteinmpnn_weights,
            "temperature": 0.10,
        },
        {
            "name": "official_ar",
            "label": "Official LigandMPNN (AR 0.10, no-SC)",
            "kind": "official_ar",
            "weights": args.ar_weights,
            "temperature": 0.10,
        },
        {
            "name": "lasermpnn",
            "label": f"LASErMPNN (fix_beta, T={args.laser_temp:.2f})",
            "kind": "lasermpnn",
        },
        {
            "name": "adflip",
            "label": f"ADFLIP (ICML 2025, fixed dt={args.adflip_dt}, T={args.adflip_temp:.2f})",
            "kind": "adflip",
        },
        {
            "name": "v3_m5_warm_8p2",
            "label": _fmt("V3-M5 On-Policy", presets["v3_m5_warm_8p2"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_warm_8p2"],
        },
        {
            "name": "v3_m5_co_8p2",
            "label": _fmt("V3-M5 On-Policy", presets["v3_m5_co_8p2"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_co_8p2"],
        },
        {
            "name": "v3_m5_strict_3p1",
            "label": _fmt("V3-M5 On-Policy", presets["v3_m5_strict_3p1"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_strict_3p1"],
        },
    ]
    if args.stage2_weights is not None:
        specs.append(
            {
                "name": "v3_stage2_8p2",
                "label": _fmt("V3 Stage 2", presets["v3_m5_prec_8p2"]),
                "kind": "v3",
                "weights": args.stage2_weights,
                "preset": presets["v3_m5_prec_8p2"],
            }
        )

    allow = set(args.models.split(",")) if args.models else set(DEFAULT_MODELS)
    return [s for s in specs if s["name"] in allow]


def run_stage_seq(args, specs: list[dict], cache: list[dict], out_dir: Path) -> None:
    seq_dir = out_dir / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ar_model = None
    pmpnn_model = None
    loaded_v3: dict[Path, tuple] = {}

    for sp in specs:
        mname = sp["name"]
        out_p = seq_dir / f"{mname}.json"
        if out_p.is_file() and not args.overwrite and args.limit is None:
            print(f"[Road B-1 | seq] Reusing cached {out_p.name}", flush=True)
            continue

        if sp["kind"] == "lasermpnn":
            run_lasermpnn_inpaint(args, cache, out_p)
            continue
        if sp["kind"] == "adflip":
            run_adflip_inpaint(args, cache, out_p)
            continue

        if sp["weights"] is None:
            raise ValueError(f"Missing weights argument for model '{mname}'")

        t0 = time.monotonic()
        print(f"[Road B-1 | seq] Running {mname} on {len(cache)} anchored enzymes (K={args.seq_samples}) ...", flush=True)
        if sp["kind"] == "official_ar" and ar_model is None:
            ar_model = load_official_ar_no_sidechain(sp["weights"], device)
        elif sp["kind"] == "proteinmpnn" and pmpnn_model is None:
            pmpnn_model = load_official_proteinmpnn(sp["weights"], device)
        elif sp["kind"] == "v3" and sp["weights"] not in loaded_v3:
            loaded_v3[sp["weights"]] = load_checkpoint(sp["weights"], device)

        per_entry = []
        for item in cache:
            seed = args.seed + item["idx"]
            if sp["kind"] == "official_ar":
                tok_full = sample_ar_inpaint(
                    ar_model,
                    item["rec"],
                    device,
                    full_fixed_positions=item["full_fixed"],
                    fixed_token_map=item["fixed_tok_map"],
                    samples=args.seq_samples,
                    temperature=sp["temperature"],
                    seed=seed,
                )
            elif sp["kind"] == "proteinmpnn":
                tok_full = sample_ar_inpaint(
                    pmpnn_model,
                    item["rec"],
                    device,
                    full_fixed_positions=item["full_fixed"],
                    fixed_token_map=item["fixed_tok_map"],
                    samples=args.seq_samples,
                    temperature=sp["temperature"],
                    seed=seed,
                )
            else:
                model, kind = loaded_v3[sp["weights"]]
                tok_full = sample_v3_inpaint(
                    model,
                    kind,
                    item["rec"],
                    device,
                    sp["preset"],
                    full_fixed_positions=item["full_fixed"],
                    fixed_token_map=item["fixed_tok_map"],
                    samples=args.seq_samples,
                    seed=seed,
                )
            tok_sub = tok_full.detach().cpu().numpy()[:, item["ch_idx"]]
            per_entry.append(_build_seq_entry_record(item, tok_sub))

        summary = summarize_b1_seq_entries(per_entry, sp["label"], round(time.monotonic() - t0, 1))
        out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
        a = summary["all_anchors"]
        print(
            f"  -> [{mname}] n={a['n']} lock={a['anchor_lock_rate']*100:.0f}% | "
            f"2ndShell={_fmt_pct(a['second_shell_recovery_mean'])} "
            f"(polar={_fmt_pct(a['second_shell_polar_retention_mean'])}) | "
            f"unfixedPkt={_fmt_pct(a['unfixed_pocket_recovery_mean'])} "
            f"(div={_fmt_pct(a['unfixed_pocket_diversity_mean'])}) | "
            f"unfixedChn={_fmt_pct(a['unfixed_chain_recovery_mean'])} "
            f"(div={_fmt_pct(a['unfixed_chain_diversity_mean'])}) ({summary['elapsed_s']}s)",
            flush=True,
        )

    loaded_v3.clear()
    ar_model = None
    pmpnn_model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_cif_backbone_and_heavy(cif_path: Path):
    """Parse chain-0 N/CA/C/O backbone [L, 4, 3], per-residue heavy atoms, all protein heavy atoms, and ligands."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    bb_list = []
    res_heavy: list[dict[str, np.ndarray]] = []
    prot_heavy = []
    lig_entities = []
    for idx_ch, ch in enumerate(model):
        if idx_ch == 0:
            for res in ch:
                if all(a in res for a in ("N", "CA", "C", "O")):
                    bb_list.append(
                        [
                            [res["N"][0].pos.x, res["N"][0].pos.y, res["N"][0].pos.z],
                            [res["CA"][0].pos.x, res["CA"][0].pos.y, res["CA"][0].pos.z],
                            [res["C"][0].pos.x, res["C"][0].pos.y, res["C"][0].pos.z],
                            [res["O"][0].pos.x, res["O"][0].pos.y, res["O"][0].pos.z],
                        ]
                    )
                    rmap = {}
                    for atom in res:
                        el = atom.element.name.upper()
                        if el not in ("H", "D"):
                            xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
                            rmap[atom.name.strip()] = xyz
                            prot_heavy.append(xyz)
                    res_heavy.append(rmap)
        else:
            # Each non-receptor chain in Protenix CIF is one entity (ligand, ion, or short peptide)
            elems, coords, res_names = [], [], []
            for res in ch:
                res_names.append(res.name.strip().upper())
                for atom in res:
                    el = atom.element.name.upper()
                    if el in ("H", "D"):
                        continue
                    elems.append(el)
                    coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
            if coords:
                arr = np.asarray(coords, dtype=np.float64)
                lig_entities.append(
                    {
                        "resname": "+".join(res_names[:3]) if len(res_names) > 1 else res_names[0],
                        "elems": elems,
                        "coords": arr,
                        "centroid": arr.mean(0),
                    }
                )
    return (
        np.asarray(bb_list, dtype=np.float64),
        res_heavy,
        np.asarray(prot_heavy, dtype=np.float64) if prot_heavy else np.zeros((0, 3), dtype=np.float64),
        lig_entities,
    )


def compute_motif_geometry_metrics(
    pred_bb: np.ndarray,
    nat_bb: np.ndarray,
    pred_lig_all: np.ndarray,
    nat_lig_all: np.ndarray,
    fixed_local: list[int],
    R_glb: np.ndarray,
    t_p_glb: np.ndarray,
    t_q_glb: np.ndarray,
    *,
    pred_res_heavy: list[dict[str, np.ndarray]] | None = None,
    wt_res_heavy: list[dict[str, np.ndarray]] | None = None,
) -> dict:
    """Compute catalytic motif pre-organization geometry metrics after 3D Holo refolding."""
    f_idx = np.asarray(fixed_local, dtype=np.int64)
    # 1. Global-aligned catalytic motif backbone (N, CA, C, O) RMSD
    pred_bb_al = (pred_bb - t_p_glb) @ R_glb.T + t_q_glb
    p_motif_bb = pred_bb_al[f_idx].reshape(-1, 3)
    n_motif_bb = nat_bb[f_idx].reshape(-1, 3)
    motif_bb_glb = float(np.sqrt(np.mean(np.sum((p_motif_bb - n_motif_bb) ** 2, axis=-1))))

    # 2. Local Kabsch-aligned catalytic motif backbone RMSD (all N,CA,C,O atoms of fixed residues)
    p_raw_bb = pred_bb[f_idx].reshape(-1, 3)
    motif_bb_loc = kabsch_rmsd_and_tm(p_raw_bb, n_motif_bb)[0] if len(p_raw_bb) >= 4 else motif_bb_glb

    # 3. Catalytic motif virtual-CB exit-vector RMSD (global-aligned)
    p_cb_al = compute_virtual_cb(pred_bb_al)[f_idx]
    n_cb = compute_virtual_cb(nat_bb)[f_idx]
    motif_cb_glb = float(np.sqrt(np.mean(np.sum((p_cb_al - n_cb) ** 2, axis=-1))))

    # 4. Catalytic motif-to-ligand min distance MAE (captures catalytic pre-organization vs substrate)
    motif_lig_dist_mae = None
    if len(pred_lig_all) > 0 and len(nat_lig_all) > 0:
        p_cb_raw = compute_virtual_cb(pred_bb)[f_idx]
        p_ca_raw = pred_bb[f_idx, 1, :]
        p_d = np.minimum(
            np.linalg.norm(p_cb_raw[:, None, :] - pred_lig_all[None, :, :], axis=-1).min(axis=-1),
            np.linalg.norm(p_ca_raw[:, None, :] - pred_lig_all[None, :, :], axis=-1).min(axis=-1),
        )
        n_ca = nat_bb[f_idx, 1, :]
        n_d = np.minimum(
            np.linalg.norm(n_cb[:, None, :] - nat_lig_all[None, :, :], axis=-1).min(axis=-1),
            np.linalg.norm(n_ca[:, None, :] - nat_lig_all[None, :, :], axis=-1).min(axis=-1),
        )
        motif_lig_dist_mae = float(np.mean(np.abs(p_d - n_d)))

    # 5. Optional catalytic motif all-atom RMSD vs WT Protenix-Holo structure (if available)
    motif_allatom_vs_wt = None
    if pred_res_heavy is not None and wt_res_heavy is not None and len(pred_res_heavy) == len(wt_res_heavy):
        p_pts, w_pts = [], []
        for fi in fixed_local:
            pm, wm = pred_res_heavy[fi], wt_res_heavy[fi]
            for aname in sorted(set(pm) & set(wm)):
                p_pts.append(pm[aname])
                w_pts.append(wm[aname])
        if len(p_pts) >= 4:
            motif_allatom_vs_wt = kabsch_rmsd_and_tm(np.asarray(p_pts), np.asarray(w_pts))[0]

    return {
        "motif_bb_global_rmsd": round(motif_bb_glb, 3),
        "motif_bb_local_rmsd": round(motif_bb_loc, 3),
        "motif_cb_global_rmsd": round(motif_cb_glb, 3),
        "motif_lig_dist_mae": round(motif_lig_dist_mae, 3) if motif_lig_dist_mae is not None else None,
        "motif_allatom_vs_wt_rmsd": round(motif_allatom_vs_wt, 3) if motif_allatom_vs_wt is not None else None,
    }


def eval_b1_protenix_best_sample(
    pred_dir: Path,
    job_name: str,
    item: dict,
    nat_ents: list[dict],
    n_samples: int,
    *,
    wt_res_heavy: list[dict[str, np.ndarray]] | None = None,
    expected_entities: int | None = None,
) -> dict | None:
    nat_bb = item["nat_x"]
    nat_ca = item["nat_ca"]
    pkt_idx = item["ref"]["pocket_positions"]
    fixed_local = item["anchor"]["fixed_positions_0based"]
    modality = item["anchor"]["modality"]
    nat_y = np.asarray(item["rec"]["Y"], dtype=np.float64)
    if "Y_m" in item["rec"]:
        nat_y = nat_y[np.asarray(item["rec"]["Y_m"], dtype=np.float64) > 0.5]

    best = None
    best_rank = -1e9
    reference = inventory(nat_ents)
    audit = []
    for s in range(n_samples):
        cifs = sorted((pred_dir / job_name).rglob(f"*_sample_{s}.cif"))
        if not cifs:
            continue
        cif_p = cifs[0]
        cjs = sorted(cif_p.parent.glob(f"*summary_confidence*sample_{s}.json"))
        cj = {}
        rank, iptm, ptm, plddt = 0.0, 0.0, 0.0, 0.0
        if cjs:
            cj = json.loads(cjs[0].read_text(encoding="utf-8"))
            rank = float(cj.get("ranking_score", 0.0))
            iptm = float(cj.get("iptm", 0.0))
            ptm = float(cj.get("ptm", 0.0))
            plddt = float(cj.get("plddt", 0.0))

        pred_bb, pred_res_heavy, prot_h, pred_ents = parse_cif_backbone_and_heavy(cif_p)
        if len(pred_bb) != len(nat_ca):
            continue
        ca_p = pred_bb[:, 1, :]
        ca_al, R_glb, t_p_glb, t_q_glb, sc_rmsd, sc_tm = kabsch_full(ca_p, nat_ca)
        pkt_g = float(np.sqrt(np.mean(np.sum((ca_al[pkt_idx] - nat_ca[pkt_idx]) ** 2, axis=-1))))
        pkt_l = kabsch_rmsd_and_tm(ca_p[pkt_idx], nat_ca[pkt_idx])[0] if len(pkt_idx) >= 4 else pkt_g

        lig_p = np.concatenate([e["coords"] for e in pred_ents], axis=0) if pred_ents else np.zeros((0, 3))
        lig_c = None
        if len(lig_p) > 0 and len(nat_y) > 0:
            lig_al = (lig_p - t_p_glb) @ R_glb.T + t_q_glb
            lig_c = round(float(np.linalg.norm(lig_al.mean(0) - nat_y.mean(0))), 3)

        # Pocket-aligned heavy-atom ligand RMSD & steric clashes (Eval v3.1 primary + v3.2 metal sensitivity)
        lig_rmsd_pkt = None
        raw_cl, noncov_cl = 0, 0
        cl_detail = {
            "raw_clashes": 0,
            "noncov_clashes": 0,
            "non_metal_clashes": 0,
            "metal_severe_clashes": 0,
            "metal_coord_near": 0,
            "metal_aware_clashes": 0,
        }
        if pred_ents and nat_ents:
            if len(pkt_idx) >= 4:
                _, R_pkt, t_p_pkt, t_q_pkt, _, _ = kabsch_full(ca_p[pkt_idx], nat_ca[pkt_idx])
            else:
                R_pkt, t_p_pkt, t_q_pkt = R_glb, t_p_glb, t_q_glb
            pred_ents_pkt = [
                {
                    **e,
                    "coords": (e["coords"] - t_p_pkt) @ R_pkt.T + t_q_pkt,
                    "centroid": ((e["coords"] - t_p_pkt) @ R_pkt.T + t_q_pkt).mean(0),
                }
                for e in pred_ents
            ]
            _, pkt_rmsds = match_ligand_entities(pred_ents_pkt, nat_ents)
            if pkt_rmsds:
                lig_rmsd_pkt = round(float(np.mean(pkt_rmsds)), 3)
            raw_cl, noncov_cl = compute_clashes(prot_h, pred_ents, modality, cutoff=2.0)
            cl_detail = compute_clashes_detailed(
                prot_h,
                pred_ents,
                modality,
                prot_elems=protein_elements_from_res_heavy(pred_res_heavy),
                cutoff=2.0,
                metal_coord_min=1.75,
            )

        motif_geom = compute_motif_geometry_metrics(
            pred_bb,
            nat_bb,
            lig_p,
            nat_y,
            fixed_local,
            R_glb,
            t_p_glb,
            t_q_glb,
            pred_res_heavy=pred_res_heavy,
            wt_res_heavy=wt_res_heavy,
        )

        rec = {
            "best_sample": s,
            "ranking_score": round(rank, 4),
            "scTM": round(sc_tm, 4),
            "scRMSD": round(sc_rmsd, 3),
            "pkt_global": round(pkt_g, 3),
            "pkt_local": round(pkt_l, 3),
            "ligC": lig_c,
            "lig_rmsd_pkt": lig_rmsd_pkt,
            "raw_clashes": int(raw_cl),
            "noncov_clashes": int(noncov_cl),
            "clash_free": bool(noncov_cl == 0),
            "metal_coord_near": int(cl_detail["metal_coord_near"]),
            "metal_aware_clashes": int(cl_detail["metal_aware_clashes"]),
            "ipTM": round(iptm, 4),
            "pTM": round(ptm, 4),
            "pLDDT": round(plddt, 2),
            **motif_geom,
            "pass_tm08": bool(sc_tm >= 0.80),
            "pass_motif15": bool(motif_geom["motif_bb_global_rmsd"] <= 1.5),
            "pass_motif10": bool(motif_geom["motif_bb_global_rmsd"] <= 1.0),
            "pass_lig3": bool(sc_tm >= 0.80 and lig_c is not None and lig_c <= 3.0),
            "pass_phys_strict": bool(sc_tm >= 0.80 and pkt_g <= 2.0 and lig_c is not None and lig_c <= 3.0),
            "pass_catalytic_strict": bool(
                sc_tm >= 0.80
                and motif_geom["motif_bb_global_rmsd"] <= 1.5
                and lig_rmsd_pkt is not None
                and lig_rmsd_pkt <= 3.0
                and noncov_cl == 0
            ),
            "pass_catalytic_strict_metal_aware": bool(
                sc_tm >= 0.80
                and motif_geom["motif_bb_global_rmsd"] <= 1.5
                and lig_rmsd_pkt is not None
                and lig_rmsd_pkt <= 3.0
                and cl_detail["metal_aware_clashes"] == 0
            ),
        }
        audit.append({
            "index": s,
            "rank_available": bool(len(cifs) == 1 and len(cjs) == 1 and "ranking_score" in cj and np.isfinite(rank)),
            "passed": rec["pass_catalytic_strict"],
            "passed_metal_aware": rec["pass_catalytic_strict_metal_aware"],
            "coverage": coverage(reference, inventory(pred_ents), expected_entities),
            "predicted_entities": len(pred_ents),
            "predicted_atoms": len(lig_p),
        })
        if rank > best_rank:
            best_rank = rank
            best = rec
    if best is not None:
        best["trajectory_audit"] = audit
        best["expected_entities"] = expected_entities
        best["reference_entities"] = len(reference)
        best["reference_atoms"] = sum(map(len, reference))
    return best


def run_stage_protenix(args, specs: list[dict], cache: list[dict], out_dir: Path) -> None:
    ptx_dir = out_dir / "protenix_ism_b1"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "sequences"

    wt_sum = json.loads(args.ism_wt_summary.read_text(encoding="utf-8"))
    foldable_set = {
        x["key"] for x in wt_sum["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80
    }
    base_inputs = {j["name"]: j for j in json.loads(args.ism_wt_inputs.read_text(encoding="utf-8"))}
    b1_foldable = [item for item in cache if item["anchor"]["key"] in foldable_set and item["anchor"]["key"] in base_inputs]

    nat_ents_map = {
        item["anchor"]["key"]: parse_native_hetatm_entities(Path(item["row"]["backbone_pdb_path"]))
        for item in b1_foldable
    }

    # Optional WT CIF heavy atoms for motif_allatom_vs_wt_rmsd
    wt_heavy_map: dict[str, list[dict[str, np.ndarray]]] = {}
    if args.wt_cif_dir and args.wt_cif_dir.is_dir():
        for item in b1_foldable:
            k = item["anchor"]["key"]
            cifs = sorted((args.wt_cif_dir / k).rglob("*_sample_0.cif"))
            if cifs:
                _, wh, _, _ = parse_cif_backbone_and_heavy(cifs[0])
                wt_heavy_map[k] = wh

    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = str(args.protenix_root)
    env["TORCH_HOME"] = str(args.torch_cache)
    env["LAYERNORM_TYPE"] = "torch"
    env["PATH"] = f"{args.protenix_bin.parent}:{env.get('PATH', '')}"

    print(
        f"[Road B-1 | protenix] Using {len(b1_foldable)} WT-foldable anchored enzymes "
        f"(K={args.fold_k}, diffusion_samples={args.protenix_samples})",
        flush=True,
    )

    for sp in specs:
        mname = sp["name"]
        res_json = ptx_dir / f"{mname}.json"
        check_cached_context(ptx_dir / mname, base_inputs)
        if res_json.is_file() and not args.overwrite:
            print(f"[Road B-1 | protenix] Reusing cached {res_json.name}", flush=True)
            continue
        seq_json = seq_dir / f"{mname}.json"
        if not seq_json.is_file():
            print(f"[Road B-1 | protenix] Missing {seq_json.name}, skipping.", flush=True)
            continue

        thermal_guard()
        t0 = time.monotonic()
        sdata = json.loads(seq_json.read_text(encoding="utf-8"))
        seq_by_key = {e["key"]: e["sequences"][: args.fold_k] for e in sdata["entries"]}

        model_work = ptx_dir / mname
        pred_out = model_work / "preds"
        pred_out.mkdir(parents=True, exist_ok=True)

        all_jobs = []
        todo_jobs = []
        for item in b1_foldable:
            k = item["anchor"]["key"]
            for si, seq in enumerate(seq_by_key[k]):
                jname = f"{k}__s{si}"
                entry = json.loads(json.dumps(base_inputs[k]))
                entry["name"] = jname
                entry["sequences"][0]["proteinChain"]["sequence"] = seq
                all_jobs.append((item, si, jname))
                done_cifs = list((pred_out / jname).rglob(f"*_sample_{args.protenix_samples - 1}.cif"))
                if args.overwrite or not done_cifs:
                    todo_jobs.append(entry)

        save_context(model_work, base_inputs, all_jobs)
        if todo_jobs:
            in_json = model_work / "protenix_inputs.json"
            in_json.write_text(json.dumps(todo_jobs, indent=2), encoding="utf-8")
            cmd = [
                str(args.protenix_bin),
                "pred",
                "-i", str(in_json),
                "-o", str(pred_out),
                "-n", "protenix_mini_ism_v0.5.0",
                "-s", "101",
                "-e", str(args.protenix_samples),
                "-d", "bf16",
                "--use_msa", "false",
                "--use_template", "false",
                "--trimul_kernel", "torch",
                "--triatt_kernel", "torch",
                "--use_default_params", "true",
            ]
            print(f"  [protenix:{mname}] Running {len(todo_jobs)}/{len(all_jobs)} True-Holo complexes ...", flush=True)
            proc = subprocess.run(cmd, env=env, cwd=str(model_work), check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Protenix CLI failed for {mname} with rc={proc.returncode}")

        by_key = defaultdict(list)
        for item, si, jname in all_jobs:
            k = item["anchor"]["key"]
            rec = eval_b1_protenix_best_sample(
                pred_out,
                jname,
                item,
                nat_ents_map[k],
                args.protenix_samples,
                wt_res_heavy=wt_heavy_map.get(k),
                expected_entities=entity_count(base_inputs[k]),
            )
            if rec is not None:
                rec["sample_idx"] = si
                by_key[k].append(rec)

        per_enzyme = []
        for item in b1_foldable:
            k = item["anchor"]["key"]
            srecs = by_key.get(k, [])
            if not srecs:
                continue

            def _avg(field: str, pct: bool = False):
                vals = [float(x[field]) for x in srecs if x.get(field) is not None]
                if not vals:
                    return None
                m = statistics.mean(vals) * (100.0 if pct else 1.0)
                return round(m, 4 if not pct else 2)

            per_enzyme.append(
                {
                    "key": k,
                    "modality": item["anchor"]["modality"],
                    "anchor_type": item["anchor"]["anchor_type"],
                    "is_post_lmpnn": item["anchor"]["is_post_lmpnn"],
                    "samples": srecs,
                    "mean": {
                        "scTM": _avg("scTM"),
                        "scRMSD": _avg("scRMSD"),
                        "pkt_global": _avg("pkt_global"),
                        "pkt_local": _avg("pkt_local"),
                        "ligC": _avg("ligC"),
                        "lig_rmsd_pkt": _avg("lig_rmsd_pkt"),
                        "ipTM": _avg("ipTM"),
                        "motif_bb_global_rmsd": _avg("motif_bb_global_rmsd"),
                        "motif_bb_local_rmsd": _avg("motif_bb_local_rmsd"),
                        "motif_cb_global_rmsd": _avg("motif_cb_global_rmsd"),
                        "motif_lig_dist_mae": _avg("motif_lig_dist_mae"),
                        "motif_allatom_vs_wt_rmsd": _avg("motif_allatom_vs_wt_rmsd"),
                        "clash_free": _avg("clash_free", pct=True),
                        "pass_tm08": _avg("pass_tm08", pct=True),
                        "pass_motif15": _avg("pass_motif15", pct=True),
                        "pass_motif10": _avg("pass_motif10", pct=True),
                        "pass_lig3": _avg("pass_lig3", pct=True),
                        "pass_phys_strict": _avg("pass_phys_strict", pct=True),
                        "pass_catalytic_strict": _avg("pass_catalytic_strict", pct=True),
                    },
                }
            )

        summary = summarize_b1_protenix(
            per_enzyme, mname, args.fold_k, args.protenix_samples, round(time.monotonic() - t0, 1),
            expected_keys=[item["anchor"]["key"] for item in b1_foldable],
        )
        res_json.write_text(json.dumps({"summary": summary, "per_enzyme": per_enzyme}, indent=2) + "\n", encoding="utf-8")
        a = summary["all_foldable"]
        print(
            f"  -> [protenix:{mname}] n={a['n_enzymes']} | scTM={a['scTM']:.4f} pktG={a['pkt_global']:.3f}A "
            f"motifBB={a['motif_bb_global_rmsd']:.3f}A motifCB={a['motif_cb_global_rmsd']:.3f}A "
            f"ligRMSD={a['lig_rmsd_pkt']:.3f}A clashFree={a['clash_free']:.1f}% "
            f"physStrict={a['pass_phys_strict']:.1f}% catStrict={a['pass_catalytic_strict']:.1f}% ({summary['elapsed_s']}s)",
            flush=True,
        )


def summarize_b1_protenix(
    per_enzyme: list[dict], name: str, k_fold: int, n_ode: int, elapsed_s: float, *, expected_keys=()
) -> dict:
    def _agg(xs: list[dict]) -> dict:
        if not xs:
            return {"n_enzymes": 0}
        out = {"n_enzymes": len(xs), "n_structures": sum(len(e["samples"]) for e in xs)}
        fields = [
            "scTM", "scRMSD", "pkt_global", "pkt_local", "ligC", "lig_rmsd_pkt", "ipTM",
            "motif_bb_global_rmsd", "motif_bb_local_rmsd", "motif_cb_global_rmsd",
            "motif_lig_dist_mae", "motif_allatom_vs_wt_rmsd",
            "clash_free", "pass_tm08", "pass_motif15", "pass_motif10",
            "pass_lig3", "pass_phys_strict", "pass_catalytic_strict",
        ]
        for f in fields:
            vals = [e["mean"][f] for e in xs if e["mean"].get(f) is not None]
            out[f] = round(statistics.mean(vals), 4) if vals else None
        return out

    metal_xs = [e for e in per_enzyme if e["anchor_type"] in ("metal", "both")]
    mcsa_nm = [e for e in per_enzyme if e["anchor_type"] == "mcsa_uniprot"]
    return {
        "name": name,
        "k_per_enzyme": k_fold,
        "ode_samples": n_ode,
        "elapsed_s": elapsed_s,
        "all_foldable": _agg(per_enzyme),
        "quality": quality_report({name: index_families(per_enzyme)}, k_fold, n_ode, expected_keys),
        "metal_anchors": _agg(metal_xs),
        "mcsa_nonmetal_anchors": _agg(mcsa_nm),
    }


def run_stage_summary(args, specs: list[dict], cache: list[dict], out_dir: Path) -> None:
    seq_dir = out_dir / "sequences"
    ptx_dir = out_dir / "protenix_ism_b1"
    report = {
        "benchmark": "Road B-1 Catalytic-Site Scaffolding / Inpainting (EnzBench-Dev)",
        "n_anchored_enzymes": len(cache),
        "models": [sp["name"] for sp in specs],
        "sequence": {},
        "delta_inpaint_vs_road_a_seq": {},
        "protenix_3d": {},
        "delta_inpaint_vs_road_a_3d": {},
        "bootstrap_vs_official_ar": {"sequence": {}, "protenix_3d": {}},
    }

    seq_maps: dict[str, dict[str, dict]] = {}
    ptx_maps: dict[str, dict[str, dict]] = {}

    for sp in specs:
        m = sp["name"]
        sp_path = seq_dir / f"{m}.json"
        if sp_path.is_file():
            d = json.loads(sp_path.read_text(encoding="utf-8"))
            report["sequence"][m] = d["summary"]
            seq_maps[m] = {e["key"]: e for e in d["entries"]}

            if args.road_a_dir is not None:
                ra_map = evaluate_road_a_baseline_on_b1_anchors(args.road_a_dir / "sequences" / f"{m}.json", cache)
                if ra_map:
                    delta_d = {}
                    for met in ("second_shell_recovery", "second_shell_polar_retention", "unfixed_pocket_recovery", "unfixed_chain_recovery"):
                        keys = sorted(k for k in (set(seq_maps[m]) & set(ra_map)) if seq_maps[m][k].get(met) is not None and ra_map[k].get(met) is not None)
                        if keys:
                            a = np.asarray([seq_maps[m][k][met] for k in keys], dtype=np.float64)
                            b = np.asarray([ra_map[k][met] for k in keys], dtype=np.float64)
                            delta_d[met] = paired_bootstrap_ci(a, b, n_boot=10000, seed=20261207)
                    report["delta_inpaint_vs_road_a_seq"][m] = delta_d

        pp_path = ptx_dir / f"{m}.json"
        if pp_path.is_file():
            d = json.loads(pp_path.read_text(encoding="utf-8"))
            report["protenix_3d"][m] = summary_with_quality(d)
            ptx_maps[m] = {e["key"]: e["mean"] for e in d["per_enzyme"]}

            if args.road_a_dir is not None:
                ra_ptx = args.road_a_dir / "protenix_ism_62" / f"{m}.json"
                if ra_ptx.is_file():
                    ra_d = json.loads(ra_ptx.read_text(encoding="utf-8"))
                    ra_pmap = {e["key"]: e["mean"] for e in ra_d.get("per_enzyme", [])}
                    delta_3d = {}
                    for met in ("scTM", "scRMSD", "pkt_global", "ligC", "ipTM", "pass_lig3", "pass_phys_strict"):
                        keys = sorted(k for k in (set(ptx_maps[m]) & set(ra_pmap)) if ptx_maps[m][k].get(met) is not None and ra_pmap[k].get(met) is not None)
                        if keys:
                            a = np.asarray([ptx_maps[m][k][met] for k in keys], dtype=np.float64)
                            b = np.asarray([ra_pmap[k][met] for k in keys], dtype=np.float64)
                            delta_3d[met] = paired_bootstrap_ci(a, b, n_boot=10000, seed=20261207)
                    report["delta_inpaint_vs_road_a_3d"][m] = delta_3d

    def _boot_vs_ar(maps: dict, metrics: list[str], bucket: dict):
        if "official_ar" not in maps:
            return
        ref_m = maps["official_ar"]
        for m, cur_m in maps.items():
            if m == "official_ar":
                continue
            keys = sorted(set(ref_m) & set(cur_m))
            if not keys:
                continue
            bucket[m] = {}
            for met in metrics:
                va = [cur_m[k][met] for k in keys if cur_m[k].get(met) is not None and ref_m[k].get(met) is not None]
                vb = [ref_m[k][met] for k in keys if cur_m[k].get(met) is not None and ref_m[k].get(met) is not None]
                if va:
                    bucket[m][met] = paired_bootstrap_ci(np.asarray(va), np.asarray(vb), n_boot=10000, seed=20261207)

    _boot_vs_ar(
        seq_maps,
        ["second_shell_recovery", "second_shell_polar_retention", "unfixed_pocket_recovery", "unfixed_chain_recovery"],
        report["bootstrap_vs_official_ar"]["sequence"],
    )
    _boot_vs_ar(
        ptx_maps,
        ["scTM", "scRMSD", "pkt_global", "motif_bb_global_rmsd", "motif_cb_global_rmsd", "lig_rmsd_pkt", "clash_free", "pass_phys_strict", "pass_catalytic_strict"],
        report["bootstrap_vs_official_ar"]["protenix_3d"],
    )

    out_path = out_dir / "road_b1_inpainting_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Road B-1 | summary] Wrote unified report -> {out_path}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["seq", "protenix", "summary", "all"])
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model names")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument(
        "--mcsa-manifest",
        type=Path,
        default=REPO_ROOT / "reproduction" / "enzbench_dev" / "manifests" / "enzbench_dev_catalytic_motifs.json",
    )
    ap.add_argument("--road-a-dir", type=Path, default=None, help="Optional Road A output dir for delta_inpaint calculation")
    ap.add_argument("--ar-weights", type=Path, default=None)
    ap.add_argument("--proteinmpnn-weights", type=Path, default=None)
    ap.add_argument("--m5-weights", type=Path, default=None)
    ap.add_argument("--stage2-weights", type=Path, default=None)
    ap.add_argument("--preset-config", type=Path, default=None)
    # External baselines
    ap.add_argument("--baselines-root", type=Path, default=Path("/data_raid2/yxhuang/baselines"))
    ap.add_argument(
        "--laser-weights",
        type=Path,
        default=Path("/data_raid2/yxhuang/baselines/LASErMPNN/model_weights/laser_weights_0p1A_noise_ligandmpnn_split.pt"),
    )
    ap.add_argument("--laser-temp", type=float, default=0.10)
    ap.add_argument("--adflip-root", type=Path, default=Path("/data_raid2/yxhuang/baselines/ADFLIP"))
    ap.add_argument(
        "--adflip-weights",
        type=Path,
        default=Path("/data_raid2/yxhuang/baselines/ADFLIP/results/weights/ADFLIP_v1.pt"),
    )
    ap.add_argument("--adflip-dt", type=float, default=0.125)
    ap.add_argument("--adflip-temp", type=float, default=0.10)
    ap.add_argument("--adflip-noise", type=float, default=0.10)
    # Protenix-Mini-ISM stage
    ap.add_argument("--ism-wt-summary", type=Path, default=None)
    ap.add_argument("--ism-wt-inputs", type=Path, default=None)
    ap.add_argument("--wt-cif-dir", type=Path, default=None, help="Optional WT Protenix CIF dir for motif_allatom_vs_wt")
    ap.add_argument("--protenix-bin", type=Path, default=None)
    ap.add_argument("--protenix-root", type=Path, default=None)
    ap.add_argument("--torch-cache", type=Path, default=None)
    # Sampling & geometry hyperparameters
    ap.add_argument("--second-shell-cutoff", type=float, default=6.5)
    ap.add_argument("--seq-samples", type=int, default=10)
    ap.add_argument("--fold-k", type=int, default=2)
    ap.add_argument("--protenix-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--limit", type=int, default=None, help="Optional enzyme count limit for smoke tests")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cache, manifest_entries = build_road_b1_cache(
        args.panel,
        args.references,
        args.mcsa_manifest,
        second_shell_cutoff=args.second_shell_cutoff,
        limit=args.limit,
    )
    n_metal = sum(1 for e in manifest_entries if e["anchor_type"] in ("metal", "both"))
    n_mcsa_nm = sum(1 for e in manifest_entries if e["anchor_type"] == "mcsa_uniprot")
    manifest_p = args.out_dir / "road_b1_anchors_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "n_enzymes": len(manifest_entries),
                "n_metal_anchors": n_metal,
                "n_mcsa_nonmetal_anchors": n_mcsa_nm,
                "second_shell_cutoff_A": args.second_shell_cutoff,
                "entries": manifest_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[Road B-1] Loaded {len(cache)} anchored EnzBench-Dev enzymes "
        f"(metal={n_metal}, mcsa_nonmetal={n_mcsa_nm}) -> {manifest_p.name}",
        flush=True,
    )

    specs = build_b1_model_specs(args)
    if args.stage in ("seq", "all"):
        run_stage_seq(args, specs, cache, args.out_dir)
    if args.stage in ("protenix", "all"):
        run_stage_protenix(args, specs, cache, args.out_dir)
    if args.stage in ("summary", "all"):
        run_stage_summary(args, specs, cache, args.out_dir)


if __name__ == "__main__":
    main()
