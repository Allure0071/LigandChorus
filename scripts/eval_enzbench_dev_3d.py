#!/usr/bin/env python3
"""Unified EnzBench-Dev (81 enzymes + 60 non-enzymes) multi-axis benchmark suite.

Evaluates Official LigandMPNN (AR) alongside LigandChorus V3 / V3-M5 checkpoints & presets
on the exact same EnzBench-Dev panel:
  - Stage A (`seq`):      141-structure sequence recovery, diversity, 5-modality breakdown,
                          and metal-coordination / innermost catalytic-core retention (K=10).
  - Stage B (`esmfold`):  81-enzyme Apo ESMFold 3D refolding (WT + K=2 designs per model).
  - Stage C (`protenix`): 62 ISM-WT-foldable enzyme True-Holo Protenix-Mini-ISM v0.5.0
                          (-e 5 ODE samples, Top-1 by ranking_score, K=2 designs per model).
  - Stage D (`summary`):  Unified JSON report with 5-modality breakdowns and 10,000-resample
                          paired bootstrap 95% CIs vs Official AR and V3 Stage 2.

All outputs are written strictly under `--out-dir` and are resumable per model/stage.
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
import time

import numpy as np
import torch

from ligandchorus._vendor.model_utils import ProteinMPNN
from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import kabsch_rmsd_and_tm, paired_bootstrap_ci, sequence_recovery_and_diversity
from ligandchorus.infer import infer_record
from ligandchorus.models import DecodingPreset, load_checkpoint, load_decoding_presets
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence

if __package__:
    from .ligand_inventory import check_cached_context, save_context_keys
    from .road_b1_quality import entity_count, index_families, quality_report, summary_with_quality
else:
    from ligand_inventory import check_cached_context, save_context_keys
    from road_b1_quality import entity_count, index_families, quality_report, summary_with_quality

AA20 = "ACDEFGHIKLMNPQRSTVWY"
METAL_Z = {11, 12, 19, 20, 25, 26, 27, 28, 29, 30, 42, 74, 23, 24}
METAL_COORD_AA = {AA_TO_IDX[a] for a in ("H", "C", "D", "E")}
EXTENDED_COORD_AA = {AA_TO_IDX[a] for a in ("H", "C", "D", "E", "N", "Q", "S", "T", "Y")}


def thermal_guard(max_c: int = 80, cool_c: int = 70) -> None:
    """Pause briefly if the active GPU exceeds safe temperature."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not vis.isdigit():
        return
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "-i", vis, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            temp = int(out.splitlines()[0])
        except Exception:
            return
        if temp <= max_c:
            return
        print(f"[thermal_guard] GPU {vis} at {temp}C > {max_c}C, cooling to <= {cool_c}C ...", flush=True)
        while temp > cool_c:
            time.sleep(15)
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", vis, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                temp = int(out.splitlines()[0])
            except Exception:
                return


def load_panel_and_refs(panel_path: Path, refs_path: Path):
    rows = [json.loads(ln) for ln in panel_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {
        r["key"]: r
        for r in (json.loads(ln) for ln in refs_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    return rows, refs


def target_chain_indices(row: dict, rec: dict) -> np.ndarray:
    mp = json.loads(Path(row["alignment_path"]).read_text(encoding="utf-8"))
    cl = mp["input_chain_order"].index(mp["target_chain"])
    return np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)


def load_official_proteinmpnn(weights_path: Path, device: torch.device) -> ProteinMPNN:
    model = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=48,
        device=device,
        model_type="protein_mpnn",
    ).to(device)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_official_ar(weights_path: Path, device: torch.device) -> ProteinMPNN:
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
        ligand_mpnn_use_side_chain_context=True,
    ).to(device)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def sample_official_ar(
    model: ProteinMPNN,
    rec: dict,
    device: torch.device,
    *,
    samples: int,
    temperature: float,
    seed: int,
) -> torch.Tensor:
    feat = structure_to_feature_dict(rec, device, include_ctx48=False)
    L = feat["S"].shape[1]
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    f = dict(feat)
    f["batch_size"] = samples
    f["temperature"] = float(temperature)
    f["randn"] = torch.randn((samples, L), device=device)
    bias = feat["bias"].clone()
    bias[:, :, 20] = -1e8
    f["bias"] = bias
    out = model.sample(f)
    return out["S"]


def compute_catalytic_metal_sites(rec: dict, ch_idx: np.ndarray, native_tok: np.ndarray) -> dict[str, list[int]]:
    """Identify innermost catalytic contact shell (<=4.5A) and metal-coordinating H/C/D/E sites (<=5.0A)."""
    X_ch = np.asarray(rec["X"], dtype=np.float64)[ch_idx]  # [L, 4, 3] (N, CA, C, O)
    N, CA, C = X_ch[:, 0], X_ch[:, 1], X_ch[:, 2]
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA

    Y = np.asarray(rec["Y"], dtype=np.float64)
    Yt = np.asarray(rec["Y_t"], dtype=np.int64)
    if "Y_m" in rec:
        ym = np.asarray(rec["Y_m"], dtype=np.float64) > 0.5
        Y, Yt = Y[ym], Yt[ym]

    inner_45: list[int] = []
    metal_hcde: list[int] = []
    if len(Y) > 0:
        d_cb = np.linalg.norm(cb[:, None, :] - Y[None, :, :], axis=-1)
        d_ca = np.linalg.norm(CA[:, None, :] - Y[None, :, :], axis=-1)
        d_min = np.minimum(d_cb, d_ca)
        min_all = d_min.min(axis=-1)
        inner_45 = [int(i) for i in np.flatnonzero(min_all <= 4.5)]

        m_mask = np.isin(Yt, list(METAL_Z))
        if m_mask.any():
            min_metal = d_min[:, m_mask].min(axis=-1)
            for i in np.flatnonzero(min_metal <= 5.0):
                if int(native_tok[i]) in METAL_COORD_AA:
                    metal_hcde.append(int(i))
    return {"inner_45": inner_45, "metal_hcde": metal_hcde}


def build_model_specs(args) -> list[dict]:
    preset_cfg = getattr(args, "preset_config", None)
    if preset_cfg is None:
        default_cfg = Path(__file__).resolve().parents[1] / "configs" / "decoding_presets.json"
        if default_cfg.is_file():
            preset_cfg = default_cfg
    presets = load_decoding_presets(preset_cfg)

    def _fmt_label(prefix: str, p: DecodingPreset) -> str:
        return (
            f"{prefix} ({p.rounds}+{p.refine_rounds}, "
            f"{p.inside:.2f}/{p.outside:.2f}, sb={p.shell_bonus:+.2f})"
        )

    p_s2 = presets["v3_m5_prec_8p2"]
    p_s1 = DecodingPreset(
        name="v3_stage1_8p2",
        inside=0.20,
        outside=p_s2.outside,
        rounds=p_s2.rounds,
        refine_rounds=p_s2.refine_rounds,
        remask_frac=p_s2.remask_frac,
        shell_bonus=p_s2.shell_bonus,
        use_bf16=p_s2.use_bf16,
    )

    specs = [
        {
            "name": "official_ar",
            "label": "Official LigandMPNN (AR 0.10)",
            "kind": "official_ar",
            "weights": args.ar_weights,
            "temperature": 0.10,
        },
        {
            "name": "proteinmpnn",
            "label": "Official ProteinMPNN (v_48_020, T=0.10)",
            "kind": "proteinmpnn",
            "weights": args.proteinmpnn_weights,
            "temperature": 0.10,
        },
        {
            "name": "lasermpnn",
            "label": "LASErMPNN (0.1A split, T=0.10)",
            "kind": "external",
        },
        {
            "name": "adflip",
            "label": "ADFLIP (ICML 2025, fixed 8-step, T=0.10)",
            "kind": "external",
        },
        {
            "name": "v3_stage1_8p2",
            "label": _fmt_label("V3 Stage 1", p_s1),
            "kind": "v3",
            "weights": args.stage1_weights,
            "preset": p_s1,
        },
        {
            "name": "v3_stage2_8p2",
            "label": _fmt_label("V3 Stage 2", p_s2),
            "kind": "v3",
            "weights": args.stage2_weights,
            "preset": p_s2,
        },
        {
            "name": "v3_m5_warm_8p2",
            "label": _fmt_label("V3-M5 On-Policy", presets["v3_m5_warm_8p2"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_warm_8p2"],
        },
        {
            "name": "v3_m5_strict_3p1",
            "label": _fmt_label("V3-M5 On-Policy", presets["v3_m5_strict_3p1"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_strict_3p1"],
        },
        {
            "name": "v3_m5_co_8p2",
            "label": _fmt_label("V3-M5 On-Policy", presets["v3_m5_co_8p2"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_co_8p2"],
        },
        {
            "name": "v3_m5_co_5p1",
            "label": _fmt_label("V3-M5 On-Policy", presets["v3_m5_co_5p1"]),
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": presets["v3_m5_co_5p1"],
        },
    ]
    if args.models:
        allow = set(args.models.split(","))
        specs = [s for s in specs if s["name"] in allow]
    return specs


def run_stage_seq(args, specs: list[dict], rows: list[dict], refs: dict[str, dict], out_dir: Path) -> None:
    seq_dir = out_dir / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Pre-cache records and catalytic/metal site definitions
    cache = []
    for idx, row in enumerate(rows):
        rec = load_record(Path(row["e18_input_path"]))
        ch_idx = target_chain_indices(row, rec)
        ref = refs[row["key"]]
        native_tok = np.array([AA_TO_IDX.get(ch, 20) for ch in ref["native_sequence"]], dtype=np.int64)
        pkt_pos = [int(p) for p in ref.get("pocket_positions", [])]
        cat = compute_catalytic_metal_sites(rec, ch_idx, native_tok) if row["group"] == "enzyme_dev" else {"inner_45": [], "metal_hcde": []}
        cache.append((idx, row, rec, ch_idx, ref, native_tok, pkt_pos, cat))

    loaded_v3: dict[Path, tuple] = {}
    ar_model = None
    pmpnn_model = None

    for sp in specs:
        mname = sp["name"]
        out_p = seq_dir / f"{mname}.json"
        if sp["kind"] == "external":
            print(f"[Stage A: seq] Skipping external model {mname} (generate via scripts/eval_external_baselines_dev.py)", flush=True)
            continue
        if out_p.is_file() and not args.overwrite:
            print(f"[Stage A: seq] Reusing cached {out_p.name}", flush=True)
            continue

        t0 = time.monotonic()
        print(f"[Stage A: seq] Running {mname} on {len(cache)} EnzBench-Dev structures (K={args.seq_samples}) ...", flush=True)
        if sp["kind"] == "official_ar":
            if ar_model is None:
                ar_model = load_official_ar(sp["weights"], device)
        elif sp["kind"] == "proteinmpnn":
            if pmpnn_model is None:
                pmpnn_model = load_official_proteinmpnn(sp["weights"], device)
        else:
            wp = sp["weights"]
            if wp not in loaded_v3:
                loaded_v3[wp] = load_checkpoint(wp, device)

        per_entry = []
        for idx, row, rec, ch_idx, ref, native_tok, pkt_pos, cat in cache:
            seed = args.seed + idx
            if sp["kind"] == "official_ar":
                tok_full = sample_official_ar(
                    ar_model, rec, device, samples=args.seq_samples, temperature=sp["temperature"], seed=seed
                )
            elif sp["kind"] == "proteinmpnn":
                tok_full = sample_official_ar(
                    pmpnn_model, rec, device, samples=args.seq_samples, temperature=sp["temperature"], seed=seed
                )
            else:
                model, kind = loaded_v3[sp["weights"]]
                tok_full = infer_record(
                    model, kind, rec, device, sp["preset"], samples=args.seq_samples, seed=seed
                )
            tok_sub = tok_full.detach().cpu().numpy()[:, ch_idx]
            metrics = sequence_recovery_and_diversity(tok_sub, native_tok, pkt_pos)

            # Inner catalytic core (<=4.5A) & metal-coordinating H/C/D/E retention
            inner = cat["inner_45"]
            inner_rec = (
                float((tok_sub[:, inner] == native_tok[None, inner]).mean()) if inner else None
            )
            m_sites = cat["metal_hcde"]
            metal_exact = (
                float((tok_sub[:, m_sites] == native_tok[None, m_sites]).mean()) if m_sites else None
            )
            metal_chem = (
                float(np.isin(tok_sub[:, m_sites], list(METAL_COORD_AA)).mean()) if m_sites else None
            )
            metal_ext = (
                float(np.isin(tok_sub[:, m_sites], list(EXTENDED_COORD_AA)).mean()) if m_sites else None
            )

            seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            per_entry.append(
                {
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
            )

        summary = summarize_seq_entries(per_entry, sp["label"], round(time.monotonic() - t0, 1))
        out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
        print(
            f"  -> {mname}: enz81 pkt={summary['enz81']['pocket_recovery_median']*100:.2f}/{summary['enz81']['pocket_recovery_mean']*100:.2f}% "
            f"div={summary['enz81']['pocket_diversity_mean']*100:.2f}/{summary['enz81']['chain_diversity_mean']*100:.2f}% "
            f"post12={summary['post12']['pocket_recovery_median']*100:.2f}/{summary['post12']['pocket_recovery_mean']*100:.2f}% "
            f"nonenz60={summary['nonenz60']['pocket_recovery_median']*100:.2f}/{summary['nonenz60']['pocket_recovery_7fam_macro']*100:.2f}% "
            f"metal_exact={summary['catalytic']['metal_hcde_exact_mean']*100:.2f}% ({summary['elapsed_s']}s)",
            flush=True,
        )

    # Free GPU memory before ESMFold / Protenix
    loaded_v3.clear()
    ar_model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def summarize_seq_entries(entries: list[dict], label: str, elapsed_s: float) -> dict:
    enz = [e for e in entries if e["group"] == "enzyme_dev"]
    post = [e for e in enz if e["is_post_lmpnn"]]
    non = [e for e in entries if e["group"] != "enzyme_dev"]

    def _agg(xs: list[dict]) -> dict:
        return {
            "n": len(xs),
            "pocket_recovery_median": round(statistics.median(e["pocket_recovery"] for e in xs), 5),
            "pocket_recovery_mean": round(statistics.mean(e["pocket_recovery"] for e in xs), 5),
            "chain_recovery_mean": round(statistics.mean(e["chain_recovery"] for e in xs), 5),
            "pocket_diversity_mean": round(statistics.mean(e["pocket_diversity"] for e in xs), 5),
            "chain_diversity_mean": round(statistics.mean(e["chain_diversity"] for e in xs), 5),
        }

    fam_non = defaultdict(list)
    for e in non:
        fam_non[e.get("family_id") or e.get("modality") or "unknown"].append(e["pocket_recovery"])
    non_sum = _agg(non)
    non_sum["n_families"] = len(fam_non)
    non_sum["pocket_recovery_7fam_macro"] = round(statistics.mean(statistics.mean(v) for v in fam_non.values()), 5)

    by_mod = defaultdict(list)
    for e in enz:
        by_mod[e["modality"]].append(e)
    mod_sum = {m: _agg(xs) for m, xs in sorted(by_mod.items())}

    # Catalytic & metal site aggregation (per-enzyme and micro-weighted by site count)
    inner_vals = [e["inner_45_recovery"] for e in enz if e["inner_45_recovery"] is not None]
    inner_w = sum(e["inner_45_recovery"] * e["n_inner_45"] for e in enz if e["inner_45_recovery"] is not None)
    inner_n = sum(e["n_inner_45"] for e in enz if e["inner_45_recovery"] is not None)

    m_exact_vals = [e["metal_hcde_exact_recovery"] for e in enz if e["metal_hcde_exact_recovery"] is not None]
    m_chem_vals = [e["metal_hcde_chem_retention"] for e in enz if e["metal_hcde_chem_retention"] is not None]
    m_ext_vals = [e["metal_hcde_ext_retention"] for e in enz if e["metal_hcde_ext_retention"] is not None]
    m_n_sites = sum(e["n_metal_hcde"] for e in enz if e["metal_hcde_exact_recovery"] is not None)
    m_exact_micro = (
        sum(e["metal_hcde_exact_recovery"] * e["n_metal_hcde"] for e in enz if e["metal_hcde_exact_recovery"] is not None) / max(1, m_n_sites)
    )
    m_chem_micro = (
        sum(e["metal_hcde_chem_retention"] * e["n_metal_hcde"] for e in enz if e["metal_hcde_chem_retention"] is not None) / max(1, m_n_sites)
    )

    return {
        "label": label,
        "elapsed_s": elapsed_s,
        "enz81": _agg(enz),
        "post12": _agg(post),
        "nonenz60": non_sum,
        "by_modality": mod_sum,
        "catalytic": {
            "n_inner45_enzymes": len(inner_vals),
            "n_inner45_sites": int(inner_n),
            "inner_45_mean": round(statistics.mean(inner_vals), 5) if inner_vals else 0.0,
            "inner_45_micro": round(inner_w / max(1, inner_n), 5),
            "n_metal_enzymes": len(m_exact_vals),
            "n_metal_hcde_sites": int(m_n_sites),
            "metal_hcde_exact_mean": round(statistics.mean(m_exact_vals), 5) if m_exact_vals else 0.0,
            "metal_hcde_exact_micro": round(m_exact_micro, 5),
            "metal_hcde_chem_mean": round(statistics.mean(m_chem_vals), 5) if m_chem_vals else 0.0,
            "metal_hcde_chem_micro": round(m_chem_micro, 5),
            "metal_hcde_ext_mean": round(statistics.mean(m_ext_vals), 5) if m_ext_vals else 0.0,
        },
    }


def kabsch_full(P: np.ndarray, Q: np.ndarray):
    t_p, t_q = P.mean(0), Q.mean(0)
    Pc, Qc = P - t_p, Q - t_q
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    P_al = Pc @ R.T + t_q
    diff = np.linalg.norm(P_al - Q, axis=-1)
    rmsd = float(np.sqrt(np.mean(diff ** 2)))
    L = len(P)
    d0 = max(0.5, 1.24 * ((max(L, 16) - 15) ** (1.0 / 3.0)) - 1.8)
    tm = float(np.mean(1.0 / (1.0 + (diff / d0) ** 2)))
    return P_al, R, t_p, t_q, rmsd, tm


def run_stage_esmfold(args, specs: list[dict], rows: list[dict], refs: dict[str, dict], out_dir: Path) -> None:
    esm_dir = out_dir / "esmfold_81"
    esm_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "sequences"
    enz_rows = [r for r in rows if r["group"] == "enzyme_dev"]

    # Determine which targets still need ESMFold
    targets = ["wt"] + [sp["name"] for sp in specs]
    pending = [t for t in targets if args.overwrite or not (esm_dir / f"{t}.json").is_file()]
    if not pending:
        print("[Stage B: esmfold] All ESMFold 81-enzyme results already cached.", flush=True)
        return

    os.environ["HF_HOME"] = str(args.hf_cache)
    from transformers import AutoTokenizer, EsmForProteinFolding

    t_load = time.monotonic()
    print(f"[Stage B: esmfold] Loading facebook/esmfold_v1 from {args.hf_cache} for {pending} ...", flush=True)
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1", local_files_only=True)
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", local_files_only=True)
    model.esm = model.esm.half()
    model.trunk.set_chunk_size(64)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    print(f"[Stage B: esmfold] Loaded in {time.monotonic() - t_load:.1f}s.", flush=True)

    # Preload native CA and pocket indices for all 81 enzymes
    native_map = {}
    for r in enz_rows:
        rec = load_record(Path(r["e18_input_path"]))
        ch_idx = target_chain_indices(r, rec)
        native_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        ref = refs[r["key"]]
        native_map[r["key"]] = (native_ca, [int(p) for p in ref["pocket_positions"]], ref["native_sequence"], r)

    for mname in pending:
        thermal_guard()
        t0 = time.monotonic()
        if mname == "wt":
            seq_by_key = {k: [v[2]] for k, v in native_map.items()}
            k_fold = 1
        else:
            sdata = json.loads((seq_dir / f"{mname}.json").read_text(encoding="utf-8"))
            seq_by_key = {e["key"]: e["sequences"][: args.fold_k] for e in sdata["entries"] if e["group"] == "enzyme_dev"}
            k_fold = args.fold_k

        per_case = []
        for idx, r in enumerate(enz_rows, 1):
            key = r["key"]
            native_ca, pkt_idx, _, _ = native_map[key]
            seqs = seq_by_key[key]
            sample_recs = []
            for si, seq in enumerate(seqs):
                with torch.no_grad():
                    inp = tok([seq], return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                    out = model(inp)
                    ca_p = out["positions"][-1, 0, :, 1, :].float().cpu().numpy().astype(np.float64)
                    plddt = out["plddt"][0, :, 1].float().cpu().numpy()
                    if plddt.max() <= 1.0:
                        plddt = plddt * 100.0
                    mean_plddt = float(plddt.mean())
                    pkt_plddt = float(plddt[pkt_idx].mean()) if pkt_idx else mean_plddt
                    ptm = float(out["ptm"].item()) if "ptm" in out else 0.0
                ca_al, _, _, _, sc_rmsd, sc_tm = kabsch_full(ca_p, native_ca)
                pkt_g = float(np.sqrt(np.mean(np.sum((ca_al[pkt_idx] - native_ca[pkt_idx]) ** 2, axis=-1))))
                pkt_l = kabsch_rmsd_and_tm(ca_p[pkt_idx], native_ca[pkt_idx])[0] if len(pkt_idx) >= 4 else pkt_g
                sample_recs.append(
                    {
                        "sample_idx": si,
                        "scTM": round(sc_tm, 4),
                        "scRMSD": round(sc_rmsd, 3),
                        "pkt_global": round(pkt_g, 3),
                        "pkt_local": round(pkt_l, 3),
                        "pLDDT": round(mean_plddt, 2),
                        "pkt_pLDDT": round(pkt_plddt, 2),
                        "pTM": round(ptm, 4),
                        "pass_tm08": bool(sc_tm >= 0.80),
                        "pass_rmsd2": bool(sc_rmsd <= 2.0),
                        "pass_pktg2": bool(sc_tm >= 0.80 and pkt_g <= 2.0),
                        "pass_pktl2": bool(pkt_l <= 2.0),
                        "pass_strict": bool(sc_tm >= 0.80 and sc_rmsd <= 2.0 and pkt_l <= 2.0),
                    }
                )
            per_case.append(
                {
                    "key": key,
                    "modality": r["modality"],
                    "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)),
                    "length": int(len(native_ca)),
                    "samples": sample_recs,
                    "mean": {
                        "scTM": round(statistics.mean(x["scTM"] for x in sample_recs), 5),
                        "scRMSD": round(statistics.mean(x["scRMSD"] for x in sample_recs), 4),
                        "pkt_global": round(statistics.mean(x["pkt_global"] for x in sample_recs), 4),
                        "pkt_local": round(statistics.mean(x["pkt_local"] for x in sample_recs), 4),
                        "pLDDT": round(statistics.mean(x["pLDDT"] for x in sample_recs), 3),
                        "pkt_pLDDT": round(statistics.mean(x["pkt_pLDDT"] for x in sample_recs), 3),
                        "pass_tm08": round(statistics.mean(float(x["pass_tm08"]) for x in sample_recs) * 100.0, 2),
                        "pass_rmsd2": round(statistics.mean(float(x["pass_rmsd2"]) for x in sample_recs) * 100.0, 2),
                        "pass_pktg2": round(statistics.mean(float(x["pass_pktg2"]) for x in sample_recs) * 100.0, 2),
                        "pass_strict": round(statistics.mean(float(x["pass_strict"]) for x in sample_recs) * 100.0, 2),
                    },
                }
            )
            if idx % 20 == 0 or idx == len(enz_rows):
                print(f"  [esmfold:{mname}] {idx:2d}/{len(enz_rows)} ({time.monotonic()-t0:.1f}s)", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        summary = summarize_esmfold_cases(per_case, mname, k_fold, round(time.monotonic() - t0, 1))
        (esm_dir / f"{mname}.json").write_text(
            json.dumps({"summary": summary, "per_enzyme": per_case}, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"  -> [esmfold:{mname}] scTM={summary['all81']['scTM']:.4f} scRMSD={summary['all81']['scRMSD']:.3f}A "
            f"pktG={summary['all81']['pkt_global']:.3f}A pktL={summary['all81']['pkt_local']:.3f}A "
            f"pLDDT={summary['all81']['pLDDT']:.2f} TM>=0.8={summary['all81']['pass_tm08']:.2f}% "
            f"Strict={summary['all81']['pass_strict']:.2f}% ({summary['elapsed_s']}s)",
            flush=True,
        )

    del model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def summarize_esmfold_cases(per_case: list[dict], name: str, k_fold: int, elapsed_s: float) -> dict:
    def _agg(xs: list[dict]) -> dict:
        return {
            "n_enzymes": len(xs),
            "n_structures": sum(len(e["samples"]) for e in xs),
            "scTM": round(statistics.mean(e["mean"]["scTM"] for e in xs), 4),
            "scRMSD": round(statistics.mean(e["mean"]["scRMSD"] for e in xs), 3),
            "pkt_global": round(statistics.mean(e["mean"]["pkt_global"] for e in xs), 3),
            "pkt_local": round(statistics.mean(e["mean"]["pkt_local"] for e in xs), 3),
            "pLDDT": round(statistics.mean(e["mean"]["pLDDT"] for e in xs), 2),
            "pkt_pLDDT": round(statistics.mean(e["mean"]["pkt_pLDDT"] for e in xs), 2),
            "pass_tm08": round(statistics.mean(e["mean"]["pass_tm08"] for e in xs), 2),
            "pass_rmsd2": round(statistics.mean(e["mean"]["pass_rmsd2"] for e in xs), 2),
            "pass_pktg2": round(statistics.mean(e["mean"]["pass_pktg2"] for e in xs), 2),
            "pass_strict": round(statistics.mean(e["mean"]["pass_strict"] for e in xs), 2),
        }

    by_mod = defaultdict(list)
    for e in per_case:
        by_mod[e["modality"]].append(e)
    post = [e for e in per_case if e["is_post_lmpnn"]]
    return {
        "name": name,
        "k_per_enzyme": k_fold,
        "elapsed_s": elapsed_s,
        "all81": _agg(per_case),
        "post12": _agg(post),
        "by_modality": {m: _agg(xs) for m, xs in sorted(by_mod.items())},
    }


def parse_cif_coords(cif_path: Path):
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    ca_a, lig_xyz = [], []
    for idx_ch, ch in enumerate(model):
        for res in ch:
            if idx_ch == 0:
                if "CA" in res:
                    pos = res["CA"][0].pos
                    ca_a.append([pos.x, pos.y, pos.z])
            else:
                for atom in res:
                    if atom.element.name != "H":
                        lig_xyz.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return np.asarray(ca_a, dtype=np.float64), np.asarray(lig_xyz, dtype=np.float64)


def eval_protenix_best_sample(
    pred_dir: Path,
    job_name: str,
    nat_ca: np.ndarray,
    pkt_idx: list[int],
    nat_y: np.ndarray,
    n_samples: int,
) -> dict | None:
    best = None
    best_rank = -1e9
    oracle_lig = 1e9
    for s in range(n_samples):
        cifs = sorted((pred_dir / job_name).rglob(f"*_sample_{s}.cif"))
        if not cifs:
            continue
        cif_p = cifs[0]
        cjs = sorted(cif_p.parent.glob(f"*summary_confidence*sample_{s}.json"))
        rank, iptm, ptm, plddt = 0.0, 0.0, 0.0, 0.0
        if cjs:
            cj = json.loads(cjs[0].read_text(encoding="utf-8"))
            rank = float(cj.get("ranking_score", 0.0))
            iptm = float(cj.get("iptm", 0.0))
            ptm = float(cj.get("ptm", 0.0))
            plddt = float(cj.get("plddt", 0.0))
        ca_p, lig_p = parse_cif_coords(cif_p)
        if len(ca_p) != len(nat_ca):
            continue
        ca_al, R, t_p, t_q, sc_rmsd, sc_tm = kabsch_full(ca_p, nat_ca)
        pkt_g = float(np.sqrt(np.mean(np.sum((ca_al[pkt_idx] - nat_ca[pkt_idx]) ** 2, axis=-1))))
        pkt_l = kabsch_rmsd_and_tm(ca_p[pkt_idx], nat_ca[pkt_idx])[0] if len(pkt_idx) >= 4 else pkt_g
        lig_c = None
        if len(lig_p) > 0 and len(nat_y) > 0:
            lig_al = (lig_p - t_p) @ R.T + t_q
            lig_c = round(float(np.linalg.norm(lig_al.mean(0) - nat_y.mean(0))), 3)
            oracle_lig = min(oracle_lig, lig_c)
        rec = {
            "best_sample": s,
            "ranking_score": round(rank, 4),
            "scTM": round(sc_tm, 4),
            "scRMSD": round(sc_rmsd, 3),
            "pkt_global": round(pkt_g, 3),
            "pkt_local": round(pkt_l, 3),
            "ligC": lig_c,
            "ipTM": round(iptm, 4),
            "pTM": round(ptm, 4),
            "pLDDT": round(plddt, 2),
            "pass_tm08": bool(sc_tm >= 0.80),
            "pass_pktg2": bool(sc_tm >= 0.80 and pkt_g <= 2.0),
            "pass_lig3": bool(sc_tm >= 0.80 and lig_c is not None and lig_c <= 3.0),
            "pass_phys_strict": bool(sc_tm >= 0.80 and pkt_g <= 2.0 and lig_c is not None and lig_c <= 3.0),
            "pass_holo_iptm07": bool(sc_tm >= 0.80 and pkt_l <= 2.0 and iptm >= 0.70),
        }
        if rank > best_rank:
            best_rank = rank
            best = rec
    if best is not None:
        best["oracle_ligC"] = round(oracle_lig, 3) if oracle_lig < 1e8 else None
    return best


def run_stage_protenix(args, specs: list[dict], rows: list[dict], refs: dict[str, dict], out_dir: Path) -> None:
    ptx_dir = out_dir / "protenix_ism_62"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "sequences"

    # Load exact 62 ISM-WT-foldable keys & verified True-Holo ligand specs (read-only!)
    wt_sum = json.loads(args.ism_wt_summary.read_text(encoding="utf-8"))
    foldable_keys = [
        x["key"] for x in wt_sum["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80
    ]
    base_inputs = {j["name"]: j for j in json.loads(args.ism_wt_inputs.read_text(encoding="utf-8"))}
    rows_by_key = {r["key"]: r for r in rows if r["group"] == "enzyme_dev"}

    # Preload native coords for the 62 foldable enzymes
    nat_map = {}
    for k in foldable_keys:
        r = rows_by_key[k]
        rec = load_record(Path(r["e18_input_path"]))
        ch_idx = target_chain_indices(r, rec)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        nat_y = np.asarray(rec["Y"], dtype=np.float64)
        if "Y_m" in rec:
            nat_y = nat_y[np.asarray(rec["Y_m"], dtype=np.float64) > 0.5]
        nat_map[k] = (nat_ca, [int(p) for p in refs[k]["pocket_positions"]], nat_y, r)

    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = str(args.protenix_root)
    env["TORCH_HOME"] = str(args.torch_cache)
    env["LAYERNORM_TYPE"] = "torch"
    env["PATH"] = f"{args.protenix_bin.parent}:{env.get('PATH', '')}"

    print(
        f"[Stage C: protenix] Using {len(foldable_keys)} ISM-WT-foldable EnzBench-Dev enzymes "
        f"(K={args.fold_k}, diffusion_samples={args.protenix_samples})",
        flush=True,
    )

    for sp in specs:
        mname = sp["name"]
        res_json = ptx_dir / f"{mname}.json"
        if not args.overwrite:
            check_cached_context(ptx_dir / mname, base_inputs)
        if res_json.is_file() and not args.overwrite:
            print(f"[Stage C: protenix] Reusing cached {res_json.name}", flush=True)
            continue

        thermal_guard()
        t0 = time.monotonic()
        sdata = json.loads((seq_dir / f"{mname}.json").read_text(encoding="utf-8"))
        seq_by_key = {e["key"]: e["sequences"][: args.fold_k] for e in sdata["entries"] if e["group"] == "enzyme_dev"}

        model_work = ptx_dir / mname
        pred_out = model_work / "preds"
        model_work.mkdir(parents=True, exist_ok=True)
        pred_out.mkdir(parents=True, exist_ok=True)

        # Build only jobs whose outputs do not yet exist (resumable even mid-model!)
        all_jobs = []
        todo_jobs = []
        for k in foldable_keys:
            for si, seq in enumerate(seq_by_key[k]):
                jname = f"{k}__s{si}"
                entry = json.loads(json.dumps(base_inputs[k]))
                entry["name"] = jname
                entry["sequences"][0]["proteinChain"]["sequence"] = seq
                all_jobs.append((k, si, jname))
                done_cifs = list((pred_out / jname).rglob(f"*_sample_{args.protenix_samples - 1}.cif"))
                if args.overwrite or not done_cifs:
                    todo_jobs.append(entry)

        save_context_keys(model_work, base_inputs, foldable_keys)
        if todo_jobs:
            in_json = model_work / "protenix_inputs.json"
            in_json.write_text(json.dumps(todo_jobs, indent=2), encoding="utf-8")
            cmd = [
                str(args.protenix_bin),
                "pred",
                "-i",
                str(in_json),
                "-o",
                str(pred_out),
                "-n",
                "protenix_mini_ism_v0.5.0",
                "-s",
                "101",
                "-e",
                str(args.protenix_samples),
                "-d",
                "bf16",
                "--use_msa",
                "false",
                "--use_template",
                "false",
                "--trimul_kernel",
                "torch",
                "--triatt_kernel",
                "torch",
                "--use_default_params",
                "true",
            ]
            print(
                f"  [protenix:{mname}] Running {len(todo_jobs)}/{len(all_jobs)} True-Holo complexes "
                f"(-e {args.protenix_samples}) ...",
                flush=True,
            )
            proc = subprocess.run(cmd, env=env, cwd=str(model_work), check=False)
            print(f"  [protenix:{mname}] CLI exited rc={proc.returncode} in {time.monotonic()-t0:.1f}s", flush=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Protenix CLI failed for {mname} with exit code {proc.returncode}")

        # Score all 62 enzymes x K
        by_key = defaultdict(list)
        for k, si, jname in all_jobs:
            nat_ca, pkt_idx, nat_y, _ = nat_map[k]
            rec = eval_protenix_best_sample(pred_out, jname, nat_ca, pkt_idx, nat_y, args.protenix_samples)
            if rec is not None:
                rec["sample_idx"] = si
                by_key[k].append(rec)

        per_enzyme = []
        for k in foldable_keys:
            r = rows_by_key[k]
            srecs = by_key.get(k, [])
            if not srecs:
                continue
            lig_vals = [x["ligC"] for x in srecs if x["ligC"] is not None]
            per_enzyme.append(
                {
                    "key": k,
                    "modality": r["modality"],
                    "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)),
                    "length": int(len(nat_map[k][0])),
                    "samples": srecs,
                    "mean": {
                        "scTM": round(statistics.mean(x["scTM"] for x in srecs), 5),
                        "scRMSD": round(statistics.mean(x["scRMSD"] for x in srecs), 4),
                        "pkt_global": round(statistics.mean(x["pkt_global"] for x in srecs), 4),
                        "pkt_local": round(statistics.mean(x["pkt_local"] for x in srecs), 4),
                        "ligC": round(statistics.mean(lig_vals), 4) if lig_vals else None,
                        "ipTM": round(statistics.mean(x["ipTM"] for x in srecs), 5),
                        "pTM": round(statistics.mean(x["pTM"] for x in srecs), 5),
                        "pLDDT": round(statistics.mean(x["pLDDT"] for x in srecs), 3),
                        "pass_tm08": round(statistics.mean(float(x["pass_tm08"]) for x in srecs) * 100.0, 2),
                        "pass_pktg2": round(statistics.mean(float(x["pass_pktg2"]) for x in srecs) * 100.0, 2),
                        "pass_lig3": round(statistics.mean(float(x["pass_lig3"]) for x in srecs) * 100.0, 2),
                        "pass_phys_strict": round(statistics.mean(float(x["pass_phys_strict"]) for x in srecs) * 100.0, 2),
                        "pass_holo_iptm07": round(statistics.mean(float(x["pass_holo_iptm07"]) for x in srecs) * 100.0, 2),
                    },
                }
            )

        summary = summarize_protenix_cases(
            per_enzyme, mname, args.fold_k, args.protenix_samples, round(time.monotonic() - t0, 1),
            expected_keys=foldable_keys,
        )
        res_json.write_text(json.dumps({"summary": summary, "per_enzyme": per_enzyme}, indent=2) + "\n", encoding="utf-8")
        a = summary["all62"]
        print(
            f"  -> [protenix:{mname}] n={a['n_enzymes']} ({a['n_structures']}) | "
            f"scTM={a['scTM']:.4f} scRMSD={a['scRMSD']:.3f}A pktG={a['pkt_global']:.3f}A "
            f"ligC={a['ligC']:.3f}A ipTM={a['ipTM']:.4f} | "
            f"TM>=0.8={a['pass_tm08']:.2f}% pktG<=2={a['pass_pktg2']:.2f}% "
            f"ligC<=3={a['pass_lig3']:.2f}% physStrict={a['pass_phys_strict']:.2f}% "
            f"HoloPass={a['pass_holo_iptm07']:.2f}% ({summary['elapsed_s']}s)",
            flush=True,
        )


def summarize_protenix_cases(
    per_enzyme: list[dict], name: str, k_fold: int, n_ode: int, elapsed_s: float, *, expected_keys=()
) -> dict:
    def _agg(xs: list[dict]) -> dict:
        if not xs:
            return {"n_enzymes": 0}
        ligs = [e["mean"]["ligC"] for e in xs if e["mean"]["ligC"] is not None]
        return {
            "n_enzymes": len(xs),
            "n_structures": sum(len(e["samples"]) for e in xs),
            "scTM": round(statistics.mean(e["mean"]["scTM"] for e in xs), 4),
            "scRMSD": round(statistics.mean(e["mean"]["scRMSD"] for e in xs), 3),
            "pkt_global": round(statistics.mean(e["mean"]["pkt_global"] for e in xs), 3),
            "pkt_local": round(statistics.mean(e["mean"]["pkt_local"] for e in xs), 3),
            "ligC": round(statistics.mean(ligs), 3) if ligs else None,
            "ipTM": round(statistics.mean(e["mean"]["ipTM"] for e in xs), 4),
            "pTM": round(statistics.mean(e["mean"]["pTM"] for e in xs), 4),
            "pLDDT": round(statistics.mean(e["mean"]["pLDDT"] for e in xs), 2),
            "pass_tm08": round(statistics.mean(e["mean"]["pass_tm08"] for e in xs), 2),
            "pass_pktg2": round(statistics.mean(e["mean"]["pass_pktg2"] for e in xs), 2),
            "pass_lig3": round(statistics.mean(e["mean"]["pass_lig3"] for e in xs), 2),
            "pass_phys_strict": round(statistics.mean(e["mean"]["pass_phys_strict"] for e in xs), 2),
            "pass_holo_iptm07": round(statistics.mean(e["mean"]["pass_holo_iptm07"] for e in xs), 2),
        }

    by_mod = defaultdict(list)
    for e in per_enzyme:
        by_mod[e["modality"]].append(e)
    post = [e for e in per_enzyme if e["is_post_lmpnn"]]
    return {
        "name": name,
        "k_per_enzyme": k_fold,
        "ode_samples": n_ode,
        "elapsed_s": elapsed_s,
        "all62": _agg(per_enzyme),
        "quality": quality_report({name: index_families(per_enzyme)}, k_fold, n_ode, expected_keys),
        "post_lmpnn": _agg(post),
        "by_modality": {m: _agg(xs) for m, xs in sorted(by_mod.items())},
    }


def run_stage_summary(specs: list[dict], out_dir: Path) -> None:
    report = {
        "benchmark": "EnzBench-Dev Unified Multi-Axis Evaluation",
        "models": [sp["name"] for sp in specs],
        "sequence": {},
        "esmfold_81": {},
        "protenix_ism_62": {},
        "bootstrap_vs_official_ar": {"esmfold_81": {}, "protenix_ism_62": {}},
        "bootstrap_vs_v3_stage2": {"esmfold_81": {}, "protenix_ism_62": {}},
    }

    seq_dir = out_dir / "sequences"
    esm_dir = out_dir / "esmfold_81"
    ptx_dir = out_dir / "protenix_ism_62"

    esm_maps = {}
    ptx_maps = {}

    if (esm_dir / "wt.json").is_file():
        wt_d = json.loads((esm_dir / "wt.json").read_text(encoding="utf-8"))
        report["esmfold_81"]["wt"] = wt_d["summary"]

    for sp in specs:
        m = sp["name"]
        if (seq_dir / f"{m}.json").is_file():
            report["sequence"][m] = json.loads((seq_dir / f"{m}.json").read_text(encoding="utf-8"))["summary"]
        if (esm_dir / f"{m}.json").is_file():
            d = json.loads((esm_dir / f"{m}.json").read_text(encoding="utf-8"))
            report["esmfold_81"][m] = d["summary"]
            esm_maps[m] = {e["key"]: e["mean"] for e in d["per_enzyme"]}
        if (ptx_dir / f"{m}.json").is_file():
            d = json.loads((ptx_dir / f"{m}.json").read_text(encoding="utf-8"))
            report["protenix_ism_62"][m] = summary_with_quality(d)
            ptx_maps[m] = {e["key"]: e["mean"] for e in d["per_enzyme"]}

    def _boot_suite(maps: dict, ref_name: str, metrics: list[str], out_bucket: dict):
        if ref_name not in maps:
            return
        ref_m = maps[ref_name]
        for m, cur_m in maps.items():
            if m == ref_name:
                continue
            keys = sorted(set(ref_m) & set(cur_m))
            if not keys:
                continue
            out_bucket[m] = {}
            for k_met in metrics:
                vals_a = [cur_m[k][k_met] for k in keys if cur_m[k][k_met] is not None and ref_m[k][k_met] is not None]
                vals_b = [ref_m[k][k_met] for k in keys if cur_m[k][k_met] is not None and ref_m[k][k_met] is not None]
                if vals_a:
                    out_bucket[m][k_met] = paired_bootstrap_ci(
                        np.asarray(vals_a), np.asarray(vals_b), n_boot=10000, seed=20261207
                    )

    _boot_suite(esm_maps, "official_ar", ["scTM", "scRMSD", "pkt_global", "pkt_local", "pass_strict"], report["bootstrap_vs_official_ar"]["esmfold_81"])
    _boot_suite(esm_maps, "v3_stage2_8p2", ["scTM", "scRMSD", "pkt_global", "pkt_local", "pass_strict"], report["bootstrap_vs_v3_stage2"]["esmfold_81"])
    _boot_suite(ptx_maps, "official_ar", ["scTM", "scRMSD", "pkt_global", "ligC", "ipTM", "pass_lig3", "pass_phys_strict", "pass_holo_iptm07"], report["bootstrap_vs_official_ar"]["protenix_ism_62"])
    _boot_suite(ptx_maps, "v3_stage2_8p2", ["scTM", "scRMSD", "pkt_global", "ligC", "ipTM", "pass_lig3", "pass_phys_strict", "pass_holo_iptm07"], report["bootstrap_vs_v3_stage2"]["protenix_ism_62"])

    out_path = out_dir / "enzbench_dev_unified_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Stage D: summary] Wrote unified report -> {out_path}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["seq", "esmfold", "protenix", "summary", "all"])
    ap.add_argument("--models", default=None, help="Comma-separated subset of model names")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--ar-weights", type=Path, required=True)
    ap.add_argument("--proteinmpnn-weights", type=Path, default=None)
    ap.add_argument("--stage1-weights", type=Path, required=True)
    ap.add_argument("--stage2-weights", type=Path, required=True)
    ap.add_argument("--m5-weights", type=Path, required=True)
    ap.add_argument("--ism-wt-summary", type=Path, required=True)
    ap.add_argument("--ism-wt-inputs", type=Path, required=True)
    ap.add_argument("--protenix-bin", type=Path, required=True)
    ap.add_argument("--protenix-root", type=Path, required=True)
    ap.add_argument("--hf-cache", type=Path, required=True)
    ap.add_argument("--torch-cache", type=Path, required=True)
    ap.add_argument("--seq-samples", type=int, default=10)
    ap.add_argument("--fold-k", type=int, default=2)
    ap.add_argument("--protenix-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--preset-config", type=Path, default=None, help="Optional decoding_presets.json override")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, refs = load_panel_and_refs(args.panel, args.references)
    specs = build_model_specs(args)

    if args.stage in ("seq", "all"):
        run_stage_seq(args, specs, rows, refs, args.out_dir)
    if args.stage in ("esmfold", "all"):
        run_stage_esmfold(args, specs, rows, refs, args.out_dir)
    if args.stage in ("protenix", "all"):
        run_stage_protenix(args, specs, rows, refs, args.out_dir)
    if args.stage in ("summary", "all"):
        run_stage_summary(specs, args.out_dir)


if __name__ == "__main__":
    main()
