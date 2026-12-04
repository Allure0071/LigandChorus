#!/usr/bin/env python3
"""Phase 2 Deepest Coupling (GPU 0, mlip): M7 — Unified Online Physics-in-the-Loop Evo+OrbQM Joint GRPO!

For every single on-policy rollout group (G=4) sampled from the LIVE policy pi_theta:
  1. Scores all G=4 sequences LIVE with 4-Judge Online Mode-B Evo+Stability:
       (0.35 VespaG v2 + 0.50 ProSST-2048 3D + 0.15 ESM3-open 1.4B 3D) x Hinge ThermoMPNN-2025 sum(-ddG)
  2. Packs all G=4 sidechains LIVE on GPU (LigandMPNN Packer) and computes the locked OrbMol + GFN2-ALPB
     thermodynamic cycle dG_int^aq (with r_cov+/-1 covalent peptide-bond protection & q_B-stratified QC)
     across 12 parallel CPU single-point workers + GPU OrbMol in ~2.5s/step!
  3. Combines BOTH signals on the EXACT SAME on-policy rollouts:
       R_joint(y) = (0.50 * r_Evo3(y) + 0.50 * r_OrbQM_ALPB(y)) * Gate_ThermoMPNN25(y)
     (clashes / QC failures receive r_OrbQM = 0.0 so the policy directly learns physical geometry online!)
"""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import numpy as np
np.int = int
np.float = float
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/yxhuang/ligandmpnn_official",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
    "/data_raid2/lyzhao/v23_orbqm_5mod_20261205",
    "/data_raid2/lyzhao/v23_evoqm_fusion_20261205",
]

import score_orbqm_alpb_250 as qm
from sample_pack_250_5mod import ATOMIC_NUM_TO_SYM, METALS_Z, load_sc_packer, native_pocket_1based, pack_one
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.grpo import GRPOConfig, grpo_loss_for_group, prepare_policy_for_grpo
from phase1_gpu0_pareto_and_evorl_v2 import EVO_CACHE_DIR, EVO_POOL_FILE, FUSION_ROOT
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train_v23 import MmapPool
from train_v23_evorl_online_modeb import (
    DEVICE,
    GENERAL_MMAP,
    OnlineModeBScorer,
    V23_PROTO,
    V23_WEIGHTS,
    W_ESM3,
    W_PROSST,
    W_VESPAG,
    general_sft_step,
    rank_percentiles_np,
    sha256_file,
    thermal_guard,
)

OUT_DIR = FUSION_ROOT / "m7_online_evoqm_grpo"


def _run_sp_alpb(args):
    xyz_p, chrg, uhf, work_d = args
    e, g, ok = qm.run_xtb_alpb(xyz_p, chrg, uhf, work_d, ["--gfn", "2", "--alpb", "water"], threads=1, timeout=40)
    return e, g, ok


def score_group_orbqm_live(
    cands_np: np.ndarray,
    rec: dict,
    fixed_res: list[int],
    model_sc,
    orb_calc,
    ase_read_fn,
    tmp_root: Path,
    pool_exec: ThreadPoolExecutor,
) -> tuple[np.ndarray, int]:
    """Pack G candidates on GPU, run parallel single-point GFN2-ALPB on CPU + OrbMol on GPU -> (dG_arr, n_pass)."""
    G = cands_np.shape[0]
    preps = []
    sp_tasks = []
    for g in range(G):
        vdir = tmp_root / f"c{g}"
        vdir.mkdir(parents=True, exist_ok=True)
        pdb_p = vdir / "packed.pdb"
        pack_one(model_sc, rec, torch.from_numpy(cands_np[g]).long(), 42, pdb_p)
        try:
            prep = qm.prepare_fragments_v2({"packed_pdb": str(pdb_p), "fixed_pocket_res_1based": fixed_res}, vdir)
        except Exception:
            preps.append(None)
            continue
        cpx_lines = prep["partA_xyz"] + prep["partB_xyz"]
        cpx_xyz = vdir / "cpx.xyz"
        pA_xyz = vdir / "partA.xyz"
        pB_xyz = vdir / "partB.xyz"
        qm.write_xyz(cpx_xyz, cpx_lines, "cpx")
        qm.write_xyz(pA_xyz, prep["partA_xyz"], "partA")
        qm.write_xyz(pB_xyz, prep["partB_xyz"], "partB")
        dmin = qm.min_heavy_dist(cpx_lines)
        info = {
            "prep": prep, "cpx_xyz": cpx_xyz, "pA_xyz": pA_xyz, "pB_xyz": pB_xyz, "dmin": dmin, "vdir": vdir,
            "idx_c": len(sp_tasks),
        }
        sp_tasks.append((cpx_xyz, prep["q_cpx"], prep["uhf_cpx"], vdir / "g2_c"))
        sp_tasks.append((pA_xyz, prep["q_A"], prep["uhf_A"], vdir / "g2_a"))
        sp_tasks.append((pB_xyz, prep["q_B"], prep["uhf_B"], vdir / "g2_b"))
        preps.append(info)

    sp_results = list(pool_exec.map(_run_sp_alpb, sp_tasks)) if sp_tasks else []

    def eval_orb(xyz_p: Path, chrg: int, uhf: int) -> float:
        atoms = ase_read_fn(str(xyz_p))
        atoms.info["charge"] = int(chrg)
        atoms.info["spin"] = int(uhf) + 1
        atoms.calc = orb_calc
        return float(atoms.get_potential_energy())

    dgs = np.full(G, np.nan, dtype=np.float64)
    n_pass = 0
    for g, info in enumerate(preps):
        if info is None:
            continue
        ic = info["idx_c"]
        ec, gc, okc = sp_results[ic]
        ea, ga, oka = sp_results[ic + 1]
        eb, gb, okb = sp_results[ic + 2]
        if not (okc and oka and okb) or None in (gc, ga, gb):
            continue
        prep = info["prep"]
        ddg_solv = (gc - ga - gb) * qm.HARTREE_TO_KCAL
        try:
            e_cpx = eval_orb(info["cpx_xyz"], prep["q_cpx"], prep["uhf_cpx"])
            e_A = eval_orb(info["pA_xyz"], prep["q_A"], prep["uhf_A"])
            e_B = eval_orb(info["pB_xyz"], prep["q_B"], prep["uhf_B"])
            dg_aq = (e_cpx - e_A - e_B) * qm.EV_TO_KCAL + ddg_solv
            lo, hi = qm.qc_window(prep["q_B"])
            if (lo <= dg_aq <= hi) and (info["dmin"] >= 0.85):
                dgs[g] = dg_aq
                n_pass += 1
        except Exception:
            continue
    return dgs, n_pass


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = 20261211
    total_steps = 160
    group_size = 4
    grad_accum = 8
    lr = 1.0e-5
    kl_beta = 0.05
    sft_weight = 0.25

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    # Filter EVO pool to enzymes cleanly compatible with GPU sidechain packing + OrbMol+ALPB
    raw_pool = [json.loads(ln) for ln in EVO_POOL_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ready = []
    for it in raw_pool:
        cp = EVO_CACHE_DIR / f"{it['key']}.npz"
        if not cp.is_file():
            continue
        with np.load(cp) as z:
            if not {"vespag_v2", "prosst_ss", "esm3_st", "thermompnn25"}.issubset(set(z.files)):
                continue
        rec = load_record(Path(it["npz_path"]))
        yt = [int(z) for z in rec["Y_t"]]
        if any(z not in ATOMIC_NUM_TO_SYM for z in yt):
            continue
        if it.get("modality") == "catalytic_metal" and not any(z in METALS_Z for z in yt):
            continue
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        valid = feat["mask"].bool() & feat["chain_mask"].bool()
        if int(valid.sum().item()) != int(feat["S"].shape[-1]):
            continue
        fixed_res = native_pocket_1based(feat)
        if not (6 <= len(fixed_res) <= 22):
            continue
        ready.append({**it, "fixed_res": fixed_res})
    print(f"[M7 Online Evo+OrbQM GRPO] Ready joint-compatible 5-modality enzymes: {len(ready)}/{len(raw_pool)}", flush=True)
    assert len(ready) >= 50

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    policy = build_from_protocol(proto).to(DEVICE)
    base_sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    policy.load_state_dict(base_sd, strict=True)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    online_scorer = OnlineModeBScorer(DEVICE)
    model_sc = load_sc_packer()

    from ase.io import read as ase_read
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    orbff, adapter = pretrained.orb_v3_conservative_omol(
        weights_path=qm.ORB_CKPT, device="cuda:0", precision="float32-high",
    )
    orb_calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cuda:0")
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")
    print(f"[M7] All LIVE scorers loaded (ProSST-2048 + ESM3-1.4B + Packer + OrbMol) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    planned_updates = total_steps // grad_accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=lr * 0.1)

    cfg = GRPOConfig(
        group_size=group_size, clip_eps=0.2, kl_beta=kl_beta, sft_anchor_weight=0.0,
        v2_rounds=4, v2_refine_rounds=1, v2_remask_frac=0.20, v2_shell_bonus=-0.15, eval_mask_fraction=0.5,
    )
    hinge_floor, hinge_scale, hinge_min = -2.0, 3.0, 0.25

    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"kl": [], "sft": [], "dg": [], "qm_pass": [], "qm_used": [], "gate_act": []}
    live_tmp_base = Path("/data_raid2/lyzhao/tmp/m7_live_work")
    live_tmp_base.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=12) as pool_exec:
        for step in range(1, total_steps + 1):
            if step % 30 == 1:
                thermal_guard(0, 78, 68)

            it = ready[rng.randrange(len(ready))]
            rec = load_record(Path(it["npz_path"]))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            mask = feat["mask"]
            valid = feat["mask"].bool() & feat["chain_mask"].bool()
            wt_S = feat["S"][0]
            L = int(wt_S.shape[0])
            pkt_bool = np.zeros(L, dtype=bool)
            for r1 in it["fixed_res"]:
                if 1 <= r1 <= L:
                    pkt_bool[r1 - 1] = True

            with np.load(EVO_CACHE_DIR / f"{it['key']}.npz") as z:
                vg_tab = z["vespag_v2"].astype(np.float32)
                th_tab = z["thermompnn25"].astype(np.float32)
                prosst_ss = z["prosst_ss"]
                esm3_st = z["esm3_st"]

            policy.eval()
            with torch.no_grad():
                enc_pol = policy.encode(feat)
                cands = policy.sample_v2(
                    enc_pol, mask, valid,
                    samples=group_size, inside=0.30, outside=0.40,
                    rounds=cfg.v2_rounds, refine_rounds=cfg.v2_refine_rounds,
                    remask_frac=cfg.v2_remask_frac, shell_bonus=cfg.v2_shell_bonus,
                    seed=seed + step,
                )

            cands_np = cands.clamp(0, 19).cpu().numpy()
            pos_arange = np.arange(L)
            pos_w = np.where(pkt_bool, 2.0, 1.0)
            pos_w = pos_w / pos_w.sum()
            vg_scores = np.array([float((vg_tab[pos_arange, cands_np[g]] * pos_w).sum()) for g in range(group_size)])

            wt_np = wt_S.clamp(0, 19).cpu().numpy()
            th_sum = np.array([
                float(th_tab[cands_np[g] != wt_np, cands_np[g][cands_np[g] != wt_np]].sum())
                if (cands_np[g] != wt_np).any() else 0.0
                for g in range(group_size)
            ], dtype=np.float64)
            th_rel = th_sum - float(np.median(th_sum))
            gates = np.maximum(hinge_min, np.exp(-np.maximum(0.0, hinge_floor - th_rel) / hinge_scale))

            pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, rng_np)
            r_evo = (
                W_VESPAG * rank_percentiles_np(vg_scores)
                + W_PROSST * rank_percentiles_np(pr_scores)
                + W_ESM3 * rank_percentiles_np(e3_scores)
            )

            # LIVE Physics-in-the-Loop OrbMol + GFN2-ALPB scoring on the exact same G=4 rollouts!
            step_dir = live_tmp_base / f"s{step}"
            try:
                dgs, n_pass = score_group_orbqm_live(cands_np, rec, it["fixed_res"], model_sc, orb_calc, ase_read, step_dir, pool_exec)
            finally:
                shutil.rmtree(step_dir, ignore_errors=True)

            recent["qm_pass"].append(n_pass / group_size)
            if n_pass >= 2:
                # Higher -dG (stronger binding) gets higher rank; QC-failed/clash candidates get 0.0 penalty!
                valid_idx = np.where(~np.isnan(dgs))[0]
                r_qm = np.zeros(group_size, dtype=np.float64)
                r_qm[valid_idx] = rank_percentiles_np(-dgs[valid_idx])
                r_comb = 0.50 * r_evo + 0.50 * r_qm
                recent["qm_used"].append(1.0)
                recent["dg"].append(float(np.nanmedian(dgs)))
            else:
                r_comb = r_evo
                recent["qm_used"].append(0.0)

            rewards = (r_comb * gates).astype(np.float32)

            loss_rl, grpo_stats = grpo_loss_for_group(policy, ref_model, feat, wt_S, valid[0], cands, rewards, cfg, generator=gen)
            loss_sft = general_sft_step(policy, general_pool, rng, gen)
            total_loss = loss_rl + (sft_weight * loss_sft if loss_sft is not None else 0.0)
            (total_loss / grad_accum).backward()

            recent["kl"].append(float(grpo_stats.get("kl_k3", 0.0)))
            recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
            recent["gate_act"].append(float((gates < 0.999).mean()))

            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1

            if step == 1 or step % 20 == 0 or step == total_steps:
                dg_m = float(np.mean(recent["dg"][-20:])) if recent["dg"] else 0.0
                print(
                    f"  [M7-OnlineEvoQM step {step:3d}/{total_steps} upd={updates:2d}] "
                    f"kl={np.mean(recent['kl'][-20:]):.5f} sft={np.mean(recent['sft'][-20:]):.3f} "
                    f"qm_pass={np.mean(recent['qm_pass'][-20:])*100:.1f}% qm_used={np.mean(recent['qm_used'][-20:])*100:.0f}% "
                    f"med_dG={dg_m:+.1f} gate_act={np.mean(recent['gate_act'][-20:])*100:.0f}% ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    shutil.rmtree(live_tmp_base, ignore_errors=True)
    last_ckpt = OUT_DIR / "last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, last_ckpt)
    enc_unchanged = all(torch.equal(policy.state_dict()[k].cpu(), base_sd[k].cpu()) for k in base_sd if k.startswith("ligandmpnn."))
    assert enc_unchanged, "FATAL: encoder modified!"
    meta = {
        "method": "M7_Online_PhysicsInTheLoop_EvoOrbQM_GRPO",
        "total_steps": total_steps, "group_size": group_size, "total_live_rollouts": total_steps * group_size,
        "updates": updates, "kl_beta": kl_beta, "sft_weight": sft_weight,
        "qm_live_qc_pass_rate": round(float(np.mean(recent["qm_pass"])), 4),
        "qm_step_active_rate": round(float(np.mean(recent["qm_used"])), 4),
        "gate_active_frac": round(float(np.mean(recent["gate_act"])), 4),
        "encoder_bitwise_unchanged": enc_unchanged, "sha256": sha256_file(last_ckpt),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (OUT_DIR / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE M7 Online Evo+OrbQM GRPO: {last_ckpt} (enc_unchanged={enc_unchanged}, qm_pass={meta['qm_live_qc_pass_rate']*100:.1f}%, {meta['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
