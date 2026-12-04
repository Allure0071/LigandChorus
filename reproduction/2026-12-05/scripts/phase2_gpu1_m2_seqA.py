#!/usr/bin/env python3
"""Phase 2 (GPU 1, rlpt):
  1. Train M2 (Seq-A: EvoRL-v2 -> Constrained 5-modality OrbQM-DPO, KL-anchored to EvoRL-v2, 3 epochs + 0.35 Plan A SFT).
  2. Scan M1b (Layer-0 Rewarded Soup & TIES-Merging between OrbQM-DPO and fixed EvoRL-v2) on EnzBench-Dev 8+2.
"""

import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/projects/LigandChorus/reproduction/2026-11-27/scripts",
    "/data_raid2/lyzhao/v23_posttrain_comparison_20261205",
    "/data_raid2/lyzhao/v23_evoqm_fusion_20261205",
]

from eval_both_posttrain_suite import SCHEDULES, eval_enzbench
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from phase1_gpu1_m1_soup import linear_soup, load_sd, ties_merge
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train_v23 import MmapPool

DEVICE = torch.device("cuda:0")
AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}

V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
BASE_CKPT = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
ORBQM_CKPT = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt")
PAIRS_FILE = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/orbqm_5mod_pairs.jsonl")
GENERAL_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")

FUSION_ROOT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205")
EVORL_V2_CKPT = FUSION_ROOT / "evorl_v2_800/last.pt"
M2_DIR = FUSION_ROOT / "m2_seqA_evo2qm"
M1B_DIR = FUSION_ROOT / "m1b_soup_v2"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def general_sft_step(policy, general_pool: MmapPool, rng: random.Random, gen: torch.Generator):
    idx = rng.randrange(len(general_pool))
    feat, lm, _ = general_pool.fetch_on_device(idx, DEVICE)
    mask = feat["mask"]
    valid = lm & (feat["S"] >= 0) & (feat["S"] < 20)
    if not bool(valid.any()):
        return None
    with torch.no_grad():
        static_enc = policy.encode_static(feat)
    t_frac = 0.85 * float(torch.rand((), device=DEVICE, generator=gen).item())
    u = torch.rand(valid.shape, device=DEVICE, generator=gen)
    keep = valid & (u < t_frac)
    masked = valid & (~keep)
    if not bool(masked.any()):
        return None
    noisy = feat["S"].masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
    enc = policy.apply_vcb(static_enc)
    logits = policy.decode(enc, mask, noisy, clock)[:, :, :20].float()
    return F.cross_entropy(logits[masked], feat["S"][masked], label_smoothing=0.05)


def train_m2_seqA():
    t0 = time.monotonic()
    M2_DIR.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(ln) for ln in PAIRS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]

    epochs = 3
    lr = 1.2e-5
    beta = 2.0
    kl_weight = 0.50
    sft_replay_weight = 0.35
    grad_accum = 8
    seed = 20261206

    torch.manual_seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    policy = build_from_protocol(proto).to(DEVICE)
    policy.load_state_dict(load_sd(EVORL_V2_CKPT), strict=True)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    policy.ligandmpnn.eval()
    for p in policy.ligandmpnn.parameters():
        p.requires_grad_(False)

    enc_cache = {}
    unique_items = {p["key"]: p["npz_path"] for p in pairs}
    with torch.inference_mode():
        for key, npz_p in unique_items.items():
            rec = load_record(Path(npz_p))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            static_enc = policy.encode_static(feat)
            enc_cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "mask": feat["mask"].detach().cpu(),
                "valid": (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu(),
            }
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")
    print(f"[M2 Seq-A] Cached {len(enc_cache)} enzymes, {len(pairs)} pairs, {len(general_pool)} PlanA", flush=True)

    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    planned_updates = max(1, (len(pairs) * epochs + grad_accum - 1) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=lr * 0.1)

    updates = 0
    for ep in range(1, epochs + 1):
        policy.eval()
        policy.ligandmpnn.eval()
        order = list(range(len(pairs)))
        rng.shuffle(order)
        ep_dpo, ep_kl, ep_sft = [], [], []
        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0
        for idx_s, pi in enumerate(order, 1):
            row = pairs[pi]
            ce = enc_cache[row["key"]]
            static_enc = tuple(t.to(DEVICE) for t in ce["static_enc"])
            mask = ce["mask"].to(DEVICE)
            valid = ce["valid"].to(DEVICE)

            y_w = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row["winner_seq"]]], dtype=torch.long, device=DEVICE)
            y_l = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row["loser_seq"]]], dtype=torch.long, device=DEVICE)
            diff_mask = valid & (y_w != y_l)
            if not bool(diff_mask.any()):
                continue

            t_frac = 0.85 * float(torch.rand((), device=DEVICE, generator=gen).item())
            u = torch.rand(valid.shape, device=DEVICE, generator=gen)
            keep = valid & (~diff_mask) & (u < t_frac)
            masked = valid & (~keep)
            noisy = y_w.masked_fill(~keep, policy.mask_token)
            clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

            with torch.no_grad():
                ref_logits = ref_model.decode(ref_model.apply_vcb(static_enc), mask, noisy, clock)[:, :, :20].float()
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_prob = ref_logp.exp()

            pol_logits = policy.decode(policy.apply_vcb(static_enc), mask, noisy, clock)[:, :, :20].float()
            pol_logp = F.log_softmax(pol_logits, dim=-1)

            pol_w = pol_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            pol_l = pol_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            ref_w = ref_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            ref_l = ref_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]

            delta = ((pol_w - ref_w) - (pol_l - ref_l)).mean()
            w_margin = min(max(float(row["dG_gain"]) / 20.0, 0.5), 2.0)
            loss_dpo = w_margin * (-F.logsigmoid(beta * delta))
            loss_kl = (ref_prob[masked] * (ref_logp[masked] - pol_logp[masked])).sum(dim=-1).mean()
            loss_sft = general_sft_step(policy, general_pool, rng, gen) if (idx_s % 2 == 0) else None
            total = loss_dpo + kl_weight * loss_kl + (sft_replay_weight * loss_sft if loss_sft is not None else 0.0)
            (total / grad_accum).backward()
            accum_cnt += 1
            ep_dpo.append(float(loss_dpo.item()))
            ep_kl.append(float(loss_kl.item()))
            if loss_sft is not None:
                ep_sft.append(float(loss_sft.item()))
            if accum_cnt >= grad_accum or idx_s == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                updates += 1
        print(f"  [M2 Seq-A ep {ep}/{epochs} upd={updates}] dpo={np.mean(ep_dpo):.4f} kl={np.mean(ep_kl):.5f} sft={np.mean(ep_sft):.3f} ({time.monotonic()-t0:.1f}s)", flush=True)

    last_ckpt = M2_DIR / "last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, last_ckpt)
    base_sd = load_sd(BASE_CKPT)
    enc_unchanged = all(torch.equal(policy.state_dict()[k].cpu(), base_sd[k].cpu()) for k in base_sd if k.startswith("ligandmpnn."))
    assert enc_unchanged
    meta = {
        "method": "M2_SeqA_EvoRLv2_to_ConstrainedOrbQM",
        "init_ckpt": str(EVORL_V2_CKPT), "ref_ckpt": str(EVORL_V2_CKPT),
        "epochs": epochs, "updates": updates, "kl_weight": kl_weight, "sft_replay_weight": sft_replay_weight,
        "encoder_bitwise_unchanged": enc_unchanged, "sha256": sha256_file(last_ckpt),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (M2_DIR / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE M2 Seq-A: {last_ckpt} (enc_unchanged={enc_unchanged}, {meta['elapsed_s']}s)", flush=True)


def run_m1b_soup_v2():
    t0 = time.monotonic()
    M1B_DIR.mkdir(parents=True, exist_ok=True)
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE).eval()
    sd_base = load_sd(BASE_CKPT)
    sd_qm = load_sd(ORBQM_CKPT)
    sd_evo2 = load_sd(EVORL_V2_CKPT)

    candidates = [
        ("soupv2_a020", linear_soup(sd_qm, sd_evo2, 0.20)),
        ("soupv2_a035", linear_soup(sd_qm, sd_evo2, 0.35)),
        ("soupv2_a050", linear_soup(sd_qm, sd_evo2, 0.50)),
        ("tiesv2_65_35", ties_merge(sd_base, sd_qm, sd_evo2, 0.65, 0.35, 0.50)),
    ]
    sched82 = SCHEDULES[1][1]
    results = {}
    best_name, best_score, best_sd = None, -1e9, None
    for name, sd in candidates:
        model.load_state_dict(sd, strict=True)
        eb = eval_enzbench(model, sched82)
        comp = eb["enz81_pkt_mean"] + 0.5 * eb["late12_pkt_mean"] + 0.3 * eb["nonenz60_7fam_macro"]
        eb["composite_sel"] = round(comp, 3)
        results[name] = eb
        print(
            f"  [M1b {name:12s}] enz81={eb['enz81_pkt_med']}/{eb['enz81_pkt_mean']}% "
            f"late12={eb['late12_pkt_mean']}% nonenz={eb['nonenz60_7fam_macro']}% "
            f"metal={eb['by_modality_pkt_mean'].get('catalytic_metal')}% cov={eb['by_modality_pkt_mean'].get('covalent')}% | comp={comp:.2f}",
            flush=True,
        )
        torch.save(sd, M1B_DIR / f"{name}.pt")
        if comp > best_score:
            best_score, best_name, best_sd = comp, name, sd
    torch.save(best_sd, M1B_DIR / "m1b_soup_best.pt")
    (M1B_DIR / "m1b_soup_scan_8p2.json").write_text(
        json.dumps({"best": best_name, "candidates": results, "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"DONE M1b Soup-v2 Scan in {time.monotonic()-t0:.1f}s | best={best_name} (comp={best_score:.2f})", flush=True)


def main():
    train_m2_seqA()
    run_m1b_soup_v2()


if __name__ == "__main__":
    main()
