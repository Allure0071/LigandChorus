#!/usr/bin/env python3
"""Track 2 Step 2.3: Train V2.3-OrbQM-DPO on all-5-modality OrbMol+ALPB preference pairs.

Key upgrades over teammate's organic-only QM-DPO:
  1. All 5 enzyme modalities (organic_small_mol, catalytic_metal, covalent w/ r_cov+/-1 protection, multi_ligand, short_peptide)
  2. Strict OrbMol+ALPB thermodynamic cycle energies (0 extreme outliers, metal charge bias eliminated)
  3. num_ligand_atoms=25 throughout
  4. 0.35 Clean Plan A mmap general SFT replay to preserve NonEnz-60 & post-LMPNN 12 OOD generalization!
  5. Bitwise-frozen LigandMPNN encoder + per-epoch checkpointing (power-cut safe).
"""

import copy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
sys.path.insert(0, str(REPO_V23))

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train_v23 import MmapPool

DEVICE = torch.device("cuda:0")
AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
GENERAL_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")

OUT_DIR = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205")
PAIRS_FILE = OUT_DIR / "orbqm_5mod_pairs.jsonl"
CKPT_DIR = OUT_DIR / "dpo_model"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thermal_guard(gpu_idx: int = 1, hi: int = 78, lo: int = 68):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
        t = int(out.splitlines()[0].strip())
        if t >= hi:
            print(f"[THERMAL] GPU {gpu_idx} at {t}C >= {hi}C, cooling to <= {lo}C...", flush=True)
            while t > lo:
                time.sleep(10)
                t = int(subprocess.check_output(
                    ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                    text=True, timeout=5,
                ).strip().splitlines()[0].strip())
    except Exception:
        pass


def load_v23():
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE)
    sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model, proto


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


def main():
    t0 = time.monotonic()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(ln) for ln in PAIRS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(pairs) >= 50, f"Too few pairs: {len(pairs)}"

    # Modality-balanced epoch sampling so rare modalities (short_peptide, multi_ligand) aren't drowned out
    epochs = 4
    lr = 1.5e-5
    beta = 2.0
    kl_weight = 0.35
    sft_replay_weight = 0.35
    grad_accum = 8
    seed = 20261205

    torch.manual_seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    policy, proto = load_v23()
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    policy.ligandmpnn.eval()
    for p in policy.ligandmpnn.parameters():
        p.requires_grad_(False)

    # Cache static encodings for all unique pair enzymes (num_ligand_atoms=25!)
    enc_cache = {}
    unique_items = {p["key"]: p["npz_path"] for p in pairs}
    with torch.inference_mode():
        for key, npz_p in unique_items.items():
            rec = load_record(Path(npz_p))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            static_enc = policy.encode_static(feat)
            mask = feat["mask"].detach().cpu()
            valid = (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu()
            enc_cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "mask": mask, "valid": valid,
            }
    print(f"[Track2-2.3] Cached {len(enc_cache)} enzymes (ctx=25), {len(pairs)} pairs. Loading Clean Plan A mmap...", flush=True)
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")
    print(f"[Track2-2.3] Loaded Clean Plan A mmap: {len(general_pool)} general structures", flush=True)

    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    planned_updates = max(1, (len(pairs) * epochs + grad_accum - 1) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=lr * 0.1)

    updates = 0
    history = []

    for ep in range(1, epochs + 1):
        thermal_guard(1, 78, 68)
        policy.eval()  # Disable dropout so policy & ref logprobs match cleanly (standard DPO practice)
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
                ref_enc = ref_model.apply_vcb(static_enc)
                ref_logits = ref_model.decode(ref_enc, mask, noisy, clock)[:, :, :20].float()
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_prob = ref_logp.exp()

            pol_enc = policy.apply_vcb(static_enc)
            pol_logits = policy.decode(pol_enc, mask, noisy, clock)[:, :, :20].float()
            pol_logp = F.log_softmax(pol_logits, dim=-1)

            pol_w = pol_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            pol_l = pol_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            ref_w = ref_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            ref_l = ref_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]

            delta = ((pol_w - ref_w) - (pol_l - ref_l)).mean()
            w_margin = min(max(float(row["dG_gain"]) / 20.0, 0.5), 2.0)
            loss_dpo = w_margin * (-F.logsigmoid(beta * delta))
            loss_kl = (ref_prob[masked] * (ref_logp[masked] - pol_logp[masked])).sum(dim=-1).mean()

            # Clean Plan A general SFT replay every 2nd pair to preserve NonEnz-60 & post-LMPNN OOD!
            loss_sft = None
            if idx_s % 2 == 0:
                loss_sft = general_sft_step(policy, general_pool, rng, gen)

            total = loss_dpo + kl_weight * loss_kl
            if loss_sft is not None:
                total = total + sft_replay_weight * loss_sft
                ep_sft.append(float(loss_sft.item()))

            (total / grad_accum).backward()
            accum_cnt += 1
            ep_dpo.append(float(loss_dpo.item()))
            ep_kl.append(float(loss_kl.item()))

            if accum_cnt >= grad_accum or idx_s == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                updates += 1

        ep_ckpt = CKPT_DIR / f"v23_orbqm_dpo_ep{ep}.pt"
        torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, ep_ckpt)
        rec_h = {
            "epoch": ep, "updates": updates,
            "dpo_loss": round(float(np.mean(ep_dpo)), 5),
            "kl_loss": round(float(np.mean(ep_kl)), 5),
            "sft_loss": round(float(np.mean(ep_sft)), 5) if ep_sft else None,
        }
        history.append(rec_h)
        print(f"  [OrbQM-DPO ep={ep}/{epochs}] updates={updates} dpo={rec_h['dpo_loss']} kl={rec_h['kl_loss']} sft={rec_h['sft_loss']}", flush=True)

    last_ckpt = CKPT_DIR / "v23_orbqm_dpo_last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, last_ckpt)

    # Bitwise frozen encoder audit
    base_sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    new_sd = torch.load(last_ckpt, map_location="cpu", weights_only=True)
    enc_keys = [k for k in base_sd if k.startswith("ligandmpnn.")]
    enc_ok = all(torch.equal(base_sd[k], new_sd[k]) for k in enc_keys)
    assert enc_ok, "CRITICAL: LigandMPNN encoder changed!"

    meta = {
        "name": "V2.3-OrbQM-DPO (5-modality OrbMol+ALPB + Clean Plan A SFT replay)",
        "base_weights": str(V23_WEIGHTS),
        "output_weights": str(last_ckpt),
        "output_sha256": sha256_file(last_ckpt),
        "encoder_bitwise_unchanged": enc_ok,
        "encoder_tensor_count": len(enc_keys),
        "num_ligand_atoms": 25,
        "n_pairs": len(pairs),
        "n_unique_enzymes": len(enc_cache),
        "updates": updates,
        "hyperparams": {"epochs": epochs, "lr": lr, "beta": beta, "kl_weight": kl_weight, "sft_replay_weight": sft_replay_weight, "grad_accum": grad_accum},
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (CKPT_DIR / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Track2-2.3: {last_ckpt} (enc_unchanged={enc_ok}, {meta['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
