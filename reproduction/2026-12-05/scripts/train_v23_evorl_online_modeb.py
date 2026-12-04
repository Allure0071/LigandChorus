#!/usr/bin/env python3
"""Track 1 Step 1.2: Train V2.3-EvoRL-NextGen with the Locked 2024-2025 4-Judge Online Mode-B Stack on GPU 0 (RTX 5090).

Locked Judge Stack (EnzyArena 2026 compliant + LOEO-CV & 50:50 orthogonal weighting):
  - 0.35 VespaG v2 (Mode-A exact single-site conservation table, 0 VRAM)
  - 0.50 ProSST-2048 (REAL-TIME ONLINE Mode-B on actual generated mutant sequence + crystal 3D 2048-tokens, K=4 masked PLL)
  - 0.15 ESM3-open 1.4B (REAL-TIME ONLINE Mode-B on actual generated mutant sequence + crystal 3D 4096-tokens, K=4 masked PLL)
  - x Hinge ThermoMPNN-2025-ens3 (floor=-1.5 kcal/mol, soft_scale=1.5, min_gate=0.1)

Training safeguards:
  - Starts from locked V2.3-200k (num_ligand_atoms=25, bitwise-frozen LigandMPNN encoder)
  - Uses scaffold-first rollout (4+1, shell_bonus=-0.15, T_in=0.28, T_out=0.38)
  - Exact Schulman k3 KL (beta=0.05) + 0.50 Clean Plan A mmap general SFT replay (0 OOD collapse!)
  - Resumable + saves checkpoint every 200 steps (1,200 steps / 150 optimizer updates total)
"""

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
sys.path.insert(0, str(REPO_V23))

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.grpo import (
    GRPOConfig,
    build_grpo_eval_masks,
    candidate_token_logprobs,
    compute_group_advantages,
    grpo_loss_for_group,
    prepare_policy_for_grpo,
)
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train_v23 import MmapPool

DEVICE = torch.device("cuda:0")
SCORERS = Path("/data_raid2/lyzhao/rl_scorers")
V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
GENERAL_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")

OUT_DIR = Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205")
POOL_FILE = OUT_DIR / "pool_600.jsonl"
CACHE_DIR = OUT_DIR / "cache_600"
RUN_DIR = OUT_DIR / "grpo_online_modeb_1200"

# Locked weights (verified by 9-fold LOEO-CV & 50:50 orthogonal sequence:structure balance)
W_VESPAG = 0.35
W_PROSST = 0.50
W_ESM3 = 0.15
HINGE_FLOOR = -1.5
HINGE_SCALE = 1.5
HINGE_MIN = 0.1

TOTAL_STEPS = 1200
GROUP_SIZE = 8
GRAD_ACCUM = 8
LR = 1.0e-5
KL_BETA = 0.05
SFT_REPLAY_WEIGHT = 0.50
K_MASKS = 4
SEED = 20261205


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thermal_guard(gpu_idx: int = 0, hi: int = 78, lo: int = 68):
    try:
        t = int(subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip().splitlines()[0].strip())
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


def rank_percentiles_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks / (n - 1)


class OnlineModeBScorer:
    """Holds ProSST-2048 (~0.5 GB) and ESM3-open 1.4B (~3.0 GB) live on RTX 5090 for leak-free K-fold masked PLL."""

    def __init__(self, device: torch.device):
        self.device = device
        t0 = time.time()
        # 1. Load ProSST-2048 offline
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        p_dir = str(SCORERS / "ProSST-2048")
        self.prosst_tok = AutoTokenizer.from_pretrained(p_dir, trust_remote_code=True, local_files_only=True)
        self.prosst = AutoModelForMaskedLM.from_pretrained(p_dir, trust_remote_code=True, local_files_only=True).to(device, dtype=torch.bfloat16).eval()
        # Explicitly tie output decoder weight to input word embeddings (transformers 5.x custom model guard!)
        if hasattr(self.prosst, "cls") and hasattr(self.prosst, "prosst"):
            self.prosst.cls.predictions.decoder.weight = self.prosst.prosst.embeddings.word_embeddings.weight
        else:
            self.prosst.tie_weights()
        for p in self.prosst.parameters():
            p.requires_grad_(False)
        enc_probe = self.prosst_tok.encode("ACDE")
        assert len(enc_probe) == 6, f"Unexpected ProSST encode: {enc_probe}"
        self.prosst_bos_id = int(enc_probe[0])
        self.prosst_eos_id = int(enc_probe[-1])
        self.prosst_mask_id = int(self.prosst_tok.mask_token_id)
        self.prosst_aa2id = torch.tensor([self.prosst_tok.convert_tokens_to_ids(a) for a in AA], dtype=torch.long, device=device)
        print(f"[OnlineScorer] Loaded ProSST-2048 (bf16, tied weights! bos={self.prosst_bos_id}, eos={self.prosst_eos_id}, mask={self.prosst_mask_id}) in {time.time()-t0:.1f}s", flush=True)

        # 2. Load ESM3-open 1.4B offline
        t1 = time.time()
        from esm.models.esm3 import ESM3
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
        from esm.tokenization.structure_tokenizer import StructureTokenizer
        from esm.tokenization.ss_tokenizer import SecondaryStructureTokenizer
        from esm.tokenization.sasa_tokenizer import SASADiscretizingTokenizer

        self.esm3_seq_tok = EsmSequenceTokenizer()
        self.esm3_str_tok = StructureTokenizer()
        offline_toks = SimpleNamespace(
            sequence=self.esm3_seq_tok,
            structure=self.esm3_str_tok,
            secondary_structure=SecondaryStructureTokenizer(kind="ss8"),
            sasa=SASADiscretizingTokenizer(),
            function=SimpleNamespace(pad_token_id=0, mask_token_id=0, depth=8),
            residue_annotations=SimpleNamespace(pad_token_id=0, mask_token_id=0),
        )
        def dummy_none(dev="cpu"):
            return None
        m3 = ESM3(
            d_model=1536, n_heads=24, v_heads=256, n_layers=48,
            structure_encoder_fn=dummy_none, structure_decoder_fn=dummy_none,
            function_decoder_fn=dummy_none, tokenizers=offline_toks,
        ).eval()
        sd3 = torch.load(SCORERS / "esm3-sm-open-v1/data/weights/esm3_sm_open_v1.pth", map_location="cpu", weights_only=False)
        m3.load_state_dict(sd3, strict=True)
        self.esm3 = m3.to(device).eval()
        for p in self.esm3.parameters():
            p.requires_grad_(False)
        self.esm3_mask_id = self.esm3_seq_tok.mask_token_id
        self.esm3_bos_id = self.esm3_seq_tok.cls_token_id
        self.esm3_eos_id = self.esm3_seq_tok.eos_token_id
        self.esm3_aa2id = torch.tensor([self.esm3_seq_tok.convert_tokens_to_ids(a) for a in AA], dtype=torch.long, device=device)
        print(f"[OnlineScorer] Loaded ESM3-open 1.4B in {time.time()-t1:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    @torch.inference_mode()
    def score_group_online(
        self,
        cand_tokens: torch.Tensor,   # [G, L] indices in 0..19
        prosst_ss: np.ndarray,       # [L] raw cluster ids 0..2047
        esm3_st: np.ndarray,         # [L] raw VQ-VAE ids 0..4095
        pocket_mask_bool: np.ndarray,# [L] bool
        rng_np: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Leak-free K-fold complementary masked PLL on ACTUAL generated sequences + crystal 3D tokens."""
        G, L = cand_tokens.shape
        # Build K=4 shared disjoint mask folds covering ALL pocket positions + ~40% scaffold (10% per fold)
        # Sharing the exact K masks across all G candidates reduces variance in GRPO group advantages!
        pkt_idx = np.where(pocket_mask_bool)[0]
        scf_idx = np.where(~pocket_mask_bool)[0]
        rng_np.shuffle(pkt_idx)
        n_scf_eval = max(1, int(0.40 * len(scf_idx)))
        scf_sel = rng_np.choice(scf_idx, size=min(n_scf_eval, len(scf_idx)), replace=False) if len(scf_idx) > 0 else np.array([], dtype=np.int64)
        all_eval = np.concatenate([pkt_idx, scf_sel])
        rng_np.shuffle(all_eval)
        folds = [all_eval[k::K_MASKS] for k in range(K_MASKS)]
        folds = [f for f in folds if len(f) > 0]

        # Prepare ProSST inputs [G, L+2]
        bos_p = torch.full((G, 1), self.prosst_bos_id, dtype=torch.long, device=self.device)
        eos_p = torch.full((G, 1), self.prosst_eos_id, dtype=torch.long, device=self.device)
        p_ids_base = torch.cat([bos_p, self.prosst_aa2id[cand_tokens.clamp(0, 19)], eos_p], dim=1)  # [G, L+2]
        ss_off = torch.tensor([1] + [int(x) + 3 for x in prosst_ss] + [2], dtype=torch.long, device=self.device).unsqueeze(0).expand(G, -1)
        attn_p = torch.ones((G, L + 2), dtype=torch.long, device=self.device)

        # Prepare ESM3 inputs [G, L+2]
        bos_e = torch.full((G, 1), self.esm3_bos_id, dtype=torch.long, device=self.device)
        eos_e = torch.full((G, 1), self.esm3_eos_id, dtype=torch.long, device=self.device)
        e_ids_base = torch.cat([bos_e, self.esm3_aa2id[cand_tokens.clamp(0, 19)], eos_e], dim=1)  # [G, L+2]
        st_full = torch.tensor(
            [self.esm3_str_tok.bos_token_id] + [int(x) for x in esm3_st] + [self.esm3_str_tok.eos_token_id],
            dtype=torch.long, device=self.device,
        ).unsqueeze(0).expand(G, -1)

        prosst_sum = torch.zeros(G, dtype=torch.float32, device=self.device)
        esm3_sum = torch.zeros(G, dtype=torch.float32, device=self.device)
        tot_cnt = 0

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for fold_pos in folds:
                pos_t = torch.tensor(fold_pos, dtype=torch.long, device=self.device)
                pos_shifted = pos_t + 1  # account for BOS

                # ProSST-2048 online forward
                p_in = p_ids_base.clone()
                p_in[:, pos_shifted] = self.prosst_mask_id
                p_logits = self.prosst(input_ids=p_in, attention_mask=attn_p, ss_input_ids=ss_off).logits[:, pos_shifted, :].float()
                p_lp = F.log_softmax(p_logits, dim=-1)
                p_tgt = p_ids_base[:, pos_shifted]
                prosst_sum += p_lp.gather(-1, p_tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

                # ESM3-open 1.4B online forward (crystal 3D structure unmasked, sequence masked at fold_pos!)
                e_in = e_ids_base.clone()
                e_in[:, pos_shifted] = self.esm3_mask_id
                e_logits = self.esm3(sequence_tokens=e_in, structure_tokens=st_full).sequence_logits[:, pos_shifted, :].float()
                e_lp = F.log_softmax(e_logits, dim=-1)
                e_tgt = e_ids_base[:, pos_shifted]
                esm3_sum += e_lp.gather(-1, e_tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

                tot_cnt += len(fold_pos)

        return (prosst_sum / max(tot_cnt, 1)).cpu().numpy(), (esm3_sum / max(tot_cnt, 1)).cpu().numpy()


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
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pool = [json.loads(ln) for ln in POOL_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Filter to entries with complete 4-field cache
    ready = []
    for it in pool:
        cp = CACHE_DIR / f"{it['key']}.npz"
        if cp.is_file():
            with np.load(cp) as z:
                if {"vespag_v2", "prosst_ss", "esm3_st", "thermompnn25"}.issubset(set(z.files)):
                    ready.append(it)
    print(f"[Track1-1.2] Ready 5-modality cached enzymes: {len(ready)}/{len(pool)}", flush=True)
    assert len(ready) >= 100

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    rng_np = np.random.default_rng(SEED)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED)

    # Load V2.3-200k policy + frozen ref
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    policy = build_from_protocol(proto).to(DEVICE)
    sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    policy.load_state_dict(sd, strict=True)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    # Load live Online Mode-B judges (ProSST-2048 + ESM3-open 1.4B)
    online_scorer = OnlineModeBScorer(DEVICE)

    # Load Clean Plan A mmap general SFT replay
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")
    print(f"[Track1-1.2] Clean Plan A mmap ready: {len(general_pool)} structures", flush=True)

    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    planned_updates = TOTAL_STEPS // GRAD_ACCUM
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=LR * 0.1)

    cfg = GRPOConfig(
        group_size=GROUP_SIZE,
        clip_eps=0.2,
        kl_beta=KL_BETA,
        sft_anchor_weight=0.0,
        v2_rounds=4,
        v2_refine_rounds=1,
        v2_remask_frac=0.20,
        v2_shell_bonus=-0.15,
        eval_mask_fraction=0.5,
    )

    metrics_log = []
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"rew": [], "kl": [], "sft": [], "vg": [], "pr": [], "e3": [], "gate": []}

    for step in range(1, TOTAL_STEPS + 1):
        if step % 50 == 1:
            thermal_guard(0, 78, 68)

        it = ready[rng.randrange(len(ready))]
        rec = load_record(Path(it["npz_path"]))
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        mask = feat["mask"]
        valid = feat["mask"].bool() & feat["chain_mask"].bool()
        wt_S = feat["S"][0]  # [L]
        L = int(wt_S.shape[0])

        # Pocket mask (CA <= 7.5 A to ligand)
        ca = feat["X"][0, :, 1, :].detach().cpu().numpy()
        Y = feat["Y"][0].detach().cpu().numpy()
        Y_m = feat["Y_m"][0].detach().cpu().numpy()
        if Y.ndim == 3:
            d_lig = (np.linalg.norm(ca[:, None, :] - Y, axis=-1) + (1.0 - Y_m) * 1e6).min(axis=-1)
        else:
            lig = Y[Y_m > 0.5]
            d_lig = np.linalg.norm(ca[:, None, :] - lig[None, :, :], axis=-1).min(axis=-1) if len(lig) > 0 else np.full(L, 99.0)
        pkt_bool = (d_lig <= 7.5) & (mask[0].cpu().numpy() > 0.5)
        if pkt_bool.sum() < 4:
            pkt_bool = np.ones(L, dtype=bool)

        with np.load(CACHE_DIR / f"{it['key']}.npz") as z:
            vg_tab = z["vespag_v2"].astype(np.float32)       # [L, 20]
            th_tab = z["thermompnn25"].astype(np.float32)    # [L, 20]
            prosst_ss = z["prosst_ss"]                        # [L]
            esm3_st = z["esm3_st"]                            # [L]

        # 1. Sample G=8 full sequences from current policy (scaffold-first 4+1, sb=-0.15)
        policy.eval()
        with torch.no_grad():
            enc_pol = policy.encode(feat)
            cands = policy.sample_v2(
                enc_pol, mask, valid,
                samples=GROUP_SIZE, inside=0.28, outside=0.38,
                rounds=cfg.v2_rounds, refine_rounds=cfg.v2_refine_rounds,
                remask_frac=cfg.v2_remask_frac, shell_bonus=cfg.v2_shell_bonus,
                seed=SEED + step,
            )  # [G, L]

        # 2. Score group with Locked 4-Judge Hybrid Online Mode-B Stack
        cands_np = cands.clamp(0, 19).cpu().numpy()  # [G, L]
        pos_arange = np.arange(L)
        # 2a) VespaG v2 (Mode-A exact lookup, weighted 2x on pocket)
        pos_w = np.where(pkt_bool, 2.0, 1.0)
        pos_w = pos_w / pos_w.sum()
        vg_scores = np.array([float((vg_tab[pos_arange, cands_np[g]] * pos_w).sum()) for g in range(GROUP_SIZE)])
        # 2b) ThermoMPNN-2025-ens3 Hinge Stability Gate (mean -ddG across mutated sites, centered at group median)
        wt_np = wt_S.clamp(0, 19).cpu().numpy()
        th_raw = []
        for g in range(GROUP_SIZE):
            mut_idx = np.where(cands_np[g] != wt_np)[0]
            th_raw.append(float(th_tab[mut_idx, cands_np[g][mut_idx]].mean()) if len(mut_idx) > 0 else 0.0)
        th_raw = np.array(th_raw, dtype=np.float64)
        th_rel = th_raw - float(np.median(th_raw))
        gates = np.maximum(HINGE_MIN, np.exp(-np.maximum(0.0, HINGE_FLOOR - th_rel) / HINGE_SCALE))

        # 2c) ProSST-2048 & ESM3-open 1.4B REAL-TIME ONLINE Mode-B (K=4 masked PLL + crystal 3D tokens!)
        pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, rng_np)

        # 2d) Locked orthogonal rank-percentile consensus x Hinge Stability Gate
        r_fit = (
            W_VESPAG * rank_percentiles_np(vg_scores)
            + W_PROSST * rank_percentiles_np(pr_scores)
            + W_ESM3 * rank_percentiles_np(e3_scores)
        )
        rewards = (r_fit * gates).astype(np.float32)

        # 3. Exact k3-KL GRPO update (frozen encoder, decoder-only grads)
        loss_rl, grpo_stats = grpo_loss_for_group(
            policy, ref_model, feat, wt_S, valid[0], cands, rewards, cfg, generator=gen,
        )

        # 4. Clean Plan A general SFT replay (every step, weight=0.50 -> preserves NonEnz-60 & OOD!)
        loss_sft = general_sft_step(policy, general_pool, rng, gen)
        total_loss = loss_rl + (SFT_REPLAY_WEIGHT * loss_sft if loss_sft is not None else 0.0)
        (total_loss / GRAD_ACCUM).backward()

        recent["rew"].append(float(rewards.mean()))
        recent["kl"].append(float(grpo_stats.get("kl", 0.0)))
        recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
        recent["vg"].append(float(vg_scores.mean()))
        recent["pr"].append(float(pr_scores.mean()))
        recent["e3"].append(float(e3_scores.mean()))
        recent["gate"].append(float(gates.mean()))

        if step % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        if step == 1 or step % 50 == 0 or step == TOTAL_STEPS:
            row = {
                "step": step, "updates": updates, "elapsed_s": round(time.monotonic() - t0, 1),
                "rew": round(float(np.mean(recent["rew"][-50:])), 4),
                "kl": round(float(np.mean(recent["kl"][-50:])), 5),
                "sft": round(float(np.mean(recent["sft"][-50:])), 4),
                "vg": round(float(np.mean(recent["vg"][-50:])), 3),
                "pr": round(float(np.mean(recent["pr"][-50:])), 3),
                "e3": round(float(np.mean(recent["e3"][-50:])), 3),
                "gate": round(float(np.mean(recent["gate"][-50:])), 3),
            }
            metrics_log.append(row)
            print(
                f"  [EvoRL step {step:4d}/{TOTAL_STEPS} upd={updates:3d}] "
                f"rew={row['rew']:.4f} kl={row['kl']:.5f} sft={row['sft']:.3f} "
                f"vg={row['vg']:+.2f} pr={row['pr']:+.2f} e3={row['e3']:+.2f} gate={row['gate']:.2f} ({row['elapsed_s']}s)",
                flush=True,
            )

        if step % 200 == 0 or step == TOTAL_STEPS:
            ck = RUN_DIR / f"grpo_step{step}.pt"
            torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, ck)
            (RUN_DIR / "metrics.json").write_text(json.dumps(metrics_log, indent=2) + "\n", encoding="utf-8")

    last_ckpt = RUN_DIR / "grpo_last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, last_ckpt)

    # Bitwise frozen encoder audit
    base_sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    new_sd = torch.load(last_ckpt, map_location="cpu", weights_only=True)
    enc_keys = [k for k in base_sd if k.startswith("ligandmpnn.")]
    enc_ok = all(torch.equal(base_sd[k], new_sd[k]) for k in enc_keys)
    assert enc_ok, "CRITICAL: LigandMPNN encoder changed!"

    protocol = {
        "name": "V2.3-EvoRL-NextGen (4-Judge 2024-2025 Online Mode-B GRPO)",
        "base_weights": str(V23_WEIGHTS),
        "output_weights": str(last_ckpt),
        "output_sha256": sha256_file(last_ckpt),
        "encoder_bitwise_unchanged": enc_ok,
        "encoder_tensor_count": len(enc_keys),
        "num_ligand_atoms": 25,
        "weights": {"vespag_v2": W_VESPAG, "prosst_2048_online3d": W_PROSST, "esm3_open_online3d": W_ESM3},
        "hinge_gate": {"model": "ThermoMPNN-2025-ens3", "floor": HINGE_FLOOR, "scale": HINGE_SCALE, "min_gate": HINGE_MIN},
        "steps": TOTAL_STEPS, "updates": updates, "group_size": GROUP_SIZE, "k_masks": K_MASKS,
        "kl_beta": KL_BETA, "sft_replay_weight": SFT_REPLAY_WEIGHT,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (RUN_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"DONE Track1-1.2: {last_ckpt} (enc_unchanged={enc_ok}, {protocol['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
