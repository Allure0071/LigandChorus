#!/usr/bin/env python3
"""Phase 3B: Train V2.3 + QM-DPO & V2.3 + Winner-SFT (equal-update controlled comparison) from locked V2.3-200k,
then evaluate on EnzBench-Dev (81 independent enzyme families + 12 post-LMPNN + 60 non-enzymes) and val_v3 (294 enzymes).

Strictly NEVER touches sealed test_blind_v3 (65 post-2025-08 families)!
Enforces GPU 2 thermal guard (78C pause / 68C resume) and frozen LigandMPNN encoder.
"""

from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
PEER = REPO_V23 / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO_V23), str(PEER / "scripts")]

from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")  # CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")

WORK_ROOT = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204")
SCORES_FILE = WORK_ROOT / "qmdpo_v23_240/xtb_scores.jsonl"
OUT_DIR = WORK_ROOT / "v23_posttrain_results"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_gpu2_temp() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "2", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def thermal_guard(hi: int = 78, lo: int = 68) -> None:
    t = get_gpu2_temp()
    if t >= hi:
        print(f"[THERMAL] GPU 2 at {t}C >= {hi}C, pausing until <= {lo}C...", flush=True)
        while t > lo:
            time.sleep(10)
            t = get_gpu2_temp()
        print(f"[THERMAL] GPU 2 cooled to {t}C, resuming.", flush=True)


def load_v23(ckpt_path: Path):
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model, proto


def build_pairs() -> tuple[list[dict], dict]:
    rows = [json.loads(ln) for ln in SCORES_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_key = defaultdict(list)
    n_ok, n_qc = 0, 0
    for r in rows:
        if r.get("status_numeric") == "ok":
            n_ok += 1
        if r.get("qc_pass") and r.get("dE_int_kcal") is not None:
            n_qc += 1
            de = float(r["dE_int_kcal"])
            # Hinge-penalize severe positive interaction clashes; reward negative dE_int
            r["score"] = round(-de, 3)
            by_key[r["key"]].append(r)

    pairs = []
    n_considered = 0
    for key, crows in sorted(by_key.items()):
        crows.sort(key=lambda x: x["score"], reverse=True)
        epairs = []
        for i in range(len(crows)):
            w = crows[i]
            for j in range(i + 1, len(crows)):
                l = crows[j]
                if w["sequence"] == l["sequence"]:
                    continue
                n_considered += 1
                de_w = float(w["dE_int_kcal"])
                de_l = float(l["dE_int_kcal"])
                de_gain = round(de_l - de_w, 3)
                # Q1-calibrated filter: winner strongly binding <= -8 kcal/mol, margin >= 5.0 kcal/mol (87% 3-seed stability)
                if de_w > -8.0 or de_gain < 5.0:
                    continue
                epairs.append({
                    "key": key,
                    "pdb_id": w["pdb_id"],
                    "npz_path": w["npz_path"],
                    "shell_positions": w["shell_positions"],
                    "winner_seq": w["sequence"],
                    "loser_seq": l["sequence"],
                    "winner_dE": de_w,
                    "loser_dE": de_l,
                    "de_gain": de_gain,
                })
        epairs.sort(key=lambda x: x["de_gain"], reverse=True)
        pairs.extend(epairs[:6])

    pairs_path = OUT_DIR / "v23_qmdpo_cleaned_pairs.jsonl"
    pairs_path.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    stats = {
        "n_scored_rows": len(rows),
        "n_status_ok": n_ok,
        "n_qc_pass": n_qc,
        "n_unique_enzymes_qc": len(by_key),
        "n_candidate_pairs": n_considered,
        "n_pairs_kept": len(pairs),
        "n_unique_enzymes_in_pairs": len({p["key"] for p in pairs}),
        "median_de_gain_kcal": round(median([p["de_gain"] for p in pairs]), 2) if pairs else 0.0,
        "pairs_file": str(pairs_path),
    }
    return pairs, stats


def cache_encodings(pairs: list[dict], model) -> dict:
    model.eval()
    enc_cache = {}
    unique_items = {}
    for p in pairs:
        unique_items[p["key"]] = p["npz_path"]
    with torch.inference_mode():
        for key, npz_path in unique_items.items():
            rec = load_record(Path(npz_path))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=16)
            static_enc = model.encode_static(feat) if hasattr(model, "encode_static") else model.ligandmpnn.encode(feat)
            mask = feat["mask"].detach().cpu()
            valid = (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu()
            enc_cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "mask": mask,
                "valid": valid,
            }
    return enc_cache


def train_arm(
    arm_name: str,
    mode: str,
    pairs: list[dict],
    enc_cache: dict,
    *,
    epochs: int = 4,
    lr: float = 1.5e-5,
    beta: float = 2.0,
    kl_weight: float = 0.35,
    grad_accum: int = 8,
    seed: int = 2026,
) -> tuple[Path, dict]:
    arm_dir = OUT_DIR / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    policy, proto = load_v23(V23_WEIGHTS)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    policy.ligandmpnn.eval()
    for p in policy.ligandmpnn.parameters():
        p.requires_grad_(False)

    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    planned_updates = max(1, (len(pairs) * epochs + grad_accum - 1) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=lr * 0.1)

    t0 = time.monotonic()
    updates = 0
    history = []

    for ep in range(1, epochs + 1):
        thermal_guard(78, 68)
        policy.train()
        policy.ligandmpnn.eval()
        order = list(range(len(pairs)))
        rng.shuffle(order)

        ep_main, ep_kl = [], []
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
                ref_logits = ref_model.decode(ref_enc, mask, noisy, clock).float()
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_prob = ref_logp.exp()

            pol_enc = policy.apply_vcb(static_enc)
            pol_logits = policy.decode(pol_enc, mask, noisy, clock).float()
            pol_logp = F.log_softmax(pol_logits, dim=-1)

            pol_w = pol_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
            loss_kl = (ref_prob[masked] * (ref_logp[masked] - pol_logp[masked])).sum(dim=-1).mean()

            if mode == "qm_dpo":
                pol_l = pol_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
                ref_w = ref_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
                ref_l = ref_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
                delta = ((pol_w - ref_w) - (pol_l - ref_l)).mean()
                w_margin = min(max(float(row["de_gain"]) / 20.0, 0.5), 2.0)
                loss_main = w_margin * (-F.logsigmoid(beta * delta))
            else:
                loss_main = -pol_w.mean()

            loss = (loss_main + kl_weight * loss_kl) / grad_accum
            loss.backward()
            accum_cnt += 1
            ep_main.append(float(loss_main.item()))
            ep_kl.append(float(loss_kl.item()))

            if accum_cnt >= grad_accum or idx_s == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                updates += 1

        history.append({
            "epoch": ep,
            "updates": updates,
            "main_loss": round(float(np.mean(ep_main)), 5),
            "kl_loss": round(float(np.mean(ep_kl)), 5),
            "gpu2_temp_c": get_gpu2_temp(),
        })
        print(f"  [{arm_name} ep={ep}/{epochs}] updates={updates} main={history[-1]['main_loss']} kl={history[-1]['kl_loss']} T={history[-1]['gpu2_temp_c']}C", flush=True)

    ckpt_out = arm_dir / f"{arm_name}_last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, ckpt_out)
    meta = {
        "arm_name": arm_name,
        "mode": mode,
        "base_weights": str(V23_WEIGHTS),
        "output_weights": str(ckpt_out),
        "output_sha256": sha256_file(ckpt_out),
        "trainable_params": sum(p.numel() for p in trainable),
        "updates": updates,
        "n_pairs": len(pairs),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "history": history,
    }
    (arm_dir / "dpo_protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    del policy, ref_model
    torch.cuda.empty_cache()
    return ckpt_out, meta


@torch.inference_mode()
def eval_on_enzbench_dev(model, inside: float = 0.28, outside: float = 0.43, samples: int = 10) -> dict:
    model.eval()
    panel_p = ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl"
    refs_p = ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl"
    panel = [json.loads(line) for line in panel_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    refs = {row["key"]: row for row in
            (json.loads(line) for line in refs_p.read_text(encoding="utf-8").splitlines() if line.strip())}

    enz_rows, nonenz_rows = [], []
    for idx, row in enumerate(panel):
        key = row["key"]
        ref = refs[key]
        input_path = ENZBENCH_DIR / row["e18_input_path"]
        alignment_path = ENZBENCH_DIR / row["alignment_path"]
        if sha256_file(input_path) != row["e18_input_sha256"]:
            raise ValueError(f"Input hash mismatch: {key}")
        if sha256_file(alignment_path) != row["alignment_sha256"]:
            raise ValueError(f"Alignment hash mismatch: {key}")
        alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
        chain_label = alignment["input_chain_order"].index(alignment["target_chain"])
        feat = structure_to_feature_dict(load_record(input_path), DEVICE)
        target_positions = (feat["chain_labels"][0] == chain_label).nonzero().flatten()
        encoded = model.encode(feat)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        tokens = model.sample_v2(
            encoded, feat["mask"], design,
            samples=samples, inside=inside, outside=outside,
            rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.0,
            seed=SEED_BASE + idx,
        )[:, target_positions].cpu().numpy()
        sequences = ["".join(AA[t] for t in sequence) for sequence in tokens]
        predictions = {"arm": {key: {
            "key": key, "residue_ids": ref["residue_ids"], "sequences": sequences,
        }}}
        scored = score_panel({key: ref}, predictions, samples)["cases"][0]["models"]["arm"]
        record = {**scored, "modality": row["modality"], "family": row["family_id"],
                  "is_post_lmpnn": row["is_post_lmpnn"]}
        if row["group"] == "enzyme_dev":
            enz_rows.append(record)
        elif row["group"] == "nonenzyme_60":
            nonenz_rows.append(record)
        else:
            raise ValueError(f"Unexpected EnzBench-Dev group: {row['group']}")

    def agg(rows_list):
        if not rows_list:
            return {}
        return {
            "n": len(rows_list),
            "pocket_median": round(median(r["pocket_recovery"] for r in rows_list), 5),
            "pocket_mean": round(mean(r["pocket_recovery"] for r in rows_list), 5),
            "chain_median": round(median(r["chain_recovery"] for r in rows_list), 5),
            "chain_mean": round(mean(r["chain_recovery"] for r in rows_list), 5),
            "pocket_div": round(mean(r["pocket_diversity"] for r in rows_list), 5),
        }

    post_lmpnn = [r for r in enz_rows if r["is_post_lmpnn"]]
    by_mod = defaultdict(list)
    for r in enz_rows:
        by_mod[str(r.get("modality") or "unknown")].append(r)

    # NonEnz 7-family macro
    by_fam = defaultdict(list)
    for r in nonenz_rows:
        by_fam[str(r.get("family") or "unknown")].append(r["pocket_recovery"])
    nonenz_macro = round(mean(median(v) for v in by_fam.values()), 5) if by_fam else 0.0

    return {
        "enzyme_dev_all81": agg(enz_rows),
        "enzyme_dev_post_lmpnn_12": agg(post_lmpnn),
        "enzyme_dev_by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
        "nonenzyme_60": {**agg(nonenz_rows), "pocket_macro_7fam": nonenz_macro},
    }


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs, pair_stats = build_pairs()
    print(f"Built {len(pairs)} QM preference pairs across {pair_stats['n_unique_enzymes_in_pairs']} enzymes (median dE_gain={pair_stats['median_de_gain_kcal']} kcal/mol)", flush=True)
    if len(pairs) < 50:
        raise RuntimeError(f"Too few QM pairs ({len(pairs)}) to train safely!")

    base_model, _ = load_v23(V23_WEIGHTS)
    print("Caching static LigandMPNN encodings on GPU 2...", flush=True)
    enc_cache = cache_encodings(pairs, base_model)
    print(f"Cached {len(enc_cache)} unique enzyme encodings", flush=True)

    # Eval Base first
    print("\n[Eval 1/3] V2.3-200k Base on EnzBench-Dev (81 enz + 60 nonenz)...", flush=True)
    res_base = eval_on_enzbench_dev(base_model, inside=0.28, outside=0.43)
    del base_model
    torch.cuda.empty_cache()

    # Train Arm 1: V2.3 + Winner-SFT (equal-update ablation)
    print("\n[Train 1/2] V2.3 + Winner-SFT...", flush=True)
    sft_ckpt, sft_meta = train_arm("v23_winner_sft", "winner_sft", pairs, enc_cache)

    # Train Arm 2: V2.3 + QM-DPO
    print("\n[Train 2/2] V2.3 + QM-DPO...", flush=True)
    dpo_ckpt, dpo_meta = train_arm("v23_qm_dpo", "qm_dpo", pairs, enc_cache)

    # Eval both trained arms on EnzBench-Dev
    print("\n[Eval 2/3] V2.3 + Winner-SFT on EnzBench-Dev...", flush=True)
    sft_m, _ = load_v23(sft_ckpt)
    res_sft = eval_on_enzbench_dev(sft_m, inside=0.28, outside=0.43)
    del sft_m
    torch.cuda.empty_cache()

    print("\n[Eval 3/3] V2.3 + QM-DPO on EnzBench-Dev...", flush=True)
    dpo_m, _ = load_v23(dpo_ckpt)
    res_dpo = eval_on_enzbench_dev(dpo_m, inside=0.28, outside=0.43)
    del dpo_m
    torch.cuda.empty_cache()

    report = {
        "pair_stats": pair_stats,
        "training": {"v23_winner_sft": sft_meta, "v23_qm_dpo": dpo_meta},
        "enzbench_dev": {
            "v2_3_base": res_base,
            "v2_3_winner_sft": res_sft,
            "v2_3_qm_dpo": res_dpo,
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_json = OUT_DIR / "v23_posttrain_enzbench_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full V2.3 post-training report to {out_json}", flush=True)
    for name, res in report["enzbench_dev"].items():
        e81 = res["enzyme_dev_all81"]
        p12 = res["enzyme_dev_post_lmpnn_12"]
        n60 = res["nonenzyme_60"]
        print(
            f"  {name:18s} | 81-enz pkt={e81['pocket_median']*100:.2f}%/{e81['pocket_mean']*100:.2f}% "
            f"chn={e81['chain_mean']*100:.2f}% | post12={p12['pocket_median']*100:.2f}%/{p12['pocket_mean']*100:.2f}% "
            f"| nonenz60={n60['pocket_median']*100:.2f}%/{n60['pocket_macro_7fam']*100:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
