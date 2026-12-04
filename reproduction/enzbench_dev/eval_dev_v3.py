#!/usr/bin/env python3
"""Evaluate LigandChorus checkpoints and Official LigandMPNN (AR) on EnzBench-Dev (test_dev_v3).

Evaluates all models on identical blinded inputs (`e18_input.npz`), identical residue alignments,
identical sample budget (`samples=10`), identical per-case seeds (`SEED_BASE + idx`), and
CUDA-synchronized RTX 5090 timings.

Reports:
  - enzyme_dev (81 independent 30% families): overall median/mean, 5-modality breakdown,
    EC 1-7 breakdown, 12-family post-LMPNN (>2022-12-16) slice, and pairwise win/loss vs V2.2 & AR.
  - nonenzyme_60 (60 structures / 7 families): median + macro-family average + sanity cross-check
    against archived test140 official LigandMPNN `run.py` scores.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
PEER = REPO / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from calibrate import digest
from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus._vendor.model_utils import ProteinMPNN
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.v2_model import build_v2_model
from reproduction.plan1_formal.run import DEVICE, dump, read


def build_official_ligandmpnn(weights_path: Path):
    model = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=32,
        device=DEVICE,
        atom_context_num=25,
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=True,
    ).to(DEVICE)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


def build_v2_checkpoint(weights_path: Path):
    model = build_v2_model(
        DEVICE,
        num_decoder_layers=4,
        use_vcb=True,
        unfreeze_encoder=False,
        use_edge_update=True,
        clean_residual=True,
        decoder_dropout=0.0,
        shell_cb_cutoff=6.5,
        shell_cos_min=-0.1,
        shell_ca_cutoff=5.0,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def sample_official_ligandmpnn(model, feat, *, samples: int, temperature: float, seed: int):
    L = feat["S"].shape[1]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    f = dict(feat)
    f["batch_size"] = samples
    f["temperature"] = float(temperature)
    f["randn"] = torch.randn((samples, L), device=DEVICE)
    bias = feat["bias"].clone()
    bias[:, :, 20] = -1e8
    f["bias"] = bias

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.sample(f)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    return out["S"], 0.0, total_s


@torch.inference_mode()
def sample_ligandchorus_v2(model, feat, *, samples: int, inside: float, outside: float, seed: int):
    torch.cuda.synchronize()
    te0 = time.perf_counter()
    enc = model.encode(feat)
    torch.cuda.synchronize()
    enc_s = time.perf_counter() - te0

    design = feat["mask"].bool() & feat["chain_mask"].bool()
    torch.cuda.synchronize()
    ts0 = time.perf_counter()
    tok = model.sample_v2(
        enc,
        feat["mask"],
        design,
        samples=samples,
        inside=inside,
        outside=outside,
        rounds=3,
        refine_rounds=1,
        remask_frac=0.20,
        shell_bonus=0.0,
        seed=seed,
    )
    torch.cuda.synchronize()
    samp_s = time.perf_counter() - ts0
    return tok, enc_s, samp_s


def aggregate_metrics(case_list, model_names):
    metric_keys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    out = {"count": len(case_list), "median": {}, "mean": {}}
    if not case_list:
        return out
    for m in model_names:
        out["median"][m] = {k: median(c["metrics"][m][k] for c in case_list) for k in metric_keys}
        out["mean"][m] = {k: mean(c["metrics"][m][k] for c in case_list) for k in metric_keys}
    return out


def macro_family_metrics(case_list, model_names):
    metric_keys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    by_fam = defaultdict(list)
    for c in case_list:
        by_fam[c["family_id"]].append(c)
    out = {"families": len(by_fam), "structures": len(case_list), "macro_mean": {}}
    for m in model_names:
        out["macro_mean"][m] = {
            k: mean(median(x["metrics"][m][k] for x in fcs) for fcs in by_fam.values())
            for k in metric_keys
        }
    return out


def pairwise_stats(case_list, arm_a: str, arm_b: str):
    w = sum(1 for c in case_list if c["metrics"][arm_a]["pocket_recovery"] > c["metrics"][arm_b]["pocket_recovery"])
    t = sum(1 for c in case_list if c["metrics"][arm_a]["pocket_recovery"] == c["metrics"][arm_b]["pocket_recovery"])
    l = len(case_list) - w - t
    dp = mean(c["metrics"][arm_a]["pocket_recovery"] - c["metrics"][arm_b]["pocket_recovery"] for c in case_list)
    dc = mean(c["metrics"][arm_a]["chain_recovery"] - c["metrics"][arm_b]["chain_recovery"] for c in case_list)
    return {"wins": w, "ties": t, "losses": l, "mean_pocket_delta": dp, "mean_chain_delta": dc}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev-dir", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_v3"))
    p.add_argument("--out-dir", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_v3/eval_v1"))
    p.add_argument("--v23-weights", type=Path, default=Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt"))
    p.add_argument("--v22-weights", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/v2_2_formal125k/v2_last.pt"))
    p.add_argument("--v22-grpo-weights", type=Path, default=Path("/data_raid2/lyzhao/enzyarena_grpo_v22_stageB_modeb/grpo_last.pt"))
    p.add_argument("--ligandmpnn-weights", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt"))
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    dev_dir = args.dev_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = [json.loads(l) for l in (dev_dir / "enzbench_dev_v3_panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {
        r["key"]: r
        for r in (
            json.loads(l)
            for l in (dev_dir / "enzbench_dev_v3_references.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    if args.smoke:
        enz_s = [r for r in panel if r["group"] == "enzyme_dev"][:2]
        non_s = [r for r in panel if r["group"] == "nonenzyme_60"][:2]
        panel = enz_s + non_s

    arms = [
        {"name": "v2_3_200k", "kind": "v2", "path": args.v23_weights, "inside": 0.28, "outside": 0.43, "label": "LigandChorus V2.3-200k (0.28/0.43)"},
        {"name": "v2_2_125k", "kind": "v2", "path": args.v22_weights, "inside": 0.27, "outside": 0.41, "label": "LigandChorus V2.2-125k (0.27/0.41)"},
        {"name": "v2_2_grpo_modeb", "kind": "v2", "path": args.v22_grpo_weights, "inside": 0.31, "outside": 0.54, "label": "LigandChorus V2.2-125k + GRPO Mode-B (0.31/0.54)"},
        {"name": "official_ligandmpnn", "kind": "ar", "path": args.ligandmpnn_weights, "temperature": 0.10, "label": "Official LigandMPNN AR (T=0.10)"},
    ]
    arm_meta = {}
    for a in arms:
        assert a["path"].is_file(), f"Missing weight: {a['path']}"
        arm_meta[a["name"]] = {
            "label": a["label"],
            "weights": str(a["path"]),
            "sha256": digest(a["path"]),
            **({k: a[k] for k in ("inside", "outside")} if a["kind"] == "v2" else {"temperature": a["temperature"]}),
        }

    # Pre-verify and load inputs once so all 4 arms see 100% identical tensors
    loaded = []
    for i, row in enumerate(panel):
        npz_p = Path(row["e18_input_path"])
        aln_p = Path(row["alignment_path"])
        assert digest(npz_p) == row["e18_input_sha256"], f"NPZ SHA mismatch: {row['key']}"
        assert digest(aln_p) == row["alignment_sha256"], f"Alignment SHA mismatch: {row['key']}"
        mapping = read(aln_p)
        chain_label = mapping["input_chain_order"].index(mapping["target_chain"])
        rec = load_record(npz_p)
        loaded.append((i, row, rec, chain_label, refs[row["key"]]))

    cases_out = {
        row["key"]: {
            "key": row["key"],
            "pdb_id": row["pdb_id"],
            "group": row["group"],
            "family_id": row["family_id"],
            "ec1": row["ec1"],
            "modality": row["modality"],
            "release_date": row["release_date"],
            "is_post_lmpnn": row["is_post_lmpnn"],
            "metrics": {},
        }
        for _, row, _, _, _ in loaded
    }
    timings = {}
    pairs = np.triu_indices(args.samples, k=1)

    for a in arms:
        t_arm = time.monotonic()
        model = build_v2_checkpoint(a["path"]) if a["kind"] == "v2" else build_official_ligandmpnn(a["path"])
        # Warmup once on first case (excluded from timings)
        f_warm = structure_to_feature_dict(loaded[0][2], DEVICE)
        if a["kind"] == "v2":
            sample_ligandchorus_v2(model, f_warm, samples=args.samples, inside=a["inside"], outside=a["outside"], seed=SEED_BASE)
        else:
            sample_official_ligandmpnn(model, f_warm, samples=args.samples, temperature=a["temperature"], seed=SEED_BASE)
        del f_warm

        enc_list, samp_list, total_list = [], [], []
        for idx_i, row, rec, chain_label, ref in loaded:
            f = structure_to_feature_dict(rec, DEVICE)
            tgt_idx = (f["chain_labels"][0] == chain_label).nonzero().flatten()
            if a["kind"] == "v2":
                tok_gpu, enc_s, samp_s = sample_ligandchorus_v2(
                    model, f, samples=args.samples, inside=a["inside"], outside=a["outside"], seed=SEED_BASE + idx_i
                )
            else:
                tok_gpu, enc_s, samp_s = sample_official_ligandmpnn(
                    model, f, samples=args.samples, temperature=a["temperature"], seed=SEED_BASE + idx_i
                )
            enc_list.append(enc_s)
            samp_list.append(samp_s)
            total_list.append(enc_s + samp_s)

            tok = tok_gpu[:, tgt_idx].cpu().numpy()
            seqs = ["".join(AA[t] for t in s) for s in tok]
            key = row["key"]
            vals = score_panel(
                {key: ref},
                {a["name"]: {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}},
                args.samples,
            )["cases"][0]["models"][a["name"]]
            vals["chain_diversity"] = float((tok[pairs[0]] != tok[pairs[1]]).mean())
            cases_out[key]["metrics"][a["name"]] = vals
            del f, tok_gpu

        del model
        torch.cuda.empty_cache()
        timings[a["name"]] = {
            "device": torch.cuda.get_device_name(DEVICE),
            "encode_ms_mean": round(mean(enc_list) * 1000.0, 2),
            "sample_ms_mean": round(mean(samp_list) * 1000.0, 2),
            "total_ms_mean": round(mean(total_list) * 1000.0, 2),
            "total_ms_median": round(median(total_list) * 1000.0, 2),
            "wall_sec": round(time.monotonic() - t_arm, 1),
        }
        print(
            json.dumps(
                {
                    "event": "arm_done",
                    "arm": a["name"],
                    "total_ms_mean": timings[a["name"]]["total_ms_mean"],
                    "wall_sec": timings[a["name"]]["wall_sec"],
                }
            ),
            flush=True,
        )

    model_names = [a["name"] for a in arms]
    all_list = list(cases_out.values())
    enz_list = [c for c in all_list if c["group"] == "enzyme_dev"]
    non_list = [c for c in all_list if c["group"] == "nonenzyme_60"]
    post_lmpnn_list = [c for c in enz_list if c["is_post_lmpnn"]]

    by_modality = {}
    for mod in sorted({c["modality"] for c in enz_list}):
        by_modality[mod] = aggregate_metrics([c for c in enz_list if c["modality"] == mod], model_names)

    by_ec1 = {}
    for ec in sorted({c["ec1"] for c in enz_list}):
        by_ec1[ec] = aggregate_metrics([c for c in enz_list if c["ec1"] == ec], model_names)

    # Cross-check NonEnz-60 official_ligandmpnn against archived test140 peer scores
    peer_non = read(PEER / "results/scores.json")["nonenzyme"]["cases"]
    peer_map = {r["key"]: r["models"]["ligandmpnn"] for r in peer_non}
    non_peer_med = {
        k: median(peer_map[c["key"]][k] for c in non_list if c["key"] in peer_map)
        for k in ("pocket_recovery", "chain_recovery", "pocket_diversity")
    }

    summary = {
        "benchmark": "EnzBench-Dev (test_dev_v3)",
        "smoke": bool(args.smoke),
        "samples": args.samples,
        "device": torch.cuda.get_device_name(DEVICE),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "arms": arm_meta,
        "timings": timings,
        "enzyme_dev_all81": aggregate_metrics(enz_list, model_names),
        "enzyme_dev_post_lmpnn_12": aggregate_metrics(post_lmpnn_list, model_names),
        "enzyme_dev_by_modality": by_modality,
        "enzyme_dev_by_ec1": by_ec1,
        "nonenzyme_60": {
            **aggregate_metrics(non_list, model_names),
            **macro_family_metrics(non_list, model_names),
            "archived_test140_official_runpy_median": non_peer_med,
        },
        "pairwise_enzyme_dev_81": {
            "v2_3_vs_v2_2": pairwise_stats(enz_list, "v2_3_200k", "v2_2_125k"),
            "v2_3_vs_ar": pairwise_stats(enz_list, "v2_3_200k", "official_ligandmpnn"),
            "v2_2_vs_ar": pairwise_stats(enz_list, "v2_2_125k", "official_ligandmpnn"),
            "grpo_vs_v2_2": pairwise_stats(enz_list, "v2_2_grpo_modeb", "v2_2_125k"),
        },
        "pairwise_nonenzyme_60": {
            "v2_3_vs_v2_2": pairwise_stats(non_list, "v2_3_200k", "v2_2_125k"),
            "v2_3_vs_ar": pairwise_stats(non_list, "v2_3_200k", "official_ligandmpnn"),
            "grpo_vs_v2_2": pairwise_stats(non_list, "v2_2_grpo_modeb", "v2_2_125k"),
        },
        "cases": cases_out,
    }
    dump(out_dir / "enzbench_dev_v3_scores.json", summary)
    dump(out_dir / "enzbench_dev_v3_timings.json", timings)
    print(
        json.dumps(
            {
                "event": "enzbench_dev_complete",
                "enzyme_dev_all81_median": summary["enzyme_dev_all81"]["median"],
                "enzyme_dev_all81_mean": summary["enzyme_dev_all81"]["mean"],
                "nonenzyme_60_median": summary["nonenzyme_60"]["median"],
                "nonenzyme_60_archived_ar_median": non_peer_med,
                "timings": timings,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
