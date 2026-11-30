"""Paired single-stage 80/20 mixed training for Plan 1 (quota) and E18 (legacy)."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time
from unittest.mock import patch

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from reproduction.plan1_formal.run import (
    DEVICE,
    MODES,
    PEER,
    blind_encode,
    draw,
    dump,
    gpu,
    read,
)
from reproduction.mixed_stage.mixer import QuotaCycleMixer
from ligandchorus.model import build_model
from ligandchorus.quota_masking import masked_token_loss, masked_training_input
from ligandchorus.records import (
    RecordStore,
    manifest_entries,
    targeted_training_entries,
)
from ligandchorus.train import save_weights, training_features
from ligandchorus.validation import load_validation
from calibrate import digest, metrics as val_metrics


def git_commit_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def append_jsonl(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def load_pool(store, entries, labels=None, *, is_general: bool, label_name: str):
    print(
        json.dumps({"event": "input_cache", "pool": label_name, "structures": len(entries)}),
        flush=True,
    )
    ordered = sorted(
        enumerate(entries),
        key=lambda ir: (ir[1].get("shard", ir[1].get("path", "")), ir[1].get("index", 0)),
    )
    pool = [None] * len(entries)
    for loaded, (index, row) in enumerate(ordered, 1):
        f = training_features(store, row, None if is_general else labels[row["key"]])
        if is_general:
            f["loss_mask"] = f["mask"].bool() & f["S"].ge(0) & f["S"].lt(20)
        f["key"] = row["key"]
        pool[index] = f
        if loaded % 5000 == 0 or loaded == len(entries):
            print(
                json.dumps({"event": "inputs_loaded", "pool": label_name, "count": loaded}),
                flush=True,
            )
    return pool


def select_smoke_subset(entries, target_count: int, *, include_max_context: bool = False):
    """Select deterministic smoke subset including worst-case memory assemblies."""
    chosen = []
    seen = set()

    def add(row):
        if row["key"] not in seen:
            seen.add(row["key"])
            chosen.append(row)

    add(max(entries, key=lambda r: r.get("residues", 0) or 0))
    if include_max_context:
        add(
            max(
                entries,
                key=lambda r: (
                    r.get("ligand_heavy_atoms")
                    or r.get("context_atoms")
                    or r.get("context_atom_count")
                    or 0
                ),
            )
        )
    for row in entries:
        if len(chosen) >= target_count:
            break
        add(row)
    return chosen


@torch.inference_mode()
def run_validation(models, modes, validation, val_seed: int, pairs):
    """Evaluate all modes on the validation panel at fixed T=0.29/0.24."""
    out = {}
    for mode in modes:
        model = models[mode].eval()
        per_struct = []
        for i, (case, stored) in enumerate(validation):
            f = gpu(case.features)
            pred = draw(
                model,
                f,
                tuple(t.to(DEVICE) for t in stored),
                mode,
                i + val_seed,
                0.29,
                0.24,
            )
            m = val_metrics(
                pred,
                f["S"],
                case.chain_mask[0].to(DEVICE),
                case.pocket_positions.to(DEVICE),
                pairs,
            )
            per_struct.append(m)
        metric_names = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
        out[mode] = {
            "median": {k: median(r[k] for r in per_struct) for k in metric_names},
            "mean": {k: mean(r[k] for r in per_struct) for k in metric_names},
            "per_structure": per_struct,
        }
        model.train()
    return out


def train(args):
    ds_dir = args.dataset.resolve()
    ds_meta = read(ds_dir / "dataset.json")
    cfg = read(PEER / "configs/training.json")

    general_manifest = ds_dir / ds_meta["partitions"]["general"]["manifest"]
    enzyme_combined = ds_dir / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = ds_dir / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = ds_dir / ds_meta["partitions"]["validation"]["targets"]
    shard_root = Path(ds_meta["shared_readonly_assets"]["training_shard_root"])
    encoder_weights = Path(ds_meta["shared_readonly_assets"]["official_ligandmpnn_weights"])

    expected = ds_meta["source_manifest_sha256"]
    for label, path, sha in (
        ("general", general_manifest, expected["general"]),
        ("structures", enzyme_combined, expected["structures"]),
        ("enzyme_targets", enzyme_targets, expected["enzyme_targets"]),
        ("validation", val_panel, expected["validation"]),
        ("official_ligandmpnn", encoder_weights, expected["official_ligandmpnn"]),
    ):
        actual = digest(path)
        if actual != sha:
            raise ValueError(f"Input SHA-256 mismatch for {label}: {actual} != {sha}")

    general_entries = list(manifest_entries(general_manifest))
    enzyme_entries, labels = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    assert len(general_entries) == 50000 and len(enzyme_entries) == 5044
    assert {r["pdb_id"].lower() for r in general_entries}.isdisjoint(
        r["pdb_id"].lower() for r in enzyme_entries
    )

    modes = MODES
    batch_size = cfg["batch_size"]
    total_steps = args.smoke_steps if args.smoke else args.steps
    val_every = args.smoke_val_every if args.smoke else args.validate_every
    ckpt_every = 1 if args.smoke else args.checkpoint_every
    milestones = (
        {total_steps}
        if args.smoke
        else {int(x) for x in args.milestones.split(",") if x.strip()}
    )

    if args.smoke:
        general_entries = select_smoke_subset(general_entries, 16, include_max_context=True)
        enzyme_entries = select_smoke_subset(enzyme_entries, 8, include_max_context=False)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)

    official = torch.load(encoder_weights, map_location="cpu", weights_only=True)["model_state_dict"]
    models, optimizers, generators = {}, {}, {}
    for mode in modes:
        torch.manual_seed(cfg["training_seed"])
        model = build_model(DEVICE)
        model.ligandmpnn.load_state_dict(official, strict=True)
        models[mode] = model.train()
        optimizers[mode] = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg["learning_rate"],
            weight_decay=0.01,
        )
        generators[mode] = torch.Generator(device=DEVICE).manual_seed(cfg["training_seed"])

    mixer = QuotaCycleMixer(
        len(general_entries),
        len(enzyme_entries),
        batch_size=batch_size,
        general_slots=16,
        enzyme_slots=4,
        seed=cfg["training_seed"],
    )

    protocol = {
        "kind": "paired_single_stage_80_20_mixed",
        "code_commit": git_commit_sha(),
        "dataset_name": ds_meta["name"],
        "general_sha256": expected["general"],
        "enzyme_sha256": expected["structures"],
        "enzyme_targets_sha256": expected["enzyme_targets"],
        "validation_sha256": expected["validation"],
        "encoder_sha256": expected["official_ligandmpnn"],
        "general_pool_size": len(general_entries),
        "enzyme_pool_size": len(enzyme_entries),
        "total_steps": total_steps,
        "batch_size": batch_size,
        "cycle_slots": {"general": 16, "enzyme": 4},
        "learning_rate": cfg["learning_rate"],
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "seed": cfg["training_seed"],
        "validation_seed": cfg["validation_seed"],
        "validate_every": val_every,
        "milestones": sorted(milestones),
        "smoke": bool(args.smoke),
    }

    best = {mode: {"score": -1.0, "step": 0} for mode in modes}
    cumulative = {
        "draws": {"general": 0, "enzyme": 0},
        "supervised_residues": {"general": 0, "enzyme": 0},
    }
    saved_step = 0
    ckpt_path = out / "resume.pt"
    curve = []

    if args.resume:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state["protocol"] != protocol:
            raise ValueError("Resume protocol mismatch")
        saved_step = int(state["global_step"])
        best = state["best"]
        cumulative = state["cumulative"]
        mixer.load_state_dict(state["mixer"])
        for mode in modes:
            models[mode].load_state_dict({**models[mode].state_dict(), **state["heads"][mode]})
            optimizers[mode].load_state_dict(state["optimizers"][mode])
            generators[mode].set_state(state["generators"][mode])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"], DEVICE)
        if (out / "validation_curve.json").is_file():
            curve = [r for r in read(out / "validation_curve.json") if r["step"] <= saved_step]
        del state
        print(json.dumps({"event": "resumed", "global_step": saved_step}), flush=True)

    dump(out / "protocol.json", protocol)

    # Preload both pools into CPU memory
    gen_store = RecordStore(general_manifest, shard_root)
    gen_pool = load_pool(gen_store, general_entries, is_general=True, label_name="general")
    del gen_store

    enz_store = RecordStore(enzyme_combined, shard_root)
    enz_pool = load_pool(
        enz_store, enzyme_entries, labels=labels, is_general=False, label_name="enzyme"
    )

    # Preload and blind-encode validation panel
    full_enzyme_entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    val_cases = load_validation(val_panel, enzyme_combined, enz_store, full_enzyme_entries)
    assert len(val_cases) == 128
    del enz_store
    if args.smoke:
        val_cases = val_cases[:2]
    validation = [
        (case, tuple(t.cpu() for t in blind_encode(models[modes[0]], gpu(case.features))))
        for case in val_cases
    ]
    val_pairs = torch.triu_indices(10, 10, 1, device=DEVICE)

    pools = {"general": gen_pool, "enzyme": enz_pool}
    cache = OrderedDict()
    cache_bytes = 0
    cache_limit = args.cache_gb * 1024**3

    window_loss = {
        m: {"general_sum": 0.0, "general_n": 0, "enzyme_sum": 0.0, "enzyme_n": 0} for m in modes
    }
    start = time.monotonic()
    train_log_path = out / "train.jsonl"
    val_log_path = out / "validation.jsonl"
    stop_step = min(total_steps, args.stop_after) if args.stop_after is not None else total_steps

    for step in range(saved_step + 1, stop_step + 1):
        batch = mixer.next_batch()
        step_keys = []
        totals = dict.fromkeys(modes, 0.0)
        group_loss_sum = {m: {"general": 0.0, "enzyme": 0.0} for m in modes}
        group_counts = {"general": 0, "enzyme": 0}

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)

        for group_name, idx in batch:
            cpu = pools[group_name][idx]
            step_keys.append(f"{group_name}:{cpu['key']}")
            mask, native, valid = (cpu[k].to(DEVICE) for k in ("mask", "S", "loss_mask"))
            sup_res = int(valid.sum().item())
            cumulative["draws"][group_name] += 1
            cumulative["supervised_residues"][group_name] += sup_res
            group_counts[group_name] += 1

            cache_key = (group_name, idx)
            if cache_key in cache:
                record, size = cache.pop(cache_key)
                cache[cache_key] = record, size
                enc = tuple(t.to(DEVICE) for t in record)
            else:
                enc = blind_encode(models[modes[0]], gpu(cpu))
                record = tuple(t.cpu() for t in enc)
                size = sum(t.numel() * t.element_size() for t in record)
                while cache and cache_bytes + size > cache_limit:
                    cache_bytes -= cache.popitem(last=False)[1][1]
                if size <= cache_limit:
                    cache[cache_key] = record, size
                    cache_bytes += size

            for mode in modes:
                model = models[mode]
                if mode == "quota":
                    k = int(torch.randint(1, 6, (), device=DEVICE, generator=generators[mode]))
                    noisy, t, hidden = masked_training_input(native, valid, k, generators[mode])
                    loss = masked_token_loss(model, enc, mask, native, noisy, t, hidden)
                else:
                    with patch.object(model.ligandmpnn, "encode", return_value=enc):
                        loss = model.compute_loss(
                            {"S": native, "mask": mask},
                            native,
                            loss_mask=valid,
                            generator=generators[mode],
                        )
                (loss / batch_size).backward()
                val_item = loss.detach().item()
                totals[mode] += val_item / batch_size
                group_loss_sum[mode][group_name] += val_item
                window_loss[mode][f"{group_name}_sum"] += val_item
                window_loss[mode][f"{group_name}_n"] += 1

        for mode in modes:
            torch.nn.utils.clip_grad_norm_(
                models[mode].parameters(), 1.0, error_if_nonfinite=True
            )
            optimizers[mode].step()

        log_this_step = (
            args.smoke
            or step == 1
            or step % args.log_every == 0
            or step == stop_step
        )
        if log_this_step:
            elapsed = time.monotonic() - start
            done_steps = step - saved_step
            rec = {
                "event": "update",
                "global_step": step,
                "loss": totals,
                "step_group_counts": group_counts,
                "step_loss_by_group": {
                    m: {
                        g: (group_loss_sum[m][g] / group_counts[g] if group_counts[g] else None)
                        for g in ("general", "enzyme")
                    }
                    for m in modes
                },
                "window_loss_by_group": {
                    m: {
                        g: (
                            window_loss[m][f"{g}_sum"] / window_loss[m][f"{g}_n"]
                            if window_loss[m][f"{g}_n"]
                            else None
                        )
                        for g in ("general", "enzyme")
                    }
                    for m in modes
                },
                "cumulative_draws": dict(cumulative["draws"]),
                "cumulative_supervised_residues": dict(cumulative["supervised_residues"]),
                "elapsed_seconds": round(elapsed, 2),
                "steps_per_sec": round(done_steps / max(elapsed, 1e-6), 3),
            }
            if args.smoke:
                rec["batch_keys"] = step_keys
            append_jsonl(train_log_path, rec)
            print(json.dumps(rec), flush=True)
            for m in modes:
                window_loss[m] = {"general_sum": 0.0, "general_n": 0, "enzyme_sum": 0.0, "enzyme_n": 0}

        need_val = (step % val_every == 0) or (step == total_steps)
        need_milestone = step in milestones
        need_ckpt = (step % ckpt_every == 0) or need_val or need_milestone or (step == stop_step)

        if need_val:
            with torch.random.fork_rng(devices=[DEVICE]):
                val_res = run_validation(models, modes, validation, cfg["validation_seed"], val_pairs)
            curve_entry = {"step": step}
            for mode in modes:
                med_pocket = val_res[mode]["median"]["pocket_recovery"]
                curve_entry[mode] = med_pocket
                curve_entry[f"{mode}_median"] = val_res[mode]["median"]
                curve_entry[f"{mode}_mean"] = val_res[mode]["mean"]
                if med_pocket > best[mode]["score"]:
                    best[mode] = {"score": med_pocket, "step": step}
                    save_weights(
                        models[mode],
                        out / f"{mode}_best.pt",
                        replace=(out / f"{mode}_best.pt").exists(),
                    )
                dump(
                    out / f"validation_{step}_{mode}.json",
                    {
                        "step": step,
                        "mode": mode,
                        "median": val_res[mode]["median"],
                        "mean": val_res[mode]["mean"],
                        "per_structure": val_res[mode]["per_structure"],
                    },
                )
            curve.append(curve_entry)
            dump(out / "validation_curve.json", curve)
            dump(out / "selection.json", best)
            val_summary = {
                "event": "validation",
                "step": step,
                "quota_median": val_res["quota"]["median"],
                "legacy_median": val_res["legacy"]["median"],
                "best": best,
            }
            append_jsonl(val_log_path, val_summary)
            print(json.dumps(val_summary), flush=True)

        if need_milestone:
            for mode in modes:
                p = out / f"{mode}_step{step}.pt"
                save_weights(models[mode], p, replace=p.exists())
            print(json.dumps({"event": "milestone_saved", "step": step}), flush=True)

        if need_ckpt:
            state = {
                "protocol": protocol,
                "global_step": step,
                "best": best,
                "cumulative": {
                    "draws": dict(cumulative["draws"]),
                    "supervised_residues": dict(cumulative["supervised_residues"]),
                },
                "mixer": mixer.state_dict(),
                "heads": {
                    m: {
                        k: t.cpu()
                        for k, t in models[m].state_dict().items()
                        if not k.startswith("ligandmpnn.")
                    }
                    for m in modes
                },
                "optimizers": {m: o.state_dict() for m, o in optimizers.items()},
                "generators": {m: g.get_state() for m, g in generators.items()},
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(DEVICE),
            }
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(ckpt_path)
            del state

    if stop_step == total_steps:
        weight_hashes = {}
        for mode in modes:
            for k, t in models[mode].ligandmpnn.state_dict().items():
                torch.testing.assert_close(t.cpu(), official[k], rtol=0, atol=0)
            p_last = out / f"{mode}_last.pt"
            save_weights(models[mode], p_last, replace=p_last.exists())
        for pt in sorted(out.glob("*.pt")):
            if pt.name != "resume.pt":
                weight_hashes[pt.name] = {"sha256": digest(pt), "bytes": pt.stat().st_size}
        dump(
            out / "training_complete.json",
            {
                "global_step": total_steps,
                "encoder_bitwise_unchanged": True,
                "optimizer_steps": {
                    m: int(next(iter(o.state.values()))["step"].item())
                    for m, o in optimizers.items()
                },
                "cumulative_draws": cumulative["draws"],
                "cumulative_supervised_residues": cumulative["supervised_residues"],
                "best": best,
                "weights": weight_hashes,
            },
        )
        print(json.dumps({"event": "training_complete", "global_step": total_steps}), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=125000)
    parser.add_argument("--validate-every", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--milestones", type=str, default="25000,50000,75000,100000,125000")
    parser.add_argument("--cache-gb", type=float, default=20.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=5)
    parser.add_argument("--smoke-val-every", type=int, default=2)
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
