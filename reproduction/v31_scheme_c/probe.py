"""Frozen V3.1 probe. Fit a small residual head and report paired validation results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ligandchorus.data.features import structure_to_feature_dict
from ligandchorus.models.pairwise import PairHead, mutual_pairs
from ligandchorus.models.registry import load_checkpoint, sha256_file

CHECKPOINT = "8901a02a4dcff028e4092c978c5c1580a8234eaf8c8903f2f9e848dc3abfbc5f"
MODES = ("base", "marginal", "joint")


@torch.no_grad()
def encode(model, root, row, device):
    with np.load(root / row["file"], allow_pickle=False) as data:
        feat = structure_to_feature_dict(data, device, include_ctx48=True)
        native = feat["S"]
        valid = feat["mask"].bool() & (native >= 0) & (native < 20)
        if row["split"] == "train":
            valid &= torch.as_tensor(data["loss_mask"], device=device).bool()[None]
        else:
            valid &= torch.isin(feat["chain_labels"], torch.tensor(row["target_chain_labels"], device=device))
    # No labels enter the encoder or the all-masked probe.
    masked = torch.full_like(native, model.base.mask_token)
    feat["S"] = masked
    encoded = model.encode(feat)
    logits = model.decode(encoded, feat["mask"], masked, torch.zeros(1, device=device))
    _, edges, neighbors, _, _ = encoded
    b, i, j, ij, ji = mutual_pairs(valid, neighbors)
    data = (edges[b, i, ij], edges[b, j, ji], logits[b, i], logits[b, j], native[b, i], native[b, j])
    return data, (encoded, feat["mask"], native, valid)


def fit(model, head, root, train, device):
    # Materialize only selected rows on CPU. One frozen feature pass per input.
    blocks = []
    for idx, row in enumerate(train):
        data, _ = encode(model, root, row, device)
        blocks.append(tuple(t.cpu() for t in data))
        if (idx + 1) % 128 == 0:
            print("cached", idx + 1, flush=True)
    bank = [torch.cat(part).to(device) for part in zip(*blocks)]
    del blocks
    opt = torch.optim.AdamW(head.parameters(), lr=0.002)
    n = len(bank[0])
    history = []
    for epoch in range(5):
        total = torch.zeros((), device=device)
        for index in torch.randperm(n, device=device).split(1024):
            ab, ba, x, y, a, b = [v[index] for v in bank]
            score = head(ab, ba) + x[:, :, None] + y[:, None, :]
            loss = F.cross_entropy(score.flatten(1), a * head.classes + b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(a)
        history.append(total.item() / n)
        print("epoch", epoch + 1, "pairs", n, "nll", history[-1], flush=True)
    return {"pairs": n, "loss": history}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model, head, root, val, device, samples, seed):
    records = []
    for idx, row in enumerate(val):
        data, (enc, mask, native, valid) = encode(model, root, row, device)
        ab, ba, x, y, a, b = data
        plain = x[:, :, None] + y[:, None, :]
        joint = plain + head(ab, ba)
        # Teacher-free, all-masked pair diagnostic at unit temperature.
        marginal = joint.logsumexp(-1, keepdim=True) + joint.logsumexp(-2, keepdim=True)
        nll = {mode: F.cross_entropy(m.flatten(1), a * head.classes + b, reduction="sum").item()
               for mode, m in zip(MODES, (plain, marginal, joint))}
        pocket = torch.zeros_like(valid)
        pos = torch.as_tensor(row["pocket_positions_global"], device=device, dtype=torch.long)
        pocket[0, pos[(pos >= 0) & (pos < valid.shape[1])]] = True
        pocket &= valid
        if not (valid.any() and pocket.any()):
            raise ValueError(f"Empty evaluation mask in {row['key']}")
        design = mask.bool()
        params = dict(samples=samples, rounds=3, refine_rounds=1, shell_bonus=0.,
                      inside=0.28, outside=0.38, seed=seed + idx, use_bf16=device.type == "cuda")
        record = dict(key=row["key"], family=row["c30_id"], subset=row["split"],
                      pairs=len(a), nll=nll, valid=int(valid.sum()))
        u, v = torch.triu_indices(samples, samples, offset=1, device=device)
        start = idx % len(MODES)
        for mode in MODES[start:] + MODES[:start]:
            extra = {} if mode == "base" else {"pair_head": head, "pair_mode": mode}
            if idx == 0:
                model.sample_v2(enc, mask, design, **params, **extra)
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            result = model.sample_v2(enc, mask, design, **params, **extra)
            sync(device)
            record[mode] = {"decode_ms": (time.perf_counter() - t0) * 1000}
            if device.type == "cuda":
                record[mode]["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            for name, region in (("chain", valid[0]), ("pocket", pocket[0])):
                tokens = result[:, region]
                record[mode][name + "_recovery"] = (tokens == native[:, region]).float().mean().item()
                record[mode][name + "_diversity"] = (tokens[u] != tokens[v]).float().mean().item()
        records.append(record)
        if (idx + 1) % 32 == 0:
            print("validated", idx + 1, flush=True)
    return records


def summarize(rows):
    out = {"n": len(rows), "pairs": sum(r["pairs"] for r in rows)}
    families = defaultdict(list)
    for i, row in enumerate(rows):
        families[row["family"]].append(i)
    out["families"] = len(families)
    for mode in MODES:
        stats = {}
        for key in rows[0][mode]:
            values = [r[mode][key] for r in rows]
            stats[key] = float(max(values) if key == "peak_mib" else np.mean(values))
        stats["nll_per_pair"] = sum(r["nll"][mode] for r in rows) / out["pairs"]
        out[mode] = stats
    # Resample whole C30 families, preserving the original case-weighted estimate.
    rng = np.random.default_rng(17)
    resample = rng.integers(len(families), size=(3000, len(families)))
    size = np.asarray([len(group) for group in families.values()])[resample].sum(1)
    for ref in ("base", "marginal"):
        ci = {}
        for metric in ("chain_recovery", "pocket_recovery", "chain_diversity", "pocket_diversity"):
            delta = np.array([r["joint"][metric] - r[ref][metric] for r in rows])
            groups = np.array([delta[indices].sum() for indices in families.values()])
            bounds = np.quantile(groups[resample].sum(1) / size, [0.025, 0.975])
            ci[metric] = [float(delta.mean()), *bounds.tolist()]
        out["joint_minus_" + ref] = ci
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.samples < 2 or sha256_file(args.weights) != CHECKPOINT:
        raise ValueError("Expected >=2 samples and the archived V3.1 100k checkpoint")
    torch.manual_seed(args.seed)
    manifest = args.split / "manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] in ("val_v3_in_family", "val_v3_novel_fam")]
    if not train or not val or len(rows) != len(train) + len(val):
        raise ValueError("Unexpected split")
    for field in ("key", "c30_id", "c95_id"):
        if {r[field] for r in train} & {r[field] for r in val}:
            raise ValueError(f"Probe leakage in {field}")
    model, kind = load_checkpoint(args.weights, device)
    model.eval().requires_grad_(False)
    head = PairHead(model.base.hidden_dim).to(device)
    args.output.mkdir(exist_ok=False)
    report = dict(checkpoint=CHECKPOINT, manifest=sha256_file(manifest), torch=str(torch.__version__),
                  seed=args.seed, samples=args.samples, train_n=len(train), model=kind,
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  trainable=sum(p.numel() for p in head.parameters()))
    print(report, flush=True)
    report["fit"] = fit(model, head, args.split, train, device)
    head.eval()
    torch.save(head.state_dict(), args.output / "pair_head.pt")
    records = evaluate(model, head, args.split, val, device, args.samples, args.seed)
    (args.output / "cases.json").write_text(json.dumps(records) + "\n")
    report["all"] = summarize(records)
    for subset in sorted({r["subset"] for r in records}):
        report[subset] = summarize([r for r in records if r["subset"] == subset])
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("done", report["all"]["joint_minus_base"], flush=True)


if __name__ == "__main__":
    main()
