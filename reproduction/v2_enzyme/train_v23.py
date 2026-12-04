"""Single-stage 60/40 mmap trainer for LigandChorus V2.3 (zero model-architecture change).

Upgrades over V2.2 (`train.py`):
  - Reads compact flat-binary `np.memmap` packs (`planA_general_clean_48485` + `train_enzyme_v3_31634`)
    to keep host RAM well below `.60`'s 62 GiB ceiling (~10-12 GiB total RSS).
  - Vectorized on-the-fly `structure_to_feature_dict` (bitwise-identical to `ligandchorus.features`).
  - Per-sample stratified loss weight (`Tier-1 = 1.0`, `Tier-2 = 0.8`, `general = 1.0`).
  - Optional Gaussian coordinate jitter (`--tier2-ligand-jitter 0.15`) applied live to Tier-2
    AlphaFill-transplanted ligands (bypassing static encoder cache for Tier-2 when jitter > 0).
  - Dual-panel validation: `val_v3` (294 all-modality enzymes, primary `v2_best.pt`) and
    `val128` (128 legacy enzymes, `v2_best_val128.pt` for direct V2.2 continuity).
"""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from reproduction.plan1_formal.run import DEVICE, PEER, dump, gpu, read
if str(PEER / "scripts") not in sys.path:
    sys.path.insert(0, str(PEER / "scripts"))
from reproduction.mixed_stage.mixer import QuotaCycleMixer
from reproduction.v2_enzyme.train import (
    compute_v2_loss,
    lr_lambda_factory,
    run_v2_validation,
    save_v2_weights,
)
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.v2_model import build_v2_model
from ligandchorus.validation import ValidationCase, load_validation
from calibrate import digest


def read_rss_gb() -> float:
    p = Path("/proc/self/status")
    if p.is_file():
        for line in p.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def append_jsonl(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def vectorized_feature_dict(X, S, Y_global, Y_t_global, residue_mask, chain_labels, *, num_ligand_atoms=25):
    """Build LigandMPNN feature_dict on tensor device (mathematically identical to ligandchorus.features)."""
    device = X.device
    L = X.shape[0]
    Ca = X[:, 1, :]
    distances = torch.cdist(Ca, Y_global)
    num_atoms = min(num_ligand_atoms, Y_global.shape[0])
    _, nearest_indices = torch.topk(distances, num_atoms, dim=1, largest=False)

    Y = torch.zeros(L, num_ligand_atoms, 3, device=device, dtype=torch.float32)
    Y_t = torch.zeros(L, num_ligand_atoms, device=device, dtype=torch.long)
    Y_m = torch.zeros(L, num_ligand_atoms, device=device, dtype=torch.float32)
    Y[:, :num_atoms] = Y_global[nearest_indices]
    Y_t[:, :num_atoms] = Y_t_global[nearest_indices]
    Y_m[:, :num_atoms] = 1.0

    X = X.unsqueeze(0)
    S = S.unsqueeze(0)
    Y = Y.unsqueeze(0)
    Y_t = Y_t.unsqueeze(0)
    Y_m = Y_m.unsqueeze(0)
    mask = residue_mask.unsqueeze(0)
    chain_labels = chain_labels.unsqueeze(0)
    chain_mask = torch.ones_like(mask)
    R_idx = torch.arange(L, device=device).unsqueeze(0)
    bias = torch.zeros(1, L, 21, device=device, dtype=torch.float32)

    xyz_37 = torch.zeros(1, L, 37, 3, device=device, dtype=torch.float32)
    xyz_37_m = torch.zeros(1, L, 37, device=device, dtype=torch.float32)
    xyz_37[:, :, :4, :] = X
    xyz_37_m[:, :, :4] = 1.0

    Ca_b, N_b, C_b = X[:, :, 1, :], X[:, :, 0, :], X[:, :, 2, :]
    b = Ca_b - N_b
    c = C_b - Ca_b
    a = torch.cross(b, c, dim=-1)
    xyz_37[:, :, 4, :] = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca_b
    xyz_37_m[:, :, 4] = 1.0

    return {
        "X": X, "S": S, "Y": Y, "Y_t": Y_t, "Y_m": Y_m,
        "mask": mask, "chain_mask": chain_mask, "R_idx": R_idx,
        "chain_labels": chain_labels, "bias": bias,
        "temperature": 0.1, "batch_size": 1,
        "symmetry_residues": [[]], "symmetry_weights": [[]],
        "xyz_37": xyz_37, "xyz_37_m": xyz_37_m,
    }


class MmapPool:
    """Read-only flat-binary memmap pool with optional runtime index filtering."""

    def __init__(self, pool_dir: Path, *, max_release_date: str = "", limit: int = 0):
        self.pool_dir = pool_dir.resolve()
        self.header = read(self.pool_dir / "header.json")
        self.offsets = np.load(self.pool_dir / "offsets.npy")
        total_L = int(self.offsets[-1, 0])
        total_A = int(self.offsets[-1, 1])

        self.X = np.memmap(self.pool_dir / "X.bin", dtype=np.float32, mode="r", shape=(total_L, 4, 3))
        self.S = np.memmap(self.pool_dir / "S.bin", dtype=np.int8, mode="r", shape=(total_L,))
        self.rm = np.memmap(self.pool_dir / "residue_mask.bin", dtype=np.uint8, mode="r", shape=(total_L,))
        self.cl = np.memmap(self.pool_dir / "chain_labels.bin", dtype=np.int16, mode="r", shape=(total_L,))
        self.lm = np.memmap(self.pool_dir / "loss_mask.bin", dtype=np.uint8, mode="r", shape=(total_L,))
        self.Y = np.memmap(self.pool_dir / "Y.bin", dtype=np.float32, mode="r", shape=(total_A, 3))
        self.Yt = np.memmap(self.pool_dir / "Y_t.bin", dtype=np.uint8, mode="r", shape=(total_A,))

        all_meta = [json.loads(l) for l in (self.pool_dir / "meta.jsonl").open(encoding="utf-8") if l.strip()]
        assert len(all_meta) == len(self.offsets) - 1

        if max_release_date:
            indices = [
                i for i, m in enumerate(all_meta)
                if not (m.get("release_date") and m["release_date"] > max_release_date)
            ]
        else:
            indices = list(range(len(all_meta)))

        if limit > 0:
            # Deterministic smoke subset including longest residue & largest ligand context
            by_L = max(indices, key=lambda i: all_meta[i]["residues"])
            by_A = max(indices, key=lambda i: all_meta[i]["atoms"])
            picked = [by_L]
            if by_A != by_L:
                picked.append(by_A)
            for i in indices:
                if len(picked) >= limit:
                    break
                if i not in picked:
                    picked.append(i)
            indices = picked

        self.indices = indices
        self.meta = [all_meta[i] for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def fetch_on_device(self, idx: int, device, *, jitter_sigma: float = 0.0, generator=None):
        raw_i = self.indices[idx]
        m = self.meta[idx]
        r0, a0 = int(self.offsets[raw_i, 0]), int(self.offsets[raw_i, 1])
        r1, a1 = int(self.offsets[raw_i + 1, 0]), int(self.offsets[raw_i + 1, 1])

        X = torch.from_numpy(np.array(self.X[r0:r1], copy=True)).to(device=device, dtype=torch.float32)
        S = torch.from_numpy(np.array(self.S[r0:r1], copy=True)).to(device=device, dtype=torch.long)
        rm = torch.from_numpy(np.array(self.rm[r0:r1], copy=True)).to(device=device, dtype=torch.float32)
        cl = torch.from_numpy(np.array(self.cl[r0:r1], copy=True)).to(device=device, dtype=torch.long)
        lm = torch.from_numpy(np.array(self.lm[r0:r1], copy=True)).to(device=device, dtype=torch.bool).unsqueeze(0)
        Y = torch.from_numpy(np.array(self.Y[a0:a1], copy=True)).to(device=device, dtype=torch.float32)
        Yt = torch.from_numpy(np.array(self.Yt[a0:a1], copy=True)).to(device=device, dtype=torch.long)

        if jitter_sigma > 0.0 and m.get("tier", 0) == 2:
            noise = torch.randn(Y.shape, device=device, dtype=torch.float32, generator=generator)
            Y = Y + jitter_sigma * noise

        feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl)
        return feat, lm, m


def load_val_v3(resolved_manifest: Path, v3_root: Path, smoke: bool = False):
    rows = [json.loads(l) for l in resolved_manifest.open(encoding="utf-8") if l.strip()]
    if smoke:
        rows = rows[:4]
    cases = []
    subsets = []
    for r in rows:
        rec = load_record(v3_root / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, "cpu")
        native = feat["S"]
        tcl = r["target_chain_labels"]
        score_mask = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, dtype=torch.long))
        score_mask = score_mask & (native >= 0) & (native < 20)
        pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < native.shape[1] and bool(score_mask[0, int(p)])]
        assert pos, f"val_v3 {r['key']}: empty scorable pocket_positions"
        cases.append(ValidationCase(feat, score_mask, torch.tensor(pos, dtype=torch.long)))
        subsets.append(r["val_subset"])
    return cases, subsets


def subset_summary(per_struct, subsets, target_subset):
    rows = [m for m, s in zip(per_struct, subsets) if s == target_subset]
    if not rows:
        return {}
    names = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    return {
        "count": len(rows),
        "median": {k: median(r[k] for r in rows) for k in names},
        "mean": {k: mean(r[k] for r in rows) for k in names},
    }


def git_commit_sha() -> str:
    res = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def train(args):
    cfg = read(PEER / "configs/training.json")
    encoder_weights = args.encoder_weights.resolve()
    enc_sha = digest(encoder_weights)
    assert enc_sha == "161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970", (
        f"Unexpected official LigandMPNN encoder SHA-256: {enc_sha}"
    )

    gen_pool = MmapPool(args.general_mmap, limit=16 if args.smoke else 0)
    enz_pool = MmapPool(
        args.enzyme_mmap,
        max_release_date=args.v3_max_release_date.strip(),
        limit=12 if args.smoke else 0,
    )

    # Strict PDB disjointness assertion between general and enzyme pools
    gen_pdbs = {m["pdb_id"] for m in gen_pool.meta if m.get("pdb_id")}
    enz_pdbs = {m["pdb_id"] for m in enz_pool.meta if m.get("tier") == 1 and m.get("pdb_id")}
    overlap = gen_pdbs & enz_pdbs
    assert not overlap, f"PDB overlap between general and Tier-1 enzyme pools: {sorted(overlap)[:10]}"

    batch_size = args.batch_size
    total_steps = args.smoke_steps if args.smoke else args.steps
    val_every = args.smoke_val_every if args.smoke else args.validate_every
    ckpt_every = 1 if args.smoke else args.checkpoint_every
    milestones = (
        {total_steps}
        if args.smoke
        else {int(x) for x in args.milestones.split(",") if x.strip() and int(x) <= total_steps}
    )

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    model = build_v2_model(
        DEVICE,
        num_decoder_layers=args.decoder_layers,
        use_vcb=True,
        unfreeze_encoder=False,
        use_edge_update=True,
        clean_residual=True,
        decoder_dropout=args.decoder_dropout,
        shell_cb_cutoff=args.shell_cb_cutoff,
        shell_cos_min=args.shell_cos_min,
        shell_ca_cutoff=5.0,
        grad_checkpoint_len=args.grad_checkpoint_len,
    )
    official = torch.load(encoder_weights, map_location="cpu", weights_only=True)["model_state_dict"]
    model.ligandmpnn.load_state_dict(official, strict=True)
    model.train()
    model.ligandmpnn.eval()

    optimizer = torch.optim.AdamW(
        [{"params": model.decoder_parameters(), "lr": args.decoder_lr, "weight_decay": 0.01}]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(args.warmup_steps, total_steps, min_ratio=0.1)
    )
    train_gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    mixer = QuotaCycleMixer(
        len(gen_pool),
        len(enz_pool),
        batch_size=batch_size,
        general_slots=args.general_slots,
        enzyme_slots=args.enzyme_slots,
        seed=args.seed,
    )

    n_enc_params = sum(p.numel() for p in model.encoder_parameters())
    n_dec_params = sum(p.numel() for p in model.decoder_parameters())
    assert n_enc_params == 0 and n_dec_params == 1165844, (
        f"Architecture guard failed: encoder={n_enc_params}, decoder={n_dec_params}"
    )

    t1_cnt = sum(1 for m in enz_pool.meta if m.get("tier") == 1)
    t2_cnt = sum(1 for m in enz_pool.meta if m.get("tier") == 2)
    protocol = {
        "kind": "ligandchorus_v2_3_clean_residual_60_40_mmap",
        "code_commit": git_commit_sha(),
        "architecture_unchanged_from_v2_2": True,
        "decoder_init": "scratch",
        "general_pool": {
            "mmap_dir": str(gen_pool.pool_dir),
            "count": len(gen_pool),
            "header_sha256": digest(gen_pool.pool_dir / "header.json"),
        },
        "enzyme_pool": {
            "mmap_dir": str(enz_pool.pool_dir),
            "count": len(enz_pool),
            "tier1_count": t1_cnt,
            "tier2_count": t2_cnt,
            "max_release_date": args.v3_max_release_date.strip() or None,
            "header_sha256": digest(enz_pool.pool_dir / "header.json"),
        },
        "encoder_weights": str(encoder_weights),
        "encoder_sha256": enc_sha,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "cycle_slots": {"general": args.general_slots, "enzyme": args.enzyme_slots},
        "decoder_layers": args.decoder_layers,
        "use_vcb": True,
        "unfreeze_encoder": False,
        "use_edge_update": True,
        "clean_residual": True,
        "decoder_dropout": args.decoder_dropout,
        "remask_train": False,
        "anisotropic_mask": False,
        "pocket_weight": args.pocket_weight,
        "sample_weights": {"general": 1.0, "tier1": 1.0, "tier2": 0.8},
        "tier2_ligand_jitter_A": args.tier2_ligand_jitter,
        "label_smoothing": args.label_smoothing,
        "shell_cb_cutoff": args.shell_cb_cutoff,
        "shell_cos_min": args.shell_cos_min,
        "decoder_lr": args.decoder_lr,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": 0.1,
        "val_inside": args.val_inside,
        "val_outside": args.val_outside,
        "val_rounds": args.val_rounds,
        "val_refine_rounds": args.val_refine_rounds,
        "val_remask_frac": args.val_remask_frac,
        "val_shell_bonus": args.val_shell_bonus,
        "primary_eval_test_panel": "test140 (80 enzymes / 8 families + 60 non-enzymes / 7 families)",
        "trainable_params": {"encoder": n_enc_params, "decoder": n_dec_params},
        "cache_gb": args.cache_gb,
        "seed": args.seed,
        "smoke": bool(args.smoke),
    }

    best_v3 = {"score": -1.0, "step": 0, "oracle_loo": -1.0, "oneshot": -1.0}
    best_128 = {"score": -1.0, "step": 0, "oracle_loo": -1.0, "oneshot": -1.0}
    cumulative = {
        "draws": {"general": 0, "enzyme_t1": 0, "enzyme_t2": 0},
        "supervised_residues": {"general": 0, "enzyme_t1": 0, "enzyme_t2": 0},
    }
    saved_step = 0
    curve_v3, curve_128 = [], []
    ckpt_path = out / "resume.pt"

    if args.resume:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert state["protocol"] == protocol, "Resume protocol mismatch"
        saved_step = int(state["global_step"])
        best_v3 = state["best_v3"]
        best_128 = state["best_128"]
        cumulative = state["cumulative"]
        mixer.load_state_dict(state["mixer"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        train_gen.set_state(state["train_gen"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], DEVICE)
        if (out / "validation_curve_valv3.json").is_file():
            curve_v3 = [r for r in read(out / "validation_curve_valv3.json") if r["step"] <= saved_step]
        if (out / "validation_curve.json").is_file():
            curve_128 = [r for r in read(out / "validation_curve.json") if r["step"] <= saved_step]
        del state
        print(json.dumps({"event": "resumed", "global_step": saved_step}), flush=True)

    dump(out / "protocol.json", protocol)

    # Load dual validation panels (small total footprint: ~128 + 294 structures)
    val_v3_cases, val_v3_subsets = load_val_v3(args.val_v3_manifest, args.v3_root, smoke=args.smoke)
    val128_store = RecordStore(args.val128_dir / "structures_enzyme_and_val.jsonl", args.shard_root)
    full_planA_enz, _ = targeted_training_entries(
        args.val128_dir / "structures_enzyme_and_val.jsonl",
        args.val128_dir / "train_enzyme_targets.jsonl",
        5044,
    )
    val128_cases = load_validation(
        args.val128_dir / "validation.jsonl",
        args.val128_dir / "structures_enzyme_and_val.jsonl",
        val128_store,
        full_planA_enz,
    )
    del val128_store, full_planA_enz
    if args.smoke:
        val128_cases = val128_cases[:2]
    val_pairs = torch.triu_indices(10, 10, 1, device=DEVICE)

    print(
        json.dumps(
            {
                "event": "ready",
                "general": len(gen_pool),
                "enzyme": len(enz_pool),
                "tier1": t1_cnt,
                "tier2": t2_cnt,
                "val_v3": len(val_v3_cases),
                "val128": len(val128_cases),
                "rss_gb": round(read_rss_gb(), 2),
            }
        ),
        flush=True,
    )

    pools = {"general": gen_pool, "enzyme": enz_pool}
    cache = OrderedDict()
    cache_bytes = 0
    cache_limit = int(args.cache_gb * 1024**3)

    window = {"gen_sum": 0.0, "gen_n": 0, "t1_sum": 0.0, "t1_n": 0, "t2_sum": 0.0, "t2_n": 0}
    start = time.monotonic()
    train_log = out / "train.jsonl"
    val_log = out / "validation.jsonl"
    stop_step = min(total_steps, args.stop_after) if args.stop_after is not None else total_steps
    all_trainable = [p for p in model.parameters() if p.requires_grad]

    for step in range(saved_step + 1, stop_step + 1):
        batch = mixer.next_batch()
        step_keys = []
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for group_name, idx in batch:
            pool = pools[group_name]
            m_peek = pool.meta[idx]
            is_t2 = (group_name == "enzyme" and m_peek["tier"] == 2)
            sample_weight = float(m_peek["sample_weight"])
            stat_key = "general" if group_name == "general" else ("enzyme_t2" if is_t2 else "enzyme_t1")
            step_keys.append(f"{stat_key}:{m_peek['key']}")

            use_cache = (cache_limit > 0) and not (is_t2 and args.tier2_ligand_jitter > 0.0)
            ck = (group_name, idx)

            if use_cache and ck in cache:
                rec_static, rec_mask, rec_native, rec_valid, sz = cache.pop(ck)
                cache[ck] = (rec_static, rec_mask, rec_native, rec_valid, sz)
                static_enc = tuple(t.to(DEVICE) for t in rec_static)
                mask = rec_mask.to(DEVICE)
                native = rec_native.to(DEVICE)
                valid = rec_valid.to(DEVICE)
            else:
                feat, valid, _ = pool.fetch_on_device(
                    idx,
                    DEVICE,
                    jitter_sigma=args.tier2_ligand_jitter if is_t2 else 0.0,
                    generator=train_gen,
                )
                mask = feat["mask"]
                native = feat["S"]
                static_enc = model.encode_static(feat)
                del feat
                if use_cache:
                    rec_static = tuple(t.detach().cpu() for t in static_enc)
                    rec_mask = mask.detach().cpu()
                    rec_native = native.detach().cpu()
                    rec_valid = valid.detach().cpu()
                    sz = sum(t.numel() * t.element_size() for t in rec_static) + (
                        rec_mask.numel() * rec_mask.element_size()
                        + rec_native.numel() * rec_native.element_size()
                        + rec_valid.numel() * rec_valid.element_size()
                    )
                    while cache and cache_bytes + sz > cache_limit:
                        cache_bytes -= cache.popitem(last=False)[1][4]
                    if sz <= cache_limit:
                        cache[ck] = (rec_static, rec_mask, rec_native, rec_valid, sz)
                        cache_bytes += sz

            cumulative["draws"][stat_key] += 1
            cumulative["supervised_residues"][stat_key] += int(valid.sum().item())

            encoded = model.apply_vcb(static_enc)
            loss, _ = compute_v2_loss(
                model,
                encoded,
                mask,
                native,
                valid,
                is_enzyme=(group_name == "enzyme"),
                pocket_weight=args.pocket_weight,
                label_smoothing=args.label_smoothing,
                remask_train=False,
                remask_prob=0.0,
                anisotropic_mask=False,
                generator=train_gen,
            )
            ((loss * sample_weight) / batch_size).backward()
            lv = float(loss.detach().item())
            total_loss += (lv * sample_weight) / batch_size
            if stat_key == "general":
                window["gen_sum"] += lv
                window["gen_n"] += 1
            elif stat_key == "enzyme_t1":
                window["t1_sum"] += lv
                window["t1_n"] += 1
            else:
                window["t2_sum"] += lv
                window["t2_n"] += 1
            del static_enc, encoded, loss, mask, native, valid

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

        if args.smoke or step == 1 or step % args.log_every == 0 or step == stop_step:
            elapsed = time.monotonic() - start
            done = step - saved_step
            rec = {
                "event": "update",
                "global_step": step,
                "loss_weighted": round(total_loss, 5),
                "lr_dec": optimizer.param_groups[0]["lr"],
                "window_loss": {
                    "general": round(window["gen_sum"] / window["gen_n"], 5) if window["gen_n"] else None,
                    "enzyme_t1": round(window["t1_sum"] / window["t1_n"], 5) if window["t1_n"] else None,
                    "enzyme_t2": round(window["t2_sum"] / window["t2_n"], 5) if window["t2_n"] else None,
                },
                "cumulative_draws": dict(cumulative["draws"]),
                "cumulative_supervised_residues": dict(cumulative["supervised_residues"]),
                "cache_gb": round(cache_bytes / 1024**3, 2),
                "rss_gb": round(read_rss_gb(), 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1024**3, 2),
                "elapsed_seconds": round(elapsed, 2),
                "steps_per_sec": round(done / max(elapsed, 1e-6), 3),
            }
            if args.smoke:
                rec["batch_keys"] = step_keys
            append_jsonl(train_log, rec)
            print(json.dumps(rec), flush=True)
            window = {"gen_sum": 0.0, "gen_n": 0, "t1_sum": 0.0, "t1_n": 0, "t2_sum": 0.0, "t2_n": 0}

        need_val = (step % val_every == 0) or (step == total_steps)
        need_ms = step in milestones
        need_ckpt = (step % ckpt_every == 0) or need_val or need_ms or (step == stop_step)

        if need_val:
            with torch.random.fork_rng(devices=[DEVICE]):
                v3_res = run_v2_validation(
                    model,
                    val_v3_cases,
                    cfg["validation_seed"],
                    val_pairs,
                    inside=args.val_inside,
                    outside=args.val_outside,
                    rounds=args.val_rounds,
                    refine_rounds=args.val_refine_rounds,
                    remask_frac=args.val_remask_frac,
                    shell_bonus=args.val_shell_bonus,
                )
                v128_res = run_v2_validation(
                    model,
                    val128_cases,
                    cfg["validation_seed"],
                    val_pairs,
                    inside=args.val_inside,
                    outside=args.val_outside,
                    rounds=args.val_rounds,
                    refine_rounds=args.val_refine_rounds,
                    remask_frac=args.val_remask_frac,
                    shell_bonus=args.val_shell_bonus,
                )

            p_v3 = v3_res["median"]["pocket_recovery"]
            if p_v3 > best_v3["score"]:
                best_v3 = {
                    "score": p_v3,
                    "step": step,
                    "oracle_loo": v3_res["oracle_loo_pocket_median"],
                    "oneshot": v3_res["oneshot_median"]["pocket_recovery"],
                }
                save_v2_weights(model, out / "v2_best.pt")

            p_128 = v128_res["median"]["pocket_recovery"]
            if p_128 > best_128["score"]:
                best_128 = {
                    "score": p_128,
                    "step": step,
                    "oracle_loo": v128_res["oracle_loo_pocket_median"],
                    "oneshot": v128_res["oneshot_median"]["pocket_recovery"],
                }
                save_v2_weights(model, out / "v2_best_val128.pt")

            e_v3 = {
                "step": step,
                "pocket_recovery": p_v3,
                "median": v3_res["median"],
                "mean": v3_res["mean"],
                "oneshot_median": v3_res["oneshot_median"],
                "oneshot_mean": v3_res["oneshot_mean"],
                "fourpass_median": v3_res["fourpass_median"],
                "fourpass_mean": v3_res["fourpass_mean"],
                "oracle_loo_pocket_median": v3_res["oracle_loo_pocket_median"],
                "oracle_loo_pocket_mean": v3_res["oracle_loo_pocket_mean"],
                "in_family": subset_summary(v3_res["per_structure"], val_v3_subsets, "val_v3_in_family"),
                "novel_fam": subset_summary(v3_res["per_structure"], val_v3_subsets, "val_v3_novel_fam"),
            }
            e_128 = {
                "step": step,
                "pocket_recovery": p_128,
                "median": v128_res["median"],
                "mean": v128_res["mean"],
                "oneshot_median": v128_res["oneshot_median"],
                "oneshot_mean": v128_res["oneshot_mean"],
                "fourpass_median": v128_res["fourpass_median"],
                "fourpass_mean": v128_res["fourpass_mean"],
                "oracle_loo_pocket_median": v128_res["oracle_loo_pocket_median"],
                "oracle_loo_pocket_mean": v128_res["oracle_loo_pocket_mean"],
            }
            curve_v3.append(e_v3)
            curve_128.append(e_128)
            dump(out / "validation_curve_valv3.json", curve_v3)
            dump(out / "validation_curve.json", curve_128)
            dump(out / "selection.json", {"val_v3": best_v3, "val128": best_128})
            vsum = {"event": "validation", "step": step, "val_v3": e_v3, "val128": e_128, "best_v3": best_v3, "best_128": best_128}
            append_jsonl(val_log, vsum)
            print(
                json.dumps(
                    {
                        "event": "validation",
                        "step": step,
                        "val_v3_pkt_med": round(p_v3, 4),
                        "val_v3_pkt_mean": round(v3_res["mean"]["pocket_recovery"], 4),
                        "val_v3_loo_med": round(v3_res["oracle_loo_pocket_median"], 4),
                        "val128_pkt_med": round(p_128, 4),
                        "val128_pkt_mean": round(v128_res["mean"]["pocket_recovery"], 4),
                        "val128_loo_med": round(v128_res["oracle_loo_pocket_median"], 4),
                        "rss_gb": round(read_rss_gb(), 2),
                    }
                ),
                flush=True,
            )

        if need_ms:
            save_v2_weights(model, out / f"v2_step{step}.pt")
            print(json.dumps({"event": "milestone_saved", "step": step}), flush=True)

        if need_ckpt:
            state = {
                "protocol": protocol,
                "global_step": step,
                "best_v3": best_v3,
                "best_128": best_128,
                "cumulative": {
                    "draws": dict(cumulative["draws"]),
                    "supervised_residues": dict(cumulative["supervised_residues"]),
                },
                "mixer": mixer.state_dict(),
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "train_gen": train_gen.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(DEVICE),
            }
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(ckpt_path)
            del state

    if stop_step == total_steps:
        save_v2_weights(model, out / "v2_last.pt")
        enc_unchanged = all(
            torch.equal(model.ligandmpnn.state_dict()[k].cpu(), official[k]) for k in official
        )
        assert enc_unchanged, "Frozen encoder weights changed unexpectedly!"
        weight_hashes = {
            pt.name: {"sha256": digest(pt), "bytes": pt.stat().st_size}
            for pt in sorted(out.glob("v2_*.pt"))
        }
        dump(
            out / "training_complete.json",
            {
                "global_step": total_steps,
                "encoder_bitwise_unchanged": enc_unchanged,
                "cumulative_draws": cumulative["draws"],
                "cumulative_supervised_residues": cumulative["supervised_residues"],
                "best_v3": best_v3,
                "best_128": best_128,
                "weights": weight_hashes,
            },
        )
        print(
            json.dumps(
                {
                    "event": "training_complete",
                    "global_step": total_steps,
                    "encoder_bitwise_unchanged": enc_unchanged,
                }
            ),
            flush=True,
        )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--general-mmap", type=Path, default=Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485"))
    p.add_argument("--enzyme-mmap", type=Path, default=Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634"))
    p.add_argument("--v3-max-release-date", type=str, default="", help="Empty = full 31,634; e.g. 2025-07-31 for pre-cutoff")
    p.add_argument("--v3-root", type=Path, default=Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203"))
    p.add_argument("--val-v3-manifest", type=Path, default=Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl"))
    p.add_argument("--val128-dir", type=Path, default=Path("/data_raid2/lyzhao/val128_panel"))
    p.add_argument("--shard-root", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards"))
    p.add_argument("--encoder-weights", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--general-slots", type=int, default=12)
    p.add_argument("--enzyme-slots", type=int, default=8)
    p.add_argument("--validate-every", type=int, default=5000)
    p.add_argument("--checkpoint-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--milestones", type=str, default="50000,100000,150000,200000")
    p.add_argument("--decoder-layers", type=int, default=4)
    p.add_argument("--decoder-dropout", type=float, default=0.0)
    p.add_argument("--pocket-weight", type=float, default=1.5)
    p.add_argument("--tier2-ligand-jitter", type=float, default=0.15)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--shell-cb-cutoff", type=float, default=6.5)
    p.add_argument("--shell-cos-min", type=float, default=-0.1)
    p.add_argument("--decoder-lr", type=float, default=1.5e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--val-inside", type=float, default=0.18)
    p.add_argument("--val-outside", type=float, default=0.24)
    p.add_argument("--val-rounds", type=int, default=3)
    p.add_argument("--val-refine-rounds", type=int, default=1)
    p.add_argument("--val-remask-frac", type=float, default=0.20)
    p.add_argument("--val-shell-bonus", type=float, default=0.0)
    p.add_argument("--grad-checkpoint-len", type=int, default=1200)
    p.add_argument("--cache-gb", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=5)
    p.add_argument("--smoke-val-every", type=int, default=5)
    p.add_argument("--stop-after", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
