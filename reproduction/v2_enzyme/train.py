"""Single-stage 80/20 mixed trainer for LigandChorus V2.1 (supports Plan A 5,044 & Enzyme Dataset V2)."""

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from reproduction.plan1_formal.run import DEVICE, PEER, dump, gpu, read
if str(PEER / "scripts") not in sys.path:
    sys.path.insert(0, str(PEER / "scripts"))
from reproduction.mixed_stage.mixer import QuotaCycleMixer
from reproduction.mixed_stage.train import append_jsonl, load_pool, select_smoke_subset
from reproduction.enzyme_dataset_v2.loader import load_v2_enzyme_pool
from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.train import training_features
from ligandchorus.validation import load_validation
from ligandchorus.v2_model import build_v2_model
from calibrate import digest, metrics as val_metrics


def git_commit_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def lr_lambda_factory(warmup_steps: int, total_steps: int, min_ratio: float = 0.1):
    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    return schedule


def compute_v2_loss(
    model,
    encoded,
    mask,
    native,
    valid,
    *,
    is_enzyme: bool,
    pocket_weight: float,
    label_smoothing: float,
    remask_train: bool,
    remask_prob: float,
    anisotropic_mask: bool,
    generator: torch.Generator,
):
    """Compute scaffold-first anisotropic masked CE (70%) or self-conditioned remask CE (30%)."""
    shell = encoded[4]  # [1, L] bool
    pos_w = torch.ones_like(valid, dtype=torch.float32)
    if is_enzyme and pocket_weight != 1.0:
        pos_w = torch.where(shell, torch.full_like(pos_w, pocket_weight), pos_w)

    do_remask = remask_train and (
        float(torch.rand((), device=DEVICE, generator=generator).item()) < remask_prob
    )

    if not do_remask:
        t_base = float(torch.rand((), device=DEVICE, generator=generator).item())
        use_aniso = (
            anisotropic_mask
            and model.use_vcb
            and bool((shell & valid).any())
            and (float(torch.rand((), device=DEVICE, generator=generator).item()) < 0.5)
        )
        if use_aniso:
            # V2.1 Scaffold-First anisotropic mask: reveal scaffold neighbors more often
            # so decoder masters pocket infilling given surrounding scaffold context.
            p_out = min(max(t_base + 0.15, 0.0), 1.0)
            p_shell = min(max(t_base - 0.15, 0.0), 1.0)
            p_keep = torch.where(shell, torch.full_like(pos_w, p_shell), torch.full_like(pos_w, p_out))
        else:
            p_keep = torch.full_like(pos_w, t_base)

        u = torch.rand(native.shape, device=DEVICE, generator=generator)
        keep = valid & (u < p_keep)
        masked = valid & ~keep
        if not bool(masked.any()):
            first_v = valid & (valid.long().cumsum(dim=1) == 1)
            masked = first_v
            keep = valid & ~masked
        noisy = native.masked_fill(~keep, model.mask_token)
        clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

        logits = model.decode(encoded, mask, noisy, clock).float()
        ce = F.cross_entropy(
            logits[masked], native[masked], reduction="none", label_smoothing=label_smoothing
        )
        w = pos_w[masked]
        return (ce * w).sum() / w.sum().clamp_min(1e-6), "mask"

    # Self-conditioned remask correction branch (matched to Pass 3/4 dense-context regime)
    t0 = 0.35 + 0.50 * float(torch.rand((), device=DEVICE, generator=generator).item())
    u0 = torch.rand(native.shape, device=DEVICE, generator=generator)
    keep0 = valid & (u0 < t0)
    masked0 = valid & ~keep0
    if not bool(masked0.any()):
        first_v = valid & (valid.long().cumsum(dim=1) == 1)
        masked0 = first_v
        keep0 = valid & ~masked0
    noisy0 = native.masked_fill(~keep0, model.mask_token)
    clock0 = keep0.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    with torch.no_grad():
        enc_det = tuple(x.detach() if torch.is_tensor(x) else x for x in encoded)
        logits0 = model.decode(enc_det, mask, noisy0, clock0).float()
        probs0 = logits0.softmax(dim=-1)
        samp_probs = (logits0 / 0.25).softmax(dim=-1)
        sampled0 = torch.multinomial(samp_probs[masked0], 1, generator=generator).flatten()
        cand = noisy0.clone()
        cand[masked0] = sampled0

        chosen_p = probs0.gather(-1, cand.clamp_max(19).unsqueeze(-1)).squeeze(-1)
        n_valid = int(valid.sum().item())
        r_frac = 0.15 + 0.25 * float(torch.rand((), device=DEVICE, generator=generator).item())
        k_remask = max(1, min(n_valid, int(round(n_valid * r_frac))))
        ranks = chosen_p.masked_fill(~valid, 2.0).argsort(dim=-1, descending=False, stable=True).argsort(dim=-1)
        to_remask = valid & (ranks < k_remask)
        noisy1 = cand.masked_fill(to_remask, model.mask_token)
        noisy1 = noisy1.masked_fill(~valid, model.mask_token)
        clock1 = (valid & ~to_remask).sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    logits1 = model.decode(encoded, mask, noisy1, clock1).float()
    ce_all = F.cross_entropy(
        logits1[valid], native[valid], reduction="none", label_smoothing=label_smoothing
    )
    branch_w = torch.where(to_remask[valid], 1.0, 0.3) * pos_w[valid]
    return (ce_all * branch_w).sum() / branch_w.sum().clamp_min(1e-6), "remask"


@torch.inference_mode()
def run_v2_validation(
    model,
    val_cases,
    val_seed: int,
    pairs,
    *,
    inside=0.18,
    outside=0.24,
    rounds=1,
    refine_rounds=0,
    remask_frac=0.20,
    shell_bonus=0.0,
):
    """Evaluate primary sampler, counterpart (1-shot or 4-pass), AND Oracle LOO on 128 val enzymes."""
    model.eval()
    is_primary_1shot = (rounds == 1 and refine_rounds == 0)
    per_struct, per_alt = [], []
    loo_scores = []
    for i, case in enumerate(val_cases):
        f = gpu(case.features)
        enc = model.encode(f)
        mask = f["mask"]
        design = mask.bool() & f["chain_mask"].bool()
        pred = model.sample_v2(
            enc, mask, design, samples=10,
            inside=inside, outside=outside,
            rounds=rounds, refine_rounds=refine_rounds,
            remask_frac=remask_frac, shell_bonus=shell_bonus,
            seed=val_seed + i,
        )
        if is_primary_1shot:
            pred_alt = model.sample_v2(
                enc, mask, design, samples=10,
                inside=inside, outside=outside,
                rounds=3, refine_rounds=1, remask_frac=0.20, shell_bonus=0.0,
                seed=val_seed + i,
            )
        else:
            pred_alt = model.sample_v2(
                enc, mask, design, samples=10,
                inside=inside, outside=outside,
                rounds=1, refine_rounds=0, shell_bonus=0.0,
                seed=val_seed + i,
            )
        chain_m = case.chain_mask[0].to(DEVICE)
        pocket_p = case.pocket_positions.to(DEVICE)
        per_struct.append(val_metrics(pred, f["S"], chain_m, pocket_p, pairs))
        per_alt.append(val_metrics(pred_alt, f["S"], chain_m, pocket_p, pairs))

        P = int(pocket_p.numel())
        native = f["S"]
        h_V, h_E, E_idx, vcb_emb, shell = enc
        t_val = max(int(chain_m.sum().item()) - 1, 0) / max(int(chain_m.sum().item()), 1)
        preds_chunks = []
        chunk = 16
        for s0 in range(0, P, chunk):
            s1 = min(P, s0 + chunk)
            k = s1 - s0
            sub_p = pocket_p[s0:s1]
            seq_loo = native.expand(k, -1).clone()
            seq_loo[:, ~chain_m.bool()] = model.mask_token
            seq_loo[torch.arange(k, device=DEVICE), sub_p] = model.mask_token
            enc_loo = (
                h_V.expand(k, *h_V.shape[1:]),
                h_E.expand(k, *h_E.shape[1:]),
                E_idx.expand(k, *E_idx.shape[1:]),
                vcb_emb.expand(k, *vcb_emb.shape[1:]) if vcb_emb is not None else None,
                shell.expand(k, *shell.shape[1:]),
            )
            t_loo = torch.full((k,), t_val, device=DEVICE)
            logits_loo = model.decode(enc_loo, mask.expand(k, -1), seq_loo, t_loo)
            preds_chunks.append(logits_loo[torch.arange(k, device=DEVICE), sub_p].argmax(-1))
        preds_loo = torch.cat(preds_chunks, dim=0)
        loo_scores.append(float((preds_loo == native[0, pocket_p]).float().mean().item()))

    model.train()
    if not model.unfreeze_encoder:
        model.ligandmpnn.eval()
    metric_names = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    med_primary = {k: median(r[k] for r in per_struct) for k in metric_names}
    mean_primary = {k: mean(r[k] for r in per_struct) for k in metric_names}
    med_alt = {k: median(r[k] for r in per_alt) for k in metric_names}
    mean_alt = {k: mean(r[k] for r in per_alt) for k in metric_names}
    return {
        "median": med_primary,
        "mean": mean_primary,
        "oneshot_median": med_primary if is_primary_1shot else med_alt,
        "oneshot_mean": mean_primary if is_primary_1shot else mean_alt,
        "fourpass_median": med_alt if is_primary_1shot else med_primary,
        "fourpass_mean": mean_alt if is_primary_1shot else mean_primary,
        "oracle_loo_pocket_median": median(loo_scores),
        "oracle_loo_pocket_mean": mean(loo_scores),
        "per_structure": per_struct,
    }


class MmapGeneralPool:
    """Zero-pickle, zero-OOM single-file memory-mapped loader for the 50k general pool."""

    def __init__(self, mmap_dir: Path, expected_sha256: str):
        import numpy as np
        self.np = np
        meta = read(mmap_dir / "general_50k_meta.json")
        if meta["manifest_sha256"] != expected_sha256:
            raise ValueError(
                f"Mmap manifest SHA-256 mismatch: {meta['manifest_sha256']} != {expected_sha256}"
            )
        self.keys = meta["keys"]
        idx = np.load(mmap_dir / "general_50k_meta.npz")
        self.offsets = idx["offsets"]
        self.Ls = idx["L"]
        self.As = idx["A"]
        self.mm = np.memmap(mmap_dir / "general_50k.bin", dtype=np.uint8, mode="r")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx: int):
        np = self.np
        pos = int(self.offsets[idx])
        L, A = int(self.Ls[idx]), int(self.As[idx])
        X = np.frombuffer(self.mm[pos : pos + L * 12 * 4], dtype="<f4").reshape(L, 4, 3).copy(); pos += L * 12 * 4
        S = np.frombuffer(self.mm[pos : pos + L * 4], dtype="<i4").astype(np.int64); pos += L * 4
        Y = np.frombuffer(self.mm[pos : pos + A * 3 * 4], dtype="<f4").reshape(A, 3).copy(); pos += A * 3 * 4
        Y_t = np.frombuffer(self.mm[pos : pos + A * 4], dtype="<i4").astype(np.int64); pos += A * 4
        rm = np.frombuffer(self.mm[pos : pos + L * 4], dtype="<f4").copy(); pos += L * 4
        cl = np.frombuffer(self.mm[pos : pos + L * 4], dtype="<i4").astype(np.int64); pos += L * 4
        rec = {"X": X, "S": S, "Y": Y, "Y_t": Y_t, "residue_mask": rm, "chain_labels": cl}

        class _Shim:
            def __init__(self, r):
                self._rec = r

            def read(self, _entry):
                return self._rec

        f = training_features(_Shim(rec), {"key": self.keys[idx]}, None)
        f["loss_mask"] = f["mask"].bool() & f["S"].ge(0) & f["S"].lt(20)
        f["key"] = self.keys[idx]
        return f


def save_v2_weights(model, path: Path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, tmp)
    tmp.replace(path)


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
    assert len(general_entries) == 50000

    # Load either Enzyme Dataset V2 (default when --enzyme-dataset-v2 given) or Plan A 5,044
    v2_strata = tuple(s.strip() for s in args.v2_strata.split(",") if s.strip()) or None
    v2_max_date = args.v2_max_release_date.strip() or None
    if args.enzyme_dataset_v2 is not None:
        v2_ds_json = args.enzyme_dataset_v2.resolve()
        enz_store, enzyme_entries, labels, _ = load_v2_enzyme_pool(
            v2_ds_json, strata=v2_strata, max_release_date=v2_max_date, verify_sha256=True
        )
        enzyme_source = {
            "kind": "enzyme_dataset_v2",
            "dataset_json": str(v2_ds_json),
            "dataset_json_sha256": digest(v2_ds_json),
            "strata": list(v2_strata) if v2_strata else None,
            "max_release_date": v2_max_date,
            "count": len(enzyme_entries),
        }
    else:
        enz_store = RecordStore(enzyme_combined, shard_root)
        enzyme_entries, labels = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
        assert len(enzyme_entries) == 5044
        enzyme_source = {
            "kind": "planA_5044",
            "enzyme_sha256": expected["structures"],
            "count": len(enzyme_entries),
        }

    # Strict PDB disjointness assertion between 50k general pool and enzyme pool
    gen_pdbs = {r["pdb_id"].lower() for r in general_entries}
    enz_pdbs = {r["pdb_id"].lower() for r in enzyme_entries}
    if not gen_pdbs.isdisjoint(enz_pdbs):
        overlap = sorted(gen_pdbs & enz_pdbs)[:10]
        raise ValueError(f"PDB overlap between general and enzyme pools: {overlap}")

    batch_size = cfg["batch_size"]
    total_steps = args.smoke_steps if args.smoke else args.steps
    val_every = args.smoke_val_every if args.smoke else args.validate_every
    ckpt_every = 1 if args.smoke else args.checkpoint_every
    milestones = (
        {total_steps}
        if args.smoke
        else {int(x) for x in args.milestones.split(",") if x.strip() and int(x) <= total_steps}
    )

    if args.smoke:
        general_entries = select_smoke_subset(general_entries, 16, include_max_context=True)
        enzyme_entries = select_smoke_subset(enzyme_entries, 8, include_max_context=False)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)

    torch.manual_seed(args.seed)
    model = build_v2_model(
        DEVICE,
        num_decoder_layers=args.decoder_layers,
        use_vcb=args.use_vcb,
        unfreeze_encoder=args.unfreeze_encoder,
        use_edge_update=args.use_edge_update,
        clean_residual=args.clean_residual,
        decoder_dropout=args.decoder_dropout,
        shell_cb_cutoff=args.shell_cb_cutoff,
        shell_cos_min=args.shell_cos_min,
        shell_ca_cutoff=5.0,
        grad_checkpoint_len=args.grad_checkpoint_len,
    )
    official = torch.load(encoder_weights, map_location="cpu", weights_only=True)["model_state_dict"]
    model.ligandmpnn.load_state_dict(official, strict=True)
    model.train()
    if not args.unfreeze_encoder:
        model.ligandmpnn.eval()

    param_groups = [{"params": model.decoder_parameters(), "lr": args.decoder_lr, "weight_decay": 0.01}]
    if args.unfreeze_encoder:
        param_groups.append({"params": model.encoder_parameters(), "lr": args.encoder_lr, "weight_decay": 0.01})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(args.warmup_steps, total_steps, min_ratio=0.1)
    )
    train_gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    mixer = QuotaCycleMixer(
        len(general_entries),
        len(enzyme_entries),
        batch_size=batch_size,
        general_slots=16,
        enzyme_slots=4,
        seed=args.seed,
    )

    n_enc_params = sum(p.numel() for p in model.encoder_parameters())
    n_dec_params = sum(p.numel() for p in model.decoder_parameters())
    protocol = {
        "kind": "ligandchorus_v2_2_clean_residual_80_20_mixed",
        "code_commit": git_commit_sha(),
        "dataset_name": ds_meta["name"],
        "general_sha256": expected["general"],
        "enzyme_source": enzyme_source,
        "encoder_sha256": expected["official_ligandmpnn"],
        "total_steps": total_steps,
        "batch_size": batch_size,
        "cycle_slots": {"general": 16, "enzyme": 4},
        "decoder_layers": args.decoder_layers,
        "use_vcb": bool(args.use_vcb),
        "unfreeze_encoder": bool(args.unfreeze_encoder),
        "use_edge_update": bool(args.use_edge_update),
        "clean_residual": bool(args.clean_residual),
        "decoder_dropout": args.decoder_dropout,
        "remask_train": bool(args.remask_train),
        "remask_prob": args.remask_prob,
        "anisotropic_mask": bool(args.anisotropic_mask),
        "anisotropic_direction": "scaffold_first" if args.anisotropic_mask else "none",
        "pocket_weight": args.pocket_weight,
        "label_smoothing": args.label_smoothing,
        "shell_cb_cutoff": args.shell_cb_cutoff,
        "shell_cos_min": args.shell_cos_min,
        "decoder_lr": args.decoder_lr,
        "encoder_lr": args.encoder_lr if args.unfreeze_encoder else 0.0,
        "warmup_steps": args.warmup_steps,
        "val_inside": args.val_inside,
        "val_outside": args.val_outside,
        "val_rounds": args.val_rounds,
        "val_refine_rounds": args.val_refine_rounds,
        "val_remask_frac": args.val_remask_frac,
        "val_shell_bonus": args.val_shell_bonus,
        "trainable_params": {"encoder": n_enc_params, "decoder": n_dec_params},
        "seed": args.seed,
        "smoke": bool(args.smoke),
    }

    best = {"score": -1.0, "step": 0, "oracle_loo": -1.0, "oneshot": -1.0}
    cumulative = {
        "draws": {"general": 0, "enzyme": 0},
        "supervised_residues": {"general": 0, "enzyme": 0},
    }
    saved_step = 0
    curve = []
    ckpt_path = out / "resume.pt"

    if args.resume:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state["protocol"] != protocol:
            raise ValueError("Resume protocol mismatch")
        saved_step = int(state["global_step"])
        best = state["best"]
        cumulative = state["cumulative"]
        mixer.load_state_dict(state["mixer"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        train_gen.set_state(state["train_gen"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], DEVICE)
        if (out / "validation_curve.json").is_file():
            curve = [r for r in read(out / "validation_curve.json") if r["step"] <= saved_step]
        del state
        print(json.dumps({"event": "resumed", "global_step": saved_step}), flush=True)

    dump(out / "protocol.json", protocol)

    gen_store = RecordStore(general_manifest, shard_root)
    if args.general_mmap is not None and not args.smoke:
        gen_pool = MmapGeneralPool(args.general_mmap.resolve(), expected["general"])
        del gen_store
        print(
            json.dumps(
                {
                    "event": "mmap_general_pool",
                    "structures": len(gen_pool),
                    "mmap_dir": str(args.general_mmap.resolve()),
                }
            ),
            flush=True,
        )
    else:
        gen_pool = load_pool(gen_store, general_entries, is_general=True, label_name="general")
        del gen_store

    enz_pool = load_pool(enz_store, enzyme_entries, labels=labels, is_general=False, label_name="enzyme")
    del enz_store

    # Validation panel always stays strictly on the frozen 128 Plan A enzyme validation set
    val_store = RecordStore(enzyme_combined, shard_root)
    full_planA_enz, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    val_cases = load_validation(val_panel, enzyme_combined, val_store, full_planA_enz)
    assert len(val_cases) == 128
    del val_store
    if args.smoke:
        val_cases = val_cases[:2]
    val_pairs = torch.triu_indices(10, 10, 1, device=DEVICE)

    pools = {"general": gen_pool, "enzyme": enz_pool}
    cache = OrderedDict()
    cache_bytes = 0
    cache_limit = args.cache_gb * 1024**3

    window = {"gen_sum": 0.0, "gen_n": 0, "enz_sum": 0.0, "enz_n": 0, "remask_n": 0}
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
            cpu = pools[group_name][idx]
            step_keys.append(f"{group_name}:{cpu['key']}")
            mask, native, valid = (cpu[k].to(DEVICE) for k in ("mask", "S", "loss_mask"))
            cumulative["draws"][group_name] += 1
            cumulative["supervised_residues"][group_name] += int(valid.sum().item())

            if not args.unfreeze_encoder:
                ck = (group_name, idx)
                if ck in cache:
                    rec, sz = cache.pop(ck)
                    cache[ck] = rec, sz
                    static_enc = tuple(t.to(DEVICE) for t in rec)
                else:
                    static_enc = model.encode_static(gpu(cpu))
                    rec = tuple(t.detach().cpu() for t in static_enc)
                    sz = sum(t.numel() * t.element_size() for t in rec)
                    while cache and cache_bytes + sz > cache_limit:
                        cache_bytes -= cache.popitem(last=False)[1][1]
                    if sz <= cache_limit:
                        cache[ck] = rec, sz
                        cache_bytes += sz
                encoded = model.apply_vcb(static_enc)
            else:
                encoded = model.encode(gpu(cpu))

            loss, branch = compute_v2_loss(
                model,
                encoded,
                mask,
                native,
                valid,
                is_enzyme=(group_name == "enzyme"),
                pocket_weight=args.pocket_weight,
                label_smoothing=args.label_smoothing,
                remask_train=args.remask_train,
                remask_prob=args.remask_prob,
                anisotropic_mask=args.anisotropic_mask,
                generator=train_gen,
            )
            (loss / batch_size).backward()
            lv = float(loss.detach().item())
            total_loss += lv / batch_size
            if group_name == "general":
                window["gen_sum"] += lv
                window["gen_n"] += 1
            else:
                window["enz_sum"] += lv
                window["enz_n"] += 1
            if branch == "remask":
                window["remask_n"] += 1
            del encoded, loss, mask, native, valid

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

        if args.smoke or step == 1 or step % args.log_every == 0 or step == stop_step:
            elapsed = time.monotonic() - start
            done = step - saved_step
            rec = {
                "event": "update",
                "global_step": step,
                "loss": round(total_loss, 5),
                "lr_dec": optimizer.param_groups[0]["lr"],
                "lr_enc": optimizer.param_groups[1]["lr"] if args.unfreeze_encoder else 0.0,
                "window_loss": {
                    "general": round(window["gen_sum"] / window["gen_n"], 5) if window["gen_n"] else None,
                    "enzyme": round(window["enz_sum"] / window["enz_n"], 5) if window["enz_n"] else None,
                },
                "window_remask_samples": window["remask_n"],
                "cumulative_draws": dict(cumulative["draws"]),
                "cumulative_supervised_residues": dict(cumulative["supervised_residues"]),
                "cache_gb": round(cache_bytes / 1024**3, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1024**3, 2),
                "elapsed_seconds": round(elapsed, 2),
                "steps_per_sec": round(done / max(elapsed, 1e-6), 3),
            }
            if args.smoke:
                rec["batch_keys"] = step_keys
            append_jsonl(train_log, rec)
            print(json.dumps(rec), flush=True)
            window = {"gen_sum": 0.0, "gen_n": 0, "enz_sum": 0.0, "enz_n": 0, "remask_n": 0}

        need_val = (step % val_every == 0) or (step == total_steps)
        need_ms = step in milestones
        need_ckpt = (step % ckpt_every == 0) or need_val or need_ms or (step == stop_step)

        if need_val:
            with torch.random.fork_rng(devices=[DEVICE]):
                vres = run_v2_validation(
                    model,
                    val_cases,
                    cfg["validation_seed"],
                    val_pairs,
                    inside=args.val_inside,
                    outside=args.val_outside,
                    rounds=args.val_rounds,
                    refine_rounds=args.val_refine_rounds,
                    remask_frac=args.val_remask_frac,
                    shell_bonus=args.val_shell_bonus,
                )
            med_p = vres["median"]["pocket_recovery"]
            loo_p = vres["oracle_loo_pocket_median"]
            os_p = vres["oneshot_median"]["pocket_recovery"]
            if med_p > best["score"]:
                best = {"score": med_p, "step": step, "oracle_loo": loo_p, "oneshot": os_p}
                save_v2_weights(model, out / "v2_best.pt")
            entry = {
                "step": step,
                "pocket_recovery": med_p,
                "median": vres["median"],
                "mean": vres["mean"],
                "oneshot_median": vres["oneshot_median"],
                "oneshot_mean": vres["oneshot_mean"],
                "fourpass_median": vres["fourpass_median"],
                "fourpass_mean": vres["fourpass_mean"],
                "oracle_loo_pocket_median": loo_p,
                "oracle_loo_pocket_mean": vres["oracle_loo_pocket_mean"],
            }
            curve.append(entry)
            dump(out / "validation_curve.json", curve)
            dump(out / "selection.json", best)
            dump(out / f"validation_{step}.json", {**entry, "per_structure": vres["per_structure"]})
            vsum = {"event": "validation", **entry, "best": best}
            append_jsonl(val_log, vsum)
            print(json.dumps(vsum), flush=True)

        if need_ms:
            save_v2_weights(model, out / f"v2_step{step}.pt")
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
        if not args.unfreeze_encoder and not enc_unchanged:
            raise RuntimeError("Frozen encoder weights changed unexpectedly!")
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
                "best": best,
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
    p.add_argument("--dataset", type=Path, default=Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129"))
    p.add_argument("--enzyme-dataset-v2", type=Path, default=None, help="Optional dataset_v2.json to replace Plan A 5,044 enzyme pool")
    p.add_argument("--v2-max-release-date", type=str, default="2025-07-31", help="Max release date when using --enzyme-dataset-v2 (empty for all 8,487)")
    p.add_argument("--v2-strata", type=str, default="", help="Optional comma-separated strata filter (e.g. organic_ligand)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=125000)
    p.add_argument("--validate-every", type=int, default=5000)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--milestones", type=str, default="40000,75000,100000,125000")
    p.add_argument("--decoder-layers", type=int, default=4)
    p.add_argument("--use-vcb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--unfreeze-encoder", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-edge-update", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--clean-residual", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--decoder-dropout", type=float, default=0.0)
    p.add_argument("--remask-train", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--anisotropic-mask", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--remask-prob", type=float, default=0.30)
    p.add_argument("--pocket-weight", type=float, default=1.5)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--shell-cb-cutoff", type=float, default=6.5)
    p.add_argument("--shell-cos-min", type=float, default=-0.1)
    p.add_argument("--decoder-lr", type=float, default=1.5e-4)
    p.add_argument("--encoder-lr", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--val-inside", type=float, default=0.18)
    p.add_argument("--val-outside", type=float, default=0.24)
    p.add_argument("--val-rounds", type=int, default=3)
    p.add_argument("--val-refine-rounds", type=int, default=1)
    p.add_argument("--val-remask-frac", type=float, default=0.20)
    p.add_argument("--val-shell-bonus", type=float, default=0.0)
    p.add_argument("--grad-checkpoint-len", type=int, default=1200)
    p.add_argument("--cache-gb", type=float, default=32.0)
    p.add_argument("--general-mmap", type=Path, default=None, help="Optional single-file mmap directory for 50k general pool (zero-pickle, zero-OOM)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=5)
    p.add_argument("--smoke-val-every", type=int, default=2)
    p.add_argument("--stop-after", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
