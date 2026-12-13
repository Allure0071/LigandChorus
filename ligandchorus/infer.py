"""Unified parallel sequence-design CLI supporting LigandChorus V1, V2, V3, and V3-M5 checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data.features import load_record, structure_to_feature_dict
from .models.registry import BUILTIN_PRESETS, DecodingPreset, load_checkpoint, load_decoding_presets
from .records import RecordStore, find_entry
from .rl_rewards import tokens_to_sequence
from .sampling import sample as sample_v1

_DEFAULT_PRESET_BY_KIND = {
    "v2": "v23_m5_8p2",
    "v3_stage1": "v3_m5_fast_3p1",
    "v3_stage2": "v3_m5_fast_3p1",
}


def resolve_decoding_config(
    kind: str,
    preset_name: str | None,
    preset_config: Path | None,
    *,
    inside: float | None = None,
    outside: float | None = None,
    rounds: int | None = None,
    refine_rounds: int | None = None,
    remask_frac: float | None = None,
    shell_bonus: float | None = None,
    use_bf16: bool | None = None,
) -> DecodingPreset:
    """Resolve generation-aware decoding defaults, named preset, and explicit CLI overrides."""
    if kind == "v1" and preset_name is None:
        base = DecodingPreset(
            name="v1_e18_default",
            inside=0.29,
            outside=0.24,
            rounds=20,
            refine_rounds=0,
            remask_frac=0.0,
            shell_bonus=0.0,
            use_bf16=False,
        )
    else:
        presets = load_decoding_presets(preset_config)
        chosen = preset_name or _DEFAULT_PRESET_BY_KIND[kind]
        if chosen not in presets:
            raise ValueError(f"Unknown preset '{chosen}'. Available: {', '.join(sorted(presets))}")
        base = presets[chosen]

    return DecodingPreset(
        name=base.name,
        inside=base.inside if inside is None else inside,
        outside=base.outside if outside is None else outside,
        rounds=base.rounds if rounds is None else rounds,
        refine_rounds=base.refine_rounds if refine_rounds is None else refine_rounds,
        remask_frac=base.remask_frac if remask_frac is None else remask_frac,
        shell_bonus=base.shell_bonus if shell_bonus is None else shell_bonus,
        use_bf16=base.use_bf16 if use_bf16 is None else use_bf16,
        description=base.description,
        conf_mode=base.conf_mode,
        schedule=base.schedule,
        spatial_r_cut=base.spatial_r_cut,
        spatial_scope=base.spatial_scope,
        remask_mode=base.remask_mode,
        remask_no_repeat=base.remask_no_repeat,
        remask_spatial=base.remask_spatial,
        pocket_remask_bias=base.pocket_remask_bias,
    )


def infer_record(
    model,
    kind: str,
    record: dict,
    device: torch.device,
    preset: DecodingPreset,
    *,
    samples: int = 10,
    steps: int = 20,
    seed: int = 0,
    fixed_positions: list[int] | None = None,
    fixed_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample `[samples, L]` amino-acid token sequences for one structural record."""
    features = structure_to_feature_dict(record, device, include_ctx48=(kind == "v3_stage2"))
    if kind == "v1":
        return sample_v1(
            model,
            features,
            samples=samples,
            steps=steps,
            seed=seed,
            inside=preset.inside,
            outside=preset.outside,
        )

    mask = features["mask"]
    design = (mask.bool() & features["chain_mask"].bool()).clone()
    ft = fixed_tokens
    if fixed_positions:
        L = design.shape[1]
        valid_fixed = [int(p) for p in fixed_positions if 0 <= int(p) < L]
        if valid_fixed:
            design[:, valid_fixed] = False
            if ft is None:
                ft = features["S"]
    with torch.inference_mode():
        encoded = model.encode(features)
        kwargs = dict(
            samples=samples,
            inside=preset.inside,
            outside=preset.outside,
            rounds=preset.rounds,
            refine_rounds=preset.refine_rounds,
            remask_frac=preset.remask_frac,
            shell_bonus=preset.shell_bonus,
            seed=seed,
        )
        if kind in ("v3_stage1", "v3_stage2"):
            kwargs["use_bf16"] = preset.use_bf16
            kwargs["conf_mode"] = preset.conf_mode
            kwargs["schedule"] = preset.schedule
            kwargs["spatial_r_cut"] = preset.spatial_r_cut
            kwargs["spatial_scope"] = preset.spatial_scope
            kwargs["remask_mode"] = preset.remask_mode
            kwargs["remask_no_repeat"] = preset.remask_no_repeat
            kwargs["remask_spatial"] = preset.remask_spatial
            kwargs["pocket_remask_bias"] = preset.pocket_remask_bias
            if preset.spatial_r_cut > 0.0 or preset.remask_spatial:
                kwargs["ca_coords"] = features["X"][:, :, 1, :]
            if ft is not None:
                kwargs["fixed_tokens"] = ft
        return model.sample_v2(encoded, mask, design, **kwargs)


def write_fasta(path: Path, tokens_np: np.ndarray, prefix: str, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        for idx, row in enumerate(tokens_np):
            handle.write(f">{prefix}_sample_{idx:03d}\n{tokens_to_sequence(row)}\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Structural record (.npz)")
    source.add_argument("--manifest", type=Path, help="JSONL manifest containing a keyed structure")
    parser.add_argument("--key", help="Structure key in the manifest")
    parser.add_argument("--shard-root", type=Path, help="Directory for shard paths (defaults to manifest directory)")
    parser.add_argument("--weights", type=Path, required=True, help="LigandChorus checkpoint (.pt: v1/v2/v3/v3-m5)")
    parser.add_argument("--output", type=Path, required=True, help="Output path for sampled token array (.npy)")
    parser.add_argument("--fasta", type=Path, help="Optional FASTA output path for sampled amino-acid sequences")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--preset",
        help=f"Named decoding preset (built-ins: {', '.join(sorted(BUILTIN_PRESETS))})",
    )
    parser.add_argument("--preset-config", type=Path, help="Optional JSON file defining custom decoding presets")
    parser.add_argument("--steps", type=int, default=20, help="Decoding steps (V1/E18 checkpoints only)")
    parser.add_argument("--rounds", type=int, default=None, help="Iterative parallel unmasking rounds (V2/V3)")
    parser.add_argument("--refine-rounds", type=int, default=None, help="Confidence-guided remask polish rounds (V2/V3)")
    parser.add_argument("--remask-frac", type=float, default=None, help="Fraction remasked during polish (V2/V3)")
    parser.add_argument("--shell-bonus", type=float, default=None, help="Pocket scheduling priority bonus (V2/V3)")
    parser.add_argument("--inside-temperature", type=float, default=None, help="Active-pocket sampling temperature")
    parser.add_argument("--outside-temperature", type=float, default=None, help="Scaffold sampling temperature")
    bf16_grp = parser.add_mutually_exclusive_group()
    bf16_grp.add_argument("--bf16", dest="bf16", action="store_true", default=None, help="Enable CUDA BF16 autocast (V3)")
    bf16_grp.add_argument("--no-bf16", dest="bf16", action="store_false", help="Disable CUDA BF16 autocast (FP32)")
    parser.add_argument(
        "--fixed-positions",
        type=str,
        default=None,
        help="Comma-separated 0-based residue indices to lock during catalytic-site inpainting (V3)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.manifest and not args.key:
        parser.error("--manifest requires --key")
    if args.input and (args.key is not None or args.shard_root is not None):
        parser.error("--key and --shard-root require --manifest")

    device = torch.device(args.device)
    if args.input:
        record = load_record(args.input)
        prefix = args.input.stem
    else:
        entry = find_entry(args.manifest, args.key)
        record = RecordStore(args.manifest, args.shard_root).read(entry)
        prefix = args.key

    model, kind = load_checkpoint(args.weights, device)
    preset = resolve_decoding_config(
        kind,
        args.preset,
        args.preset_config,
        inside=args.inside_temperature,
        outside=args.outside_temperature,
        rounds=args.rounds,
        refine_rounds=args.refine_rounds,
        remask_frac=args.remask_frac,
        shell_bonus=args.shell_bonus,
        use_bf16=args.bf16,
    )
    fixed_pos = (
        [int(x.strip()) for x in args.fixed_positions.split(",") if x.strip()]
        if args.fixed_positions
        else None
    )
    tokens = infer_record(
        model,
        kind,
        record,
        device,
        preset,
        samples=args.samples,
        steps=args.steps,
        seed=args.seed,
        fixed_positions=fixed_pos,
    )
    tokens_np = tokens.cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if args.overwrite else "xb"
    with args.output.open(mode) as stream:
        np.save(stream, tokens_np, allow_pickle=False)
    if args.fasta is not None:
        write_fasta(args.fasta, tokens_np, prefix, overwrite=args.overwrite)
    print(
        f"Saved {args.samples} token sequences [{kind} | preset={preset.name} | "
        f"T={preset.inside}/{preset.outside}] to {args.output}"
    )


if __name__ == "__main__":
    main()
