"""Unified checkpoint loader, decoding presets, and encoder-freeze verification."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import torch

from ..model import StructAwareFlowModel, build_model as build_v1_model
from ..v2_model import LigandChorusV2, build_v2_model
from .v3 import CatalyticShellAdapter, LigandChorusV3, build_v3_stage1_model


@dataclass(frozen=True)
class DecodingPreset:
    name: str
    inside: float
    outside: float
    rounds: int
    refine_rounds: int
    remask_frac: float = 0.20
    shell_bonus: float = 0.0
    use_bf16: bool = False
    description: str = ""


BUILTIN_PRESETS: dict[str, DecodingPreset] = {
    "v3_m5_fast_3p1": DecodingPreset(
        name="v3_m5_fast_3p1", inside=0.28, outside=0.38, rounds=3, refine_rounds=1,
        shell_bonus=0.0, use_bf16=True,
        description="V3-M5 On-Policy fast BF16 mode (8.18x AR, Boltz-2 HoloPass 57.1%)",
    ),
    "v3_m5_strict_3p1": DecodingPreset(
        name="v3_m5_strict_3p1", inside=0.30, outside=0.36, rounds=3, refine_rounds=1,
        shell_bonus=0.0, use_bf16=True,
        description="V3-M5 On-Policy strict 1:1 AR-diversity matched fast mode (test140 70.59%, Boltz-2 42.9%)",
    ),
    "v3_m5_balanced_5p1": DecodingPreset(
        name="v3_m5_balanced_5p1", inside=0.24, outside=0.34, rounds=5, refine_rounds=1,
        shell_bonus=-0.15, use_bf16=True,
        description="V3-M5 balanced BF16 mode (5.82x AR)",
    ),
    "v3_m5_co_5p1": DecodingPreset(
        name="v3_m5_co_5p1", inside=0.26, outside=0.34, rounds=5, refine_rounds=1,
        shell_bonus=0.0, use_bf16=True,
        description="V3-M5 co-generation 5+1 BF16 mode with >AR diversity (6.17x AR, post-LMPNN 56.51%, Protenix-ISM physStrict 52.42%)",
    ),
    "v3_m5_prec_8p2": DecodingPreset(
        name="v3_m5_prec_8p2", inside=0.22, outside=0.32, rounds=8, refine_rounds=2,
        shell_bonus=-0.15, use_bf16=True,
        description="V3-M5 precision BF16 mode (3.69x AR, Apo ESMFold scRMSD 2.202A / Strict 65.60%)",
    ),
    "v3_m5_strict_8p2": DecodingPreset(
        name="v3_m5_strict_8p2", inside=0.24, outside=0.32, rounds=8, refine_rounds=2,
        shell_bonus=-0.15, use_bf16=True,
        description="V3-M5 precision mode strictly calibrated to val128 AR diversity (scRMSD 2.205A / pktL 1.026A)",
    ),
    "v3_m5_warm_8p2": DecodingPreset(
        name="v3_m5_warm_8p2", inside=0.26, outside=0.32, rounds=8, refine_rounds=2,
        shell_bonus=-0.15, use_bf16=True,
        description="V3-M5 precision mode with >AR diversity (Protenix-ISM pktG 1.344A / ligC<=3A 60.48% / physStrict 56.45%, metal 88.33%)",
    ),
    "v3_m5_co_8p2": DecodingPreset(
        name="v3_m5_co_8p2", inside=0.26, outside=0.32, rounds=8, refine_rounds=2,
        shell_bonus=0.0, use_bf16=True,
        description="V3-M5 co-generation 8+2 mode with >AR diversity (Protenix-ISM scTM 0.9267 / scRMSD 1.999A / ipTM 0.7544 / post-LMPNN 57.44%)",
    ),
    "v23_m5_8p2": DecodingPreset(
        name="v23_m5_8p2", inside=0.31, outside=0.46, rounds=8, refine_rounds=2,
        shell_bonus=-0.15, use_bf16=False,
        description="V2.3-M5 lightweight mode (7.77x AR, Boltz-2 ipTM 0.807 / HoloPass 53.6%)",
    ),
}


def load_decoding_presets(config_path: str | Path | None = None) -> dict[str, DecodingPreset]:
    presets = dict(BUILTIN_PRESETS)
    if config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        for name, cfg in raw.items():
            presets[name] = DecodingPreset(name=name, **cfg)
    return presets


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_checkpoint_kind(payload: Mapping) -> str:
    """Inspect a loaded checkpoint dictionary once at the boundary to identify model generation."""
    if "model" in payload and "adapter" in payload:
        return "v3_stage2"
    if "model" in payload and "potts_cfg" in payload:
        return "v3_stage1"
    sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    keys = set(sd.keys())
    if "enc_v_proj.0.weight" in keys:
        return "v3_stage1"
    if any(k.startswith(("vcb_mlp.", "edge_updates.")) for k in keys):
        return "v2"
    return "v1"


def load_checkpoint(
    ckpt_path: str | Path,
    device,
) -> tuple[LigandChorusV3 | LigandChorusV2 | StructAwareFlowModel, str]:
    """Auto-detect and load any LigandChorus checkpoint (`v1`, `v2`, `v3_stage1`, `v3_stage2`)."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    kind = detect_checkpoint_kind(payload)

    if kind == "v3_stage2":
        model_sd = payload["model"]
        adapter_sd = payload["adapter"]
        hidden_dim = int(model_sd["W_out.weight"].shape[1])
        n_layers = sum(1 for k in model_sd if k.startswith("decoder_layers.") and k.endswith(".W1.weight"))
        potts_cfg = payload.get("potts_cfg")
        use_potts = potts_cfg is not None or "potts_head.log_scale" in model_sd
        potts_kw = {}
        if use_potts:
            if potts_cfg is not None:
                potts_kw = {
                    "use_potts": True,
                    "k_potts": int(potts_cfg["k_potts"]),
                    "potts_factors": int(potts_cfg["num_factors"]),
                    "potts_edge_dim": int(potts_cfg["edge_dim"]),
                }
            else:
                num_classes = int(model_sd["W_out.weight"].shape[0])
                potts_kw = {
                    "use_potts": True,
                    "k_potts": 24,
                    "potts_factors": int(model_sd["potts_head.W_J_left.weight"].shape[0]) // num_classes,
                    "potts_edge_dim": int(model_sd["potts_head.edge_proj.0.weight"].shape[0]),
                }
        base = build_v3_stage1_model(
            device, None, enc_dim=128, hidden_dim=hidden_dim, num_decoder_layers=n_layers,
            use_vcb=("vcb_mlp.0.weight" in model_sd),
            use_edge_update=any(k.startswith("edge_updates.") for k in model_sd),
            **potts_kw,
        )
        base.load_state_dict(model_sd, strict=True)
        adapter_cfg = payload.get("adapter_cfg")
        reuse_layers = tuple(adapter_cfg["reuse_layers"]) if adapter_cfg is not None else ()
        adapter = CatalyticShellAdapter(hidden_dim=hidden_dim, n_heads=4, reuse_layers=reuse_layers).to(device)
        adapter.load_state_dict(adapter_sd, strict=True)
        model = LigandChorusV3(base, adapter).to(device).eval()
        return model, kind

    sd = payload["model"] if ("model" in payload and "potts_cfg" in payload) else (payload["model_state_dict"] if "model_state_dict" in payload else payload)
    if kind == "v3_stage1":
        hidden_dim = int(sd["W_out.weight"].shape[1])
        n_layers = sum(1 for k in sd if k.startswith("decoder_layers.") and k.endswith(".W1.weight"))
        potts_cfg = payload.get("potts_cfg")
        use_potts = potts_cfg is not None or "potts_head.log_scale" in sd
        potts_kw = {}
        if use_potts:
            if potts_cfg is not None:
                potts_kw = {
                    "use_potts": True,
                    "k_potts": int(potts_cfg["k_potts"]),
                    "potts_factors": int(potts_cfg["num_factors"]),
                    "potts_edge_dim": int(potts_cfg["edge_dim"]),
                }
            else:
                num_classes = int(sd["W_out.weight"].shape[0])
                potts_kw = {
                    "use_potts": True,
                    "k_potts": 24,
                    "potts_factors": int(sd["potts_head.W_J_left.weight"].shape[0]) // num_classes,
                    "potts_edge_dim": int(sd["potts_head.edge_proj.0.weight"].shape[0]),
                }
        base = build_v3_stage1_model(
            device, None, enc_dim=128, hidden_dim=hidden_dim, num_decoder_layers=n_layers,
            use_vcb=("vcb_mlp.0.weight" in sd),
            use_edge_update=any(k.startswith("edge_updates.") for k in sd),
            **potts_kw,
        )
        base.load_state_dict(sd, strict=True)
        return LigandChorusV3(base, None).to(device).eval(), kind

    if kind == "v2":
        hidden_dim = int(sd["W_out.weight"].shape[1])
        n_layers = sum(1 for k in sd if k.startswith("decoder_layers.") and k.endswith(".W1.weight"))
        clean_res = "self_seq_norm.weight" not in sd
        model = build_v2_model(
            device,
            hidden_dim=hidden_dim,
            num_decoder_layers=n_layers,
            use_vcb=("vcb_mlp.0.weight" in sd),
            use_edge_update=any(k.startswith("edge_updates.") for k in sd),
            clean_residual=clean_res,
        )
        model.load_state_dict(sd, strict=True)
        return model.eval(), kind

    model = build_v1_model(device)
    model.load_state_dict(sd, strict=True)
    return model.eval(), "v1"


def verify_encoder_frozen(model, reference_encoder: str | Path | Mapping[str, torch.Tensor]) -> bool:
    """Assert bitwise equality of `model.ligandmpnn` against an official reference encoder state."""
    if isinstance(reference_encoder, (str, Path)):
        raw = torch.load(reference_encoder, map_location="cpu", weights_only=True)
        ref_sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
    else:
        ref_sd = reference_encoder
    cur_sd = model.ligandmpnn.state_dict()
    if set(cur_sd.keys()) != set(ref_sd.keys()):
        return False
    return all(torch.equal(cur_sd[k].detach().cpu(), ref_sd[k].detach().cpu()) for k in ref_sd)
