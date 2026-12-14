"""Unified LigandChorus model family (V1, V2, V3 Stage 1/2/M5) and checkpoint registry."""

from ..model import StructAwareFlowModel, build_model
from ..v2_model import EdgeUpdateLayer, LigandChorusV2, build_v2_model, virtual_cb_geometry
from .potts import (
    GraphPottsHead,
    compute_potts_energy,
    potts_composite_loss,
    potts_pseudolikelihood,
    sample_potts_dlmc,
)
from .registry import (
    BUILTIN_PRESETS,
    DecodingPreset,
    detect_checkpoint_kind,
    load_checkpoint,
    load_decoding_presets,
    sha256_file,
    verify_encoder_frozen,
)
from .v3 import (
    CatalyticShellAdapter,
    LigandChorusV3,
    LigandChorusV3Base,
    build_v3_stage1_model,
    build_v3_stage2_model,
    encode_stage2,
)

__all__ = [
    "BUILTIN_PRESETS",
    "CatalyticShellAdapter",
    "DecodingPreset",
    "EdgeUpdateLayer",
    "GraphPottsHead",
    "LigandChorusV2",
    "LigandChorusV3",
    "LigandChorusV3Base",
    "StructAwareFlowModel",
    "build_model",
    "build_v2_model",
    "build_v3_stage1_model",
    "build_v3_stage2_model",
    "compute_potts_energy",
    "detect_checkpoint_kind",
    "encode_stage2",
    "load_checkpoint",
    "load_decoding_presets",
    "potts_composite_loss",
    "potts_pseudolikelihood",
    "sample_potts_dlmc",
    "sha256_file",
    "verify_encoder_frozen",
    "virtual_cb_geometry",
]
