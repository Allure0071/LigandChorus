# LigandChorus Engineering & Architecture Guide

[← Home](README.md) · [Documentation](README.md#docs)

[Model versions](docs/MODEL_VERSIONS.md) · [Dataset scope](reproduction/dataset_v4_1/README.md)

> **V4.1 update** Dev-141 is retired from routine evaluation. The EnzBench-Dev references below document the historical workflow.

This document defines the package layout, architectural invariants, checkpoint contracts, and end-to-end training/inference/evaluation pipeline for **LigandChorus v3.0**.

## 1. Repository Layout

```text
LigandChorus/
├── ligandchorus/               # Core installable Python package
│   ├── __init__.py             # Public top-level API
│   ├── infer.py                # Unified CLI (v1 / v2 / v3_stage1 / v3_stage2 / v3_m5)
│   ├── data/
│   │   ├── features.py         # Vectorized ctx=25 & ctx=48 feature builders, NPZ loader
│   │   └── mmap_dataset.py     # Flat-binary low-RAM MmapPool (Clean Plan A & Enzyme V3)
│   ├── models/
│   │   ├── v3.py               # LigandChorusV3Base, CatalyticShellAdapter, LigandChorusV3
│   │   └── registry.py         # Checkpoint auto-detection, DecodingPreset, freeze verifier
│   ├── post_training/
│   │   └── qm_dpo.py           # Pareto conflict gate, pocket-masked QM-DPO, ThermoMPNN hinge
│   ├── evaluation/
│   │   └── metrics.py          # Recovery/diversity, Kabsch RMSD/TM-score, paired bootstrap
│   ├── _vendor/                # Vendored LigandMPNN ProteinMPNN / DecLayer + MIT license
│   └── {model,v2_model,features,records,sampling,grpo,rl_rewards,benchmark,validation,train}.py
│                               # Stable modules & compatibility shims preserving reproduction/
├── configs/                    # Pure JSON declarative protocol & decoding configs
│   ├── decoding_presets.json   # Verified V2.3 & V3-M5 BF16/FP32 decoding schedules
│   ├── v3_stage1.json          # Stage 1: 192d x 6L General Parallel Base (0 enzymes)
│   ├── v3_stage2.json          # Stage 2: CatalyticShellAdapter + 2A/2B curriculum
│   └── v3_m5_onpolicy.json     # Stage 3: M5 Pareto-Spatial EvoRL + OrbQM-DPO co-training
├── scripts/                    # Clean, path-agnostic CLI runners (zero hardcoded paths)
│   ├── train_v3_m5.py          # Stage 3 M5 post-training entrypoint
│   ├── eval_panel.py           # Panel sequence recovery, diversity & latency evaluator
│   ├── eval_enzbench_dev_3d.py # Unified EnzBench-Dev seq/metal + Protenix-Mini-ISM evaluator
│   ├── eval_enzbench_dev_5judge.py # EnzBench-Dev 25-enzyme 5-judge Evo+Thermo+OrbMol audit
│   ├── eval_external_baselines_dev.py # External baselines (LASErMPNN & ADFLIP) on EnzBench-Dev
│   ├── eval_pareto_temp_sweep.py # Multi-temperature diversity-vs-quality Pareto sweep
│   ├── build_mcsa_motifs.py    # EMBL-EBI M-CSA + UniProt ACT_SITE catalytic residue mapper
│   ├── eval_road_a_v31_audit.py # Road A Eval v3.1 heavy-atom ligRMSD, clash, multi-ligand & M-CSA audit
│   └── eval_road_b1_inpainting.py # Road B-1 catalytic-site inpainting benchmark (7 models, Protenix 3D & delta_inpaint)
├── docs/                       # Evaluation protocol (Road A) and Road B inpainting/RFD3 plan
│   ├── EVALUATION_PROTOCOL.md  # Eval v4.0 authoritative dual-referee rules (Protenix-Mini-ISM + SimpleFold2-850M)
│   └── ROAD_B_CATALYTIC_INPAINTING_PLAN.md # Road B catalytic-site inpainting & RFD3 deaminase MD/QM plan
├── tests/                      # Deterministic offline pytest suite (CPU & optional CUDA)
└── reproduction/               # Immutable historical paper & experiment archive
```

## 2. Three-Stage Decoupled Pipeline

![V3-M5 inference and training](assets/v3-overview-en.svg)

[中文架构图](assets/v3-overview-zh.svg) · [Model card](MODEL_CARD.md) · [Original diagram with historical benchmark annotations](assets/ligandchorus_v3_architecture.png)

```mermaid
flowchart LR
    ENC["Frozen LigandMPNN Encoder\n128d, native ctx=25, 0 trainable params"]
    S1["Stage 1: LigandChorusV3Base\n192d x 6L Clean-Residual + EdgeUpdate\nClean Plan A (48,485 non-enzymes, 125k steps)"]
    S2["Stage 2: CatalyticShellAdapter\nZero-init 48-atom shell-gated cross-attn (306K)\nPhase 2A (35k Enzyme V3) -> Phase 2B (15k Tier-1)"]
    S3["Stage 3: M5 Pareto-Spatial Post-Train\nFull-chain Mode-B EvoRL x ThermoMPNN hinge\n+ Pocket-masked 5-modality OrbQM-DPO"]
    INF["Unified Inference CLI\nligandchorus-infer / --preset\nBF16 parallel decoding (3+1 / 5+1 / 8+2)"]
    EVAL["4-Axis Evaluation\n1. EnzBench-Dev Seq & Metal H/C/D/E\n2. 5-Judge Evo+QM\n3. True-Holo Protenix-Mini-ISM (-e 5)\n4. RTX 5090 timing · AR FP32 vs V3-M5 BF16"]

    ENC --> S1 --> S2 --> S3 --> INF --> EVAL
```

The [historical timing comparison](RESULTS.md) uses different numerical precisions on the same GPU. Its 3.84× ratio includes both model and precision effects.

## 3. Architectural Invariants

1. **Bitwise Frozen Official Encoder (`ctx=25`)**:
   - Across V1, V2, V3 Stage 1, V3 Stage 2, and V3-M5, `model.ligandmpnn` stays in `.eval()` with `requires_grad = False`.
   - `verify_encoder_frozen(model, reference)` asserts exact bitwise equality (`torch.equal`) before and after training.
2. **Stage-2 Step-0 Identity & Non-Shell Zero Leakage**:
   - `CatalyticShellAdapter.gate` is initialized to exact `0.0`, guaranteeing Step-0 bitwise equivalence between Stage 2 and Stage 1.
   - `CatalyticShellAdapter.forward` indexes strictly `shell[0].nonzero()` (`virtual_cb_geometry` active-site shell), so non-shell residues (`shell == False`) receive **zero** perturbation from 48-atom ligand features (`Δh_V = 0.0`).
3. **Spatial Decoupling in Stage-3 M5**:
   - **Pocket (`shell_positions`)**: Pareto-gated (`dG_gain >= 2.0`, `pocket_dth_sum >= -1.5`, `pocket_dvg >= -0.25`) pocket-masked OrbQM-DPO updates `CatalyticShellAdapter` (`lr_adapter = 2e-5`) and pocket decoder representations.
   - **Full Chain**: Online Mode-B 4-judge EvoRL (`0.35 VespaG + 0.50 ProSST + 0.15 ESM3`) modulated by group-median-centered ThermoMPNN-2025 `sum(-ddG)` hinge (`floor=-2.0`, `scale=3.0`, `min_gate=0.25`), anchored by Schulman `k3` KL (`kl_beta = 0.06`) and Clean Plan A SFT replay (`0.25`).
4. **Sealed Temporal Blind-Test Discipline**:
   - All training pools enforce `max_release_date <= 2025-07-31`.
   - `EnzBench-Blind` (65 post-2025-08 families) remains strictly sealed outside all tuning, calibration, and post-training workflows.

## 4. Checkpoint Auto-Detection Contract

`ligandchorus.load_checkpoint(path, device)` inspects keys once at the loading boundary and returns `(model, kind)`:

| `kind` | Saved Format | Returned Class |
| :--- | :--- | :--- |
| `"v1"` | Flat `StructAwareFlowModel` state dict | `StructAwareFlowModel` |
| `"v2"` | Flat state dict containing `vcb_mlp.*` / `edge_updates.*` | `LigandChorusV2` |
| `"v3_stage1"` | Flat state dict containing `enc_v_proj.0.weight` | `LigandChorusV3(base, adapter=None)` |
| `"v3_stage2"` | `{"model": base_sd, "adapter": adapter_sd}` (Stage 2 & V3-M5) | `LigandChorusV3(base, adapter)` |

## 5. Decoding Presets (`configs/decoding_presets.json`)

| Preset | Schedule | `T_in / T_out` | `shell_bonus` | Precision | Target Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v3_m5_fast_3p1` | `3+1` | `0.28 / 0.38` | `0.00` | BF16 | Best True-Holo Boltz-2 (`57.1%` HoloPass) & `8.18×` AR speed |
| `v3_m5_strict_3p1` | `3+1` | `0.30 / 0.36` | `0.00` | BF16 | Strict 1:1 AR-diversity matched fast mode |
| `v3_m5_balanced_5p1` | `5+1` | `0.24 / 0.34` | `-0.15` | BF16 | Balanced throughput (`5.82×` AR) & accuracy |
| `v3_m5_co_5p1` | `5+1` | `0.26 / 0.34` | `0.00` | BF16 | Co-generation `5+1` `>AR` diversity (`17.57%/23.86%`, `6.17×` AR, `post-LMPNN 56.51%`, `physStrict 52.42%`) |
| `v3_m5_prec_8p2` | `8+2` | `0.22 / 0.32` | `-0.15` | BF16 | Best Apo ESMFold (`2.202 Å` scRMSD / `65.60%` Strict) |
| `v3_m5_strict_8p2` | `8+2` | `0.24 / 0.32` | `-0.15` | BF16 | Strict `val128` diversity-aligned (`max_gap 0.51 pp`, Apo `2.205 Å` / `pktL 1.026 Å`) |
| `v3_m5_warm_8p2` | `8+2` | `0.26 / 0.32` | `-0.15` | BF16 | `>AR` diversity (`17.07%/22.88%`), best pocket/ligand (`pktG 1.344 Å`, `pktL 0.788 Å`, `ligC≤3Å 60.48%`, `physStrict 56.45%`, metal `88.33%`) |
| `v3_m5_co_8p2` | `8+2` | `0.26 / 0.32` | `0.00` | BF16 | Co-generation `>AR` diversity (`17.24%/22.78%`), best full-chain Holo (`scTM 0.9267`, `scRMSD 1.999 Å`, `ipTM 0.7544`, `post-LMPNN 57.44%`) |
| `v23_m5_8p2` | `8+2` | `0.31 / 0.46` | `-0.15` | FP32 | Legacy lightweight V2.3-M5 checkpoint (`7.77×` AR) |

## 6. Verification & Testing

The [publication and packaging checks](CONTRIBUTING.md) do not run the model test suite. The separate test command is

```sh
pytest -v
```

Coverage spans vectorized feature parity, empty-ligand (`A=0`) edge safety, `MmapPool` temporal filtering & Tier-2 jitter, Stage-2 Step-0 identity and non-shell zero-leakage, checkpoint roundtrip across all 4 generations, GRPO/QM-DPO gradient flow with bitwise frozen encoder guarantees, SE(3)-invariant Kabsch RMSD/TM-score, and end-to-end `ligandchorus.infer` CLI execution.
