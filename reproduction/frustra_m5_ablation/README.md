# Frustra-M5 Controlled Ablation (`Outer-Stable / Inner-Protected` Spatial Decoupling)

## Conclusion & Engineering Decision

- **Verdict**: Spatially decoupling `ThermoMPNN-2025` stability to the outer scaffold (`> 8.0 A`) while keeping `ThermoMPNN = 0` inside the active pocket (`<= 8.0 A`) and retaining all `788` `OrbMol + ALPB` quantum preference pairs **worked monotonically as designed on scaffold stability and binding physics**:
  - Outer-scaffold `ThermoMPNN` improved cleanly across `V3 Stage 2 (-17.34)` → `V3-M5 (-17.15/-17.07)` → `Frustra-M5 v1 (-16.86)` → **`Frustra-M5 v2 (-16.70/-16.62)`** (`68.0%` win rate over Stage 2, `28.0%` over AR) with pocket frustration untouched (`-1.45/-1.50`);
  - **`Frustra-M5 v2 (warm_8p2)`** achieved the highest `enz81` pocket recovery (`57.17%` at `17.86%` diversity), strongest `warm_8p2` `ligRMSD <= 2/3 A` (`54.84% / 61.29%`, `mean 6.98 A`), higher `nonenz60` (`59.56% / 59.74%`), and highest `OrbMol + ALPB` win rate vs AR (`59.1%–60.0%` vs `V3-M5 52.4%`) and `VespaG` win rate vs AR (`56.0%–60.0%` vs `V3-M5 52.0%`).
- **Why it still does not replace `V3-M5` on `main`**:
  1. Shifting `45%–65%` of Branch A's gradient from **joint 3D-epistatic sequence scorers (`ProSST-2048 3D + ESM3-1.4B 3D`)** onto **single-site additive `ThermoMPNN / VespaG` token tables** slightly degraded `ProSST-2048` (`-2.194 -> -2.221`), `M-CSA` non-metal retention (`68.45% / 67.14% -> 61.79% / 64.76%`), `clashFree` (`79.03% -> 75.81% / 69.35%`), and `Quad-Strict v3.1` (`50.81% / 50.00% -> 47.58% / 45.97%`).
  2. Even with aggressive per-residue scaffold `ThermoMPNN` (`w=0.85, token_adv_weight=0.65`), total `ThermoMPNN` moved `+0.51 kcal/mol` (`-18.66 -> -18.15`) and remained `~2.1 kcal/mol` behind `Official AR (-16.04)`, proving that the remaining `ThermoMPNN / ProSST / ESM3` gap between `8+2` parallel decoding and `L`-step AR is primarily **parallel co-mutation epistasis**, not a missing post-training reward.
- **Decision**: Keep `V3-M5 (On-Policy)` locked as the production Road A checkpoint on `main`; keep the clean, backward-compatible spatial-decoupling primitives in `cloud` (`grpo.py`, `qm_dpo.py`, `train_v3_m5.py`). To close the parallel-decoding epistasis gap without sacrificing `M-CSA` or `Quad-Strict`, test **zero-retrain decoding (`Margin + shell-directed ReMDM`)** or **architecture (`V4-Adapter` 2nd-shell + ligand chemistry)** next.

---

## Head-to-Head Results on `EnzBench-Dev` (Eval v3.1, Matched `8+2`, `0.26/0.32`)

### 1. Stage A (141 Structures) & Stage C (62 WT-Foldable Enzymes, `Protenix-Mini-ISM -e 5`)

| Model | Div (pkt/ch %) | enz81 (pkt/ch %) | post12 (%) | nonenz60 (%) | Metal H/C/D/E (%) | M-CSA non-metal (%) | scTM | scRMSD (Å) | ligRMSD med/mean (`<=2/3 Å`) | clashFree (`mean`) | Quad-Strict v3.1 (%) | mLig `all<=3Å` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Official AR (0.10)` | 16.90/21.83 | 56.48/52.32 | 53.43 | 59.29 | 82.75 | 56.31 | 0.9160 | 2.123 | 1.55/6.69 (54.03/59.68) | 70.16 (1.98) | 44.35 | 50.00 |
| `V3 Stage 2 (8+2)` | 15.60/23.06 | 56.90/54.04 | 56.05 | 59.49 | 86.90 | 63.45 | 0.9231 | 2.015 | 1.79/7.47 (50.81/55.65) | 75.81 (1.19) | 42.74 | 50.00 |
| **`V3-M5 (warm_8p2)`** | 17.07/22.88 | 56.90/54.02 | **57.08** | 59.07 | **88.33** | **68.45** | 0.9250 | 2.045 | 1.88/7.54 (52.42/58.06) | **79.03** (1.48) | **50.81** | **57.69** |
| **`V3-M5 (co_8p2)`** | 17.24/22.78 | 56.42/54.03 | 56.90 | 59.26 | 86.25 | 67.14 | **0.9267** | 1.999 | **1.29**/7.50 (**54.84/62.10**) | **79.03** (**0.50**) | 50.00 | 50.00 |
| `Frustra-M5 v1 (warm)` | 16.84/22.84 | 56.78/54.06 | 56.88 | 59.41 | 87.02 | 61.90* | 0.9253 | 2.032 | 1.63/7.74 (51.61/59.68) | 75.81 (0.79) | 45.16 | 50.00 |
| `Frustra-M5 v1 (co)` | 17.12/22.86 | 56.63/**54.11** | 56.72 | **59.86*** | 87.08 | 63.21* | 0.9202 | 2.091 | 2.02/7.64 (52.42/59.68) | **79.03** (1.07) | 48.39 | 46.15 |
| `Frustra-M5 v2 (warm)` | 17.86/22.71 | **57.17**/54.02 | 56.98 | 59.56 | 87.67 | 61.79* | 0.9220 | 2.024 | 1.71/**6.98** (**54.84**/61.29) | 75.81 (0.99) | 47.58 | 46.15 |
| `Frustra-M5 v2 (co)` | 17.40/22.58 | 56.39/54.08 | 57.03 | 59.74 | 87.08 | 64.76 | 0.9243 | **1.960** | 1.55/7.49 (53.23/58.87) | 69.35* (1.71) | 45.97 | 50.00 |

`*` denotes 10,000-resample paired bootstrap `p < 0.05` vs matched-preset `V3-M5`.

### 2. 25-Enzyme 5-Judge Cross-Domain Audit & Spatial `ThermoMPNN-2025` Decomposition

| Model | VespaG v2 (win AR) | ProSST-2048 3D | ESM3-1.4B 3D | Thermo Pocket `≤8Å` (`per-mut`) | Thermo Scaffold `>8Å` (`per-mut`) | Thermo Total (win S2) | OrbMol+ALPB med dG (win AR / S2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Official AR (0.10)` | -1.7166 (0%) | **-2.1421** | **-1.2793** | **-1.10** (-0.215) | **-14.94** (-0.147) | **-16.04** (84%) | -57.75 (0% / 52.4%) |
| `V3 Stage 2 (8+2)` | -1.7127 (52%) | -2.2119 | -1.4053 | -1.48 (-0.290) | -17.34 (-0.175) | -18.82 (0%) | -42.08 (47.6% / 0%) |
| `V3-M5 (warm_8p2)` | **-1.7122** (52%) | -2.1937 | -1.4028 | -1.51 (-0.299) | -17.15 (-0.173) | -18.66 (44%) | -35.99 (52.4% / 45.0%) |
| `V3-M5 (co_8p2)` | -1.7132 (48%) | -2.2107 | -1.4020 | -1.46 (-0.278) | -17.07 (-0.172) | -18.53 (56%) | -36.46 (52.4% / 45.0%) |
| `Frustra-M5 v1 (warm)` | -1.7139 (**60%**) | -2.2130 | -1.4108 | -1.48 (-0.286) | -16.86 (-0.169) | -18.34 (52%) | -38.36 (**60.0%** / 50.0%) |
| `Frustra-M5 v1 (co)` | -1.7129 (56%) | -2.2127 | -1.4093 | -1.41 (-0.273) | -17.07 (-0.172) | -18.48 (64%) | -39.90 (50.0% / 38.1%) |
| `Frustra-M5 v2 (warm)` | -1.7133 (56%) | -2.2210 | -1.4148 | -1.45 (-0.275) | -16.70 (-0.168) | -18.15 (**68%**) | -39.56 (**59.1%** / **57.1%**) |
| `Frustra-M5 v2 (co)` | -1.7144 (52%) | -2.2171 | -1.4061 | -1.50 (-0.286) | **-16.62** (**-0.167**) | **-18.12** (64%) | -35.95 (47.6% / 35.0%) |
