# V3 Stage 2 与 M5 后训练归档 · 2026-12-06

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

<a id="report-index"></a>

[← LigandChorus 首页](../../README.md) · [文档与归档](../../README.md#docs)

本报告记录 12 月 6 日的跨版本比较。核对仓库首页的 V3-M5 数值时，请看次日的 [EnzBench-Dev 十模型主表](../enzbench_dev/README.md#dev-comparison)。

[摘要](#summary) · [序列结果](#sequence) · [结构结果](#structure) · [快速模式](#fast-mode) · [文件目录](#files)

**原报告**　LigandChorus V3-Stage2 (50k) + M5 Pareto-Spatial Co-Train Benchmark (2026-12-06)

<a id="summary"></a>

## Executive Summary

Starting from the completed **LigandChorus V3 Stage 2 (50,000 steps)** enzyme-specialized base (`stage2_last.pt`, `sha256=8c10b8a4...`, frozen native `ctx=25` official `LigandMPNN` encoder + `192d × 6L` parallel decoder + zero-init shell-gated 48-atom `CatalyticShellAdapter`), we benchmarked **`M5 (Pareto-Spatial Co-Train)`** under two data regimes:

1. **`V3-Stage2-M5 (On-Policy)` — Overall Champion (`v3_stage2_m5_onpolicy`)**:
   - Uses **788 freshly generated 100% on-policy 5-modality `OrbMol + GFN2-ALPB` Pareto preference pairs** sampled directly from `V3 Stage 2 (50k)` across 242 zero-leakage Tier-1 crystal enzymes (`1,062 / 1,150 = 92.35%` QC pass; `788 / 838 = 94.03%` Pareto-gated across 176 unique enzymes; median `ΔG_gain = 16.02 kcal/mol`) + 600-enzyme Online Mode-B 4-Judge EvoRL + `0.25` Plan A SFT replay (`800` steps / `100` updates, `lr_ad=2.0e-5, lr_dec=5.0e-6, kl_beta=0.06`, `mean kl_k3 = 0.00101`, `encoder_bitwise_unchanged=True`).
   - **109-Enzyme Apo `ESMFold` (`n=218`, `8+2 T=0.22/0.32`) — Statistically Significant (`p < 0.05`) All-Time Parallel Record**:
     - **`scTM = 0.9489`** (**`Δ = +0.0038`, 95% CI `[+0.0007, +0.0072]`*, `64W/0T/45L`, #1 parallel all-time**)
     - **`scRMSD = 2.202 Å`** (**`Δ = -0.1534 Å`, 95% CI `[-0.3324, -0.0048]`*, beats Official LigandMPNN AR `2.227 Å`!**)
     - **`pkt_RMSD global = 1.511 Å`** (`-0.053 Å` vs V3-S2, `-0.196 Å` vs AR, **#1 all-time**) & **`pkt_RMSD local = 1.027 Å`** (`-0.016 Å` vs V3-S2, `-0.102 Å` vs AR, **#1 all-time**)
     - **`pLDDT = 89.00`** (**first parallel model ≥ 89.00**), **`scTM >= 0.8 = 98.17%`** (beats AR `97.71%`), **`pkt <= 2 Å = 81.65%`** (ties AR), **`Strict = 65.60%`** (**`+3.21 pp` vs V3-S2, `14W/88T/7L`, #1 parallel all-time**)
   - **All 5 Cross-Target Evo + Stability + Quantum Judges Simultaneously Positive (`val_v3` 25 stratified 5-modality enzymes)**:
     - `VespaG v2` **`52.0%`** (`-1.6598 → -1.6552`), `ProSST-2048 3D` **`56.0%`** (`-2.1364 → -2.1244`), `ESM3-open 1.4B 3D` **`60.0%`** (`-1.3361 → -1.3279`), `ThermoMPNN-2025` **`56.0%`** (`-17.84 → -17.59`, `+2.84 kcal/mol` stabler than `V2.3-Base`), and **`OrbMol + ALPB` median `ΔG_bind` strengthened by `-4.10 kcal/mol`** (`-27.074 → -31.175 kcal/mol`, QC `44/50`).
   - **Sequence Recovery, OOD & Complete Non-Enzyme Repair**:
     - **`val_v3` (`294` enzymes, `8+2`)**: **`61.56%`** (**#1 all-time**, `in_fam 63.17%`, `novel_fam 58.14%`);
     - **`EnzBench-Dev 8+2`**: **`late12` zero-memory OOD `56.25% / 56.90%`** (`+0.48 / +0.79 pp` vs V3-S2, **`+9.80 / +4.73 pp` over Official AR `46.45 / 52.17%`**), **`NonEnz-60` `61.77% / 57.35%`** (**`+0.60 / +2.06 pp` vs V3-S2, beating Official AR `61.11 / 57.04%` on BOTH median and 7-family macro!**).
2. **`V3-Stage2-M5 (Off-Policy)` — Peak Sequence Recovery & Quantum Margin Variant (`v3_stage2_m5_pareto_spatial`)**:
   - Trained with the 796 Dec 5 `V2.3`-sampled Pareto pairs (`lr_ad=2.5e-5, lr_dec=6.0e-6`, `mean kl_k3 = 0.00109`).
   - Reaches **`EnzBench-Dev 8+2` `enz81` median `60.00%`** (`+2.86 pp` vs V3-S2, mean `56.72%`, `late12 56.96%`, `covalent +0.82 pp`), **`3+1` `enz81` `58.67% / 56.85%`** (`late12 56.09 / 57.58%`, `metal 75.88%`), **`OrbMol + ALPB` median `-33.602 kcal/mol`** (`-6.52 kcal/mol`, **`68.2%`** win rate), and **Apo ESMFold `scRMSD 2.238 Å / Strict 65.14%`** (`+2.75 pp`).
3. **True-Holo `Boltz-2` Note (`n=28`, 14 WT-Foldable Enzymes, Single-Sequence MSA-Free Mode)**:
   - `V3-Stage2-M5 (On-Policy)` improved `scTM` (`0.7604 → 0.7639`, `9W/0T/5L`) and `pktLoc RMSD` (`3.794 → 3.655 Å`, `-0.139 Å`) while holding `Strict 3D = 32.1%` (`2W/10T/2L`). Both V3-M5 variants showed a non-significant `-0.030` dip in single-sequence `Boltz-2 ipTM` (`0.758 → 0.728`, 95% CI spans 0), whereas `V2.3-M5` achieved `ipTM 0.807 / HoloPass 53.6%`.

`EnzBench-Blind` / `test_blind_v3` (65 post-2025-08 families) remains **100% sealed**.

---

[↑ 返回目录](#report-index)

<a id="comparisons"></a>

## Complete Cross-Generation Comparison Tables

<a id="sequence"></a>

### 1. Sequence Recovery, Zero-Memory OOD & Anti-Forgetting (`EnzBench-Dev` & `val_v3`)

| Model | Mode (`T_in/T_out`) | `enz81` (med / mean) | `81` Chain | `late12` OOD (med / mean) | `NonEnz-60` (med / 7-fam) | `metal` | `covalent` | `div` | `val_v3` `pkt` / `novel` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Official AR` | `AR (0.10)` | *`57.50 / 55.81%`* | `52.25%` | `46.45 / 52.17%` | `61.11 / 57.04%` | — | — | `17.42%` | `60.07%` / — |
| `V2.3-200k Base` | `8+2 (0.31/0.46)` | `53.57 / 53.30%` | `52.61%` | `50.00 / 53.73%` | `60.28 / 56.07%` | `68.56%` | `49.75%` | `17.54%` | `58.90 / 56.95%` |
| `V2.3-M5` | `8+2 (0.31/0.46)` | `53.12 / 53.15%` | `52.28%` | `51.22 / 53.92%` | `— / 55.90%` | `69.44%` | `49.58%` | `17.93%` | `59.04 / 56.87%` |
| `V3 Stage 1` (0 enz) | `8+2 (0.20/0.32)` | `56.00 / 56.25%` | `53.74%` | `55.77 / 56.36%` | `60.89 / 57.65%` | `77.39%` | `45.34%` | — | `59.13 / 57.57%` |
| `V3 Stage 2 (50k)` | `3+1 (0.28/0.38)` | `57.14 / 56.18%` | `54.07%` | `53.79 / 56.64%` | `61.08 / 56.57%` | `72.95%` | `45.76%` | `16.66%` | — |
| `V3-Stage2-M5 (Off-Pol)` | `3+1 (0.28/0.38)` | **`58.67 / 56.85%`** | `53.94%` | **`56.09 / 57.58%`** | **`61.77`** `/ 55.92%` | **`75.88%`** | **`46.94%`** | `16.07%` | — |
| **`V3-Stage2-M5 (On-Pol)`** | `3+1 (0.28/0.38)` | `57.14 / 56.48%` | `53.93%` | `53.81 / 56.76%` | `61.44 / 56.51%` | `74.14%` | `45.45%` | `16.36%` | — |
| `V3 Stage 2 (50k)` | `8+2 (0.22/0.32)` | `57.14 / 56.68%` | `54.21%` | `55.77 / 56.11%` | `61.17 / 55.29%` | `74.10%` | `45.65%` | `15.64%` | `61.30 / 58.12%` |
| `V3-Stage2-M5 (Off-Pol)` | `8+2 (0.22/0.32)` | **`60.00 / 56.72%`** | `54.15%` | `54.66 /` **`56.96%`** | `61.65 / 56.26%` | `74.34%` | **`46.47%`** | `16.18%` | `61.49 / 58.15%` |
| **`V3-Stage2-M5 (On-Pol)`** | `8+2 (0.22/0.32)` | `57.19 / 56.62%` | `54.12%` | **`56.25`** `/ 56.90%` | **`61.77 / 57.35%`** | **`74.47%`** | `45.67%` | `15.96%` | **`61.56`** `/ 58.14%` |

<a id="structure"></a>

### 2. Dual-Tier 3D Verification (`109`-Enz Apo `ESMFold` + `14`-Enz True-Holo `Boltz-2`) & Cross-Target Audit

| Model (`8+2`) | **ESMFold (`n=218`)** `scTM` / `scRMSD` / `pktG` / `pktL` | **ESMFold** `pLDDT` / `TM≥.8` / `R≤2` / `P≤2` / `Strict` | **Boltz-2 (`n=28`)** `scTM` / `pktL` / `ipTM` / `Strict` / `Holo` | **Evo4 (`val_v3 25`)** `Vg / Pr / E3 / Th` Win% | **`OrbMol+ALPB`** med `ΔG` (QC · Win%) |
|---|---|---|---|---|---|
| `Official AR` | `0.9498 / 2.227 / 1.707 / 1.129` | `89.48 / 97.71 / 72.48 / 81.65 / 68.35%` | `0.7999 / 3.38 / 0.776 / 35.7 / 42.9%`† | — | — |
| `V2.3-Base` | `0.9471 / 2.274 / 1.580 / 1.052` | `88.65 / 96.79 / 70.64 / 81.65 / 65.14%` | `0.7661 / 3.51 / 0.757 / 32.1 / 32.1%` | — | `-30.87` (`41/50`) |
| `V2.3-M5` | `0.9467 / 2.286 / 1.554 / 1.039` | `88.74 / 98.17 / 69.27 / 78.44 / 61.93%` | **`0.8020 / 2.51 / 0.807 / 46.4 / 53.6%`** | `44 / 72 / 52 / 48%` *(vs V2.3)* | `-31.66` (`42/50 · 52.4%`) |
| `V3 Stage 1` | `0.9484 / 2.242 / 1.577 / 1.054` | `88.85 / 97.71 / 67.89 / 80.28 / 63.30%` | `0.7403 / 3.89 / 0.770 / 25.0 / 32.1%`† | — | — |
| `V3 Stage 2 (50k)` | `0.9451 / 2.355 / 1.564 / 1.043` | `88.82 / 98.17 / 67.89 / 80.28 / 62.39%` | `0.7604 / 3.79 / 0.758 / 32.1 / 42.9%` | 基线 | `-27.07` (`44/50`) |
| `V3-Stage2-M5 (Off-Pol)` | `0.9475 / 2.238 / 1.579 / 1.056` | `88.83 / 97.71 / 70.64 / 80.73 / 65.14%` | `0.7548 / 3.80 / 0.729 / 32.1 / 35.7%` | `44 / 56 / 64 / 48%` *(vs V3-S2)* | **`-33.60`** (`43/50 ·` **`68.2%`**) |
| **`V3-Stage2-M5 (On-Pol)`** | **`0.9489* / 2.202* / 1.511 / 1.027`** | **`89.00 / 98.17 / 70.18 / 81.65 / 65.60%`** | `0.7639 / 3.66 / 0.728 / 32.1 / 28.6%` | **`52 / 56 / 60 / 56%`** *(all 4 >50%)* | `-31.18` (`44/50 · 50.0%`) |

*\* Statistically significant improvement over `V3 Stage 2 (50k)` Base (`p < 0.05`, 10,000-resample paired bootstrap 95% CI strictly excludes 0: `ΔscTM = +0.0038 [+0.0007, +0.0072]`, `ΔscRMSD = -0.1534 Å [-0.3324, -0.0048]`).*  
*† `Official AR` and `V3 Stage 1 (8+2)` True-Holo `Boltz-2` baselines measured on the exact same 14 WT-foldable `val_v3` panel (`n=28`, `seed=20261205+idx_k`) in [`../v3_two_stage/results/step1_boltz2_bf16_report.json`](../v3_two_stage/results/step1_boltz2_bf16_report.json). Same-card RTX 5090 FP32/BF16 inference speeds for the shared `V3 Stage 2 / V3-Stage2-M5` architecture (`EnzBench-Dev`: BF16 `3+1 130.0 ms / 7.58×`, `5+1 184.6 ms / 5.34×`, `8+2 273.5 ms / 3.61×`; `test140`: BF16 `3+1 81.1 ms / 8.18×`, `5+1 114.1 ms / 5.82×`, `8+2 180.0 ms / 3.69×`) are archived in [`../v3_two_stage/results/v3_test140_speed_report.json`](../v3_two_stage/results/v3_test140_speed_report.json).*

<a id="fast-mode"></a>

### 3. Fast-Mode (`3+1`) 3D Benchmarks, `test140`, & Independent Diversity-Matched `val128` Calibration

Archived in [`../v3_two_stage/results/v3_m5_3p1_suite_report.json`](../v3_two_stage/results/v3_m5_3p1_suite_report.json) and [`../v3_two_stage/results/v3_m5_calib_boltz2_report.json`](../v3_two_stage/results/v3_m5_calib_boltz2_report.json):

| Model (`Mode`, `T_in/T_out`) | `EnzBench` Div (`pkt/chn`) | `test140` `enz80` / `nonenz60` med | **ESMFold (`n=218`)** `scTM` / `scRMSD` / `pktG` / `pktL` / `Strict` | **Boltz-2 (`n=28`)** `scTM` / `pktL` / `pkt≤2` / `ipTM` / `HoloPass` |
|---|---:|---:|---|---|
| `V3-M5 Off-Policy (3+1, 0.28/0.38)` | `16.07 / 22.91%` | `69.41 / 62.02%` | `0.9453 / 2.345 / 1.670 / 1.085 / 61.01%` | `0.7342 / 4.14 Å / 32.1% / 0.741 / 32.1%` |
| **`V3-M5 On-Policy (3+1, 0.28/0.38)`** | `16.36 / 22.71%` | **`69.98 / 62.17%`** | **`0.9475 / 2.238 / 1.578 / 1.061 / 62.84%`** | **`0.7962 / 2.80 Å / 64.3% / 0.765 / 57.1%`** |
| **`V3-M5 On-Policy (3+1, 0.30/0.36)`** *(1:1 AR div)* | **`17.11 / 21.78%`** | **`70.59 / 62.37%`** | `0.9468 / 2.276 / 1.634 / 1.090 / 62.84%` | **`0.7868 / 3.08 Å / 50.0% / 0.778 / 42.9%`** |
| `V3-M5 On-Policy (8+2, 0.24/0.32)` *(val128 0.51pp)* | `16.92 / 22.58%` | `69.64 / 61.82%` | **`0.9489* / 2.205 / 1.512 / 1.026 / 64.68%`** | `0.7576 / 3.85 Å / 42.9% / 0.716 / 28.6%` |
| `V3-M5 On-Policy (8+2, 0.26/0.32)` *(>AR div)* | **`17.59 / 22.63%`** | `68.50 / 61.80%` | **`0.9488* / 2.198* / 1.515 / 1.032 / 65.14%`** | `0.7608 / 3.84 Å / 42.9% / 0.707 / 32.1%` |

---

[↑ 返回目录](#report-index)

<a id="files"></a>

## Directory Structure

- `checkpoints.json` — Archived paths, SHA-256 hashes, and `encoder_bitwise_unchanged=true` audit for `V3 Stage 2 (50k)`, `V3-Stage2-M5 (Off-Policy)`, and `V3-Stage2-M5 (On-Policy)`.
- `scripts/` — All 5 self-contained training, on-policy pair building, and 4-axis evaluation scripts:
  - `build_v3_onpolicy_pareto_pairs.py`
  - `train_v3_m5_pareto_spatial.py`
  - `eval_v3_m5_axis1_and_esmfold.py`
  - `eval_v3_m5_cross_audit.py`
  - `eval_v3_m5_boltz2_holo.py`
- `data/` — `v3_onpolicy_pareto_pairs.jsonl` (`788` on-policy Pareto-gated 5-modality pairs), `v3_onpolicy_pareto_summary.json`, and `v3_onpolicy_sample_summary.json`.
- `results/` — Complete JSON outputs & per-case 109-enzyme ESMFold JSONLs for both `Off-Policy` and `On-Policy` runs.
