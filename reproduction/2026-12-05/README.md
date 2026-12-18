# LigandChorus V2.3-EvoQM Post-Training & 7-Architecture Coupling Benchmark (2026-12-05)

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

## Executive Summary

Starting from the locked `V2.3-200k` checkpoint (`v2_step200000.pt`, commit `26ea835`, `num_ligand_atoms=25`, bitwise-frozen `LigandMPNN` encoder) and evaluated under the `26ea835` scaffold-first precision decoding schedule (`8+2, shell_bonus=-0.15, T_in=0.31, T_out=0.46`) plus `3+1` fast decoding, we upgraded both post-training tracks and systematically benchmarked **7 distinct Evolutionary–Quantum coupling architectures** across 4 orthogonal axes (`EnzBench-Dev`, `val_v3`, held-out 25-enzyme 4-judge Evo+Stability & `OrbMol+ALPB` cross-target audit, and independent **True-Holo `Boltz-2`** 3D co-folding with zero `ESM-2` coupling). `EnzBench-Blind` / `test_blind_v3` (65 post-2025-08 families) remains **100% sealed**.

### Headline Winners

1. **Overall 3D Holo + Evolutionary Champion — `M5: Pareto-Spatial Co-Train` (`m5_cotrain_pareto_spatial`)**:
   - **Independent True-Holo `Boltz-2` (`n=28`, 14 WT-foldable native-CCD Holo enzymes)**: **`Strict 3D Pass = 46.4%` (`+14.3 pp` vs Base `32.1%`, #1 overall)**, **`scRMSD <= 2Å = 46.4%` (#1)**, **`pktLoc RMSD = 2.51 Å` (`-1.00 Å` vs Base, #1)**, **`Holo ipTM = 0.807` (`+0.050` vs Base, #1, first model > 0.80)**, **`True-Holo Pass (TM>=0.8 & pkt<=2Å & ipTM>=0.7) = 53.6%` (`+21.5 pp` vs Base, tied #1)**.
   - **Evolutionary & Quantum Targets (held-out `val_v3`)**: **`ProSST-2048 3D` win rate `72.0%` (#1 overall, beating standalone EvoRL `68.0%` and OrbQM-DPO `24.0%`)**, `ESM3-open 3D` `52.0%`, `OrbMol+ALPB` `52.4%`, `EnzBench-Dev 8+2` `late12 = 53.92%` (`+0.19 pp`), `catalytic_metal = 69.44%` (`+0.88 pp`), `nonenz60` `55.90%` (`3+1`: `57.57%`), `val_v3 pkt = 59.04%`.
2. **All-5-Target Balanced Co-Training Champion — `M4: Alternating Co-Train` (`m4_cotrain_alt`)**:
   - The **only model beating `V2.3-200k Base` simultaneously on all 5 cross-domain targets**: `VespaG v2` (`64.0%`, #1), `ProSST-2048 3D` (`56.0%`), `ESM3-open 1.4B 3D` (`76.0%`, #1), `ThermoMPNN-2025` (`56.0%`), and `OrbMol+ALPB` (`57.1%`, QC `43/50`), while setting the top `EnzBench-Dev 8+2` zero-memory OOD **`late12 = 54.70%` (`+0.97 pp`, #1)** and **`nonenz60 = 56.15%`** (zero forgetting).
3. **Standalone Quantum Track Breakthrough — `V2.3-OrbQM-DPO` (5-modality `OrbMol + ALPB`)**:
   - Expanding QM-DPO from organic-only `GFN2-xTB` to all 5 enzyme modalities via the `OrbMol + GFN2-ALPB` thermodynamic cycle (with `covalent r_cov±1` peptide-bond protection + `q_B`-stratified metal QC, achieving **`93.2%` QC pass rate: 1,083/1,162 pockets -> 850 clean pairs across 189 enzymes**) lifted True-Holo `Boltz-2` `Holo Pass` by **`+21.5 pp`** (`32.1% -> 53.6%`), `pkt<=2Å` by **`+17.8 pp`** (`42.9% -> 60.7%`), `ThermoMPNN-2025` stability win rate to **`84.0%`**, `OrbMol+ALPB` median `ΔG_bind` by **`-9.45 kcal/mol`** (`-30.87 -> -40.32 kcal/mol`), and `EnzBench-Dev 8+2` `covalent` **`+3.65 pp`** / `catalytic_metal` **`+1.54 pp`**.
4. **Standalone Evolutionary Track Fix — `EvoRL-v2` (Fixed `ThermoMPNN-2025 sum(-ddG)` Hinge)**:
   - Diagnosed why initial `V2.3-EvoRL-NextGen` had `gate=1.00` on every step: per-site *mean* `-ddG` centered at group median (`±0.2`) never crossed `HINGE_FLOOR=-1.5`. Switching to mutated-site **`sum(-ddG)`** (`floor=-2.0, scale=3.0, min_gate=0.25`, `19.0%` active gating) + reducing Plan A SFT weight (`0.50 -> 0.25`) boosted standalone EvoRL to **`Boltz-2 scTM = 0.8180` (#1 overall)**, **`scRMSD = 4.20 Å` (#1 overall)**, `Holo Pass = 42.9%` (`+10.8 pp`), and `EnzBench-Dev 8+2` **`55.00 / 53.37%`** with `nonenz60 = 56.45%` (#1 in `8+2`).
5. **Other Notable Specialists**:
   - **`M6: PCGrad Gradient-Surgery Co-Train`**: Measured **`45%–70%` step-level gradient conflict (`cos(g_Evo, g_QM) < 0`)** in decoder space; achieved #1 `EnzBench-Dev 3+1 nonenz = 58.00%`, tied #1 `8+2 metal = 70.58%`, #1 `val_v3 novel_fam = 57.28%`, and `Boltz-2 Strict 3D = 39.3%`.
   - **`M1 / M1b: Rewarded Soup` (Zero-Training Layer-0 Merge)**: `m1b_soupv2_best` (`0.65 OrbQM + 0.35 EvoRL-v2`) reached the #1 `EnzBench-Dev 8+2` mean (`53.91%`, `+0.61 pp`); `m1_soup_a035` reached `55.00 / 53.79%`, `metal = 70.34%`, and `Boltz-2 Holo Pass = 42.9%` with zero training cost.

---

## 1. Upgraded Post-Training Engines

### 1.1 Evolutionary RL Stack (2024–2025 EnzyArena-Compliant 4-Judge Online Mode-B)
- **Zero supervised `kcat` regressors, zero affinity heads.**
- **Locked Orthogonal Weights** (validated on EnzyArena-25 via 9-fold Leave-One-Enzyme-Out CV + 50:50 sequence:structure balance):
  $$R_{\text{Evo}}(y) = \Big(0.35\,r_{\text{VespaG v2}}(y) + 0.50\,r_{\text{ProSST-2048 3D}}^{\text{online}}(y) + 0.15\,r_{\text{ESM3-open 1.4B 3D}}^{\text{online}}(y)\Big) \times \text{Hinge}_{\text{ThermoMPNN-2025-ens3}}(y)$$
  - `VespaG v2` (Mode-A exact single-site conservation table via ESM-2 3B + `EsmSequenceTokenizer`).
  - `ProSST-2048` (real-time **Online Mode-B** `K=4` complementary masked PLL on actual sampled sequences with authentic crystal 3D structure tokens from `AE.pt + 2048.joblib`).
  - `ESM3-open 1.4B` (real-time **Online Mode-B** `K=4` masked PLL with authentic crystal 3D VQ-VAE tokens from `esm3_structure_encoder_v0.pth`).
  - `ThermoMPNN-2025-ens3` stability hinge (`sum(-ddG)` across mutated sites relative to group median; `floor=-2.0 kcal/mol, scale=3.0, min_gate=0.25`).
- **Training Pool**: 600 zero-leakage Tier-1 crystal enzymes across all 5 modalities (`organic_small_mol=304, catalytic_metal=120, covalent=114, multi_ligand=39, short_peptide=23`), `release_date <= 2025-07-31`, strict `PDB` & `c30` exclusion against all validation/dev/blind benchmarks.

### 1.2 Quantum Physics Stack (`OrbMol + ALPB` 5-Modality Thermodynamic Cycle)
- **Locked Equation** (selected via 25-enzyme 5-modality 3-way benchmark in `results/physics_5mod_3way_benchmark.json`):
  $$\Delta G_{\text{int}}^{\text{aq}} = \Delta E_{\text{int}}^{\text{vac}}(\text{OrbMol}) + \Delta\Delta G_{\text{solv}}^{\text{aq}}(\text{GFN2-xTB ALPB water})$$
  - `orb-v3-conservative-omol` (`OMol25` $\omega\text{B97M-V/def2-TZVPD}$, Apache 2.0, 83 elements incl. transition metals with explicit `charge` & `spin`, `0.08–0.09 s/pocket` on GPU).
  - Eliminated metal net-charge bias (`r(|q_A|) = -0.152` vs `GFN2 +0.995` and `g-xTB +0.968`) and doubled `catalytic_metal` QC pass rate.
- **Chemistry Fixes & Dataset Yield** (`data/orbqm_alpb_scoring_summary.json`):
  1. **`covalent` `r_cov±1` peptide-bond protection**: excludes backbone neighbors of covalent anchors from `Part A` so no `1.33 Å` peptide bond is split (`covalent` QC pass jumped to **`97.8%`**, `271/277`).
  2. **`q_B`-stratified metal QC windows**: `catalytic_metal` QC pass **`94.2%`** (`245/260`).
  - Overall yield: **`1,083 / 1,162` (`93.2%`) QC pass** across 250 Tier-1 crystal enzymes → **`850` clean 5-modality preference pairs** (`data/orbqm_5mod_pairs.jsonl`, median `ΔG_gain = 13.21 kcal/mol`) → **`796/850` (`93.65%`) Pareto-Gated conflict-free pairs** (`data/orbqm_5mod_pairs_pareto.jsonl`: `dG_gain >= 2.0`, `pocket_dTh_sum >= -1.5`, `pocket_dVg >= -0.25`).

---

## 2. Taxonomy of the 7 Evo–QM Coupling Architectures

| Level | Model ID | Coupling Depth | Concrete Mechanism |
|---|---|---|---|
| **Baseline** | `v23_base` | None | Locked `V2.3-200k` (`v2_step200000.pt`, `ctx=25`) |
| **Single QM** | `v23_orbqm_dpo` | Physics only | 5-modality `OrbMol+ALPB` DPO (`4 ep`, `0.35` Plan A SFT) |
| **Single Evo** | `v23_evorl_nextgen` / `evorl_v2_fixed` | Evo only | 4-judge Online Mode-B GRPO (`v2` fixes `ThermoMPNN sum(-ddG)` hinge + `sft=0.25`) |
| **Level 0** | `m1_soup_a035`, `m1_soup_a050`, `m1b_soupv2_best` | **Parameter Space** | Zero-training decoder linear interpolation (`Rewarded Soup`) & `TIES-Merging` in shared frozen-encoder basin |
| **Level 1A** | `m2_seqA_evo2qm` | **Curriculum (Evo → QM)** | `EvoRL-v2` init/ref → KL-constrained (`kl_w=0.50`) 5-modality `OrbQM-DPO` (`3 ep`) |
| **Level 1B** | `m3_seqB_qm2evo` | **Curriculum (QM → Evo)** | `OrbQM-DPO` init/ref → KL-constrained (`kl_beta=0.08`) 4-judge `EvoRL-v2` (`600 steps`) |
| **Level 2A** | `m4_cotrain_alt` | **Loss-Level Joint** | Single-loop alternating Online Mode-B EvoRL (`800 steps`) + interleaved 5-mod `OrbQM-DPO` (`λ=0.60`, every 2 steps) + `0.25` Plan A SFT |
| **Level 2B** | `m5_pareto_spatial` | **Data + Spatial Decoupling** | Same unified loop using **Pareto-Gated pairs (`796`)** applied **strictly to `pocket_diff_mask` (`shell_positions`, `λ=0.80`)** + scaffold-balanced Online EvoRL |
| **Level 3** | `m6_pcgrad_deep` | **Gradient Surgery** | Separate decoder gradient buffers $g_{\text{Evo}}$ and $g_{\text{QM}}$ per update; symmetric **PCGrad** projects out every $\langle g_{\text{Evo}}, g_{\text{QM}}\rangle < 0$ conflict |
| **Level 4** | `m7_online_evoqm` | **Reward-Level On-Policy** | Real-time on-policy `G=4` rollouts (`160 steps = 640 live rollouts`) scored simultaneously by 4-judge Online Evo **and** live `GPU Packer + OrbMol + GFN2-ALPB` (`92.3%` live QC pass) |

---

## 3. Complete 13-Model 4-Axis Benchmark Leaderboard

All numbers below are verified directly against `results/unified_13model_leaderboard.json`. All 13 models share the **bitwise-identical frozen `LigandMPNN` encoder** (`encoder_bitwise_unchanged=True`).

### 3.1 Sequence Recovery, OOD Generalization & Anti-Forgetting (`EnzBench-Dev` & `val_v3`)

| Model | `EnzBench 8+2` `enz81` (med / mean) | `8+2` `late12` OOD | `8+2` `nonenz60` | `3+1` `nonenz60` | `8+2` `metal` | `8+2` `covalent` | `8+2` `div` | `val_v3` `pkt` / `novel_fam` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v23_base` | `53.57 / 53.30%` | `53.73%` | `56.07%` | `57.68%` | `68.56%` | `49.75%` | `17.54%` | `58.90 / 56.95%` |
| `v23_orbqm_dpo` | `55.00 / 53.38%` | `53.09%` | `54.83%` | `57.74%` | `70.10%` | **`53.40%`** | `16.63%` | `58.76 / 56.58%` |
| `v23_evorl_nextgen` | `52.86 / 52.00%` | `53.74%` | `54.86%` | `57.02%` | `66.12%` | `49.73%` | **`19.93%`** | `58.70 / 56.69%` |
| `evorl_v2_fixed` | `55.00 / 53.37%` | `53.98%` | **`56.45%`** | `56.50%` | `68.68%` | `50.88%` | `19.21%` | `58.46 / 56.52%` |
| `m1_soup_a035` | `55.00 / 53.79%` | `52.65%` | `55.79%` | `57.11%` | `70.34%` | `53.15%` | `17.40%` | `59.00 / 56.59%` |
| `m1_soup_a050` | `53.57 / 53.52%` | `53.50%` | `55.83%` | `56.87%` | `68.15%` | `51.54%` | `17.63%` | `58.92 / 56.82%` |
| `m1b_soupv2_best` | `53.93 /` **`53.91%`** | `53.37%` | `55.66%` | `57.60%` | `70.20%` | `51.63%` | `17.47%` | `58.98 / 56.98%` |
| `m2_seqA_evo2qm` | `53.75 / 53.53%` | `54.68%` | `55.78%` | `56.88%` | `68.93%` | `53.02%` | `18.52%` | **`59.09`** `/ 56.96%` |
| `m3_seqB_qm2evo` | `53.57 / 53.16%` | `53.39%` | `55.40%` | `56.71%` | `68.68%` | `52.24%` | `18.16%` | `58.94 / 56.98%` |
| `m4_cotrain_alt` | `54.17 / 53.53%` | **`54.70%`** | `56.15%` | `56.58%` | `68.76%` | `50.60%` | `17.64%` | `59.01 / 57.04%` |
| **`m5_pareto_spatial`** | `53.12 / 53.15%` | `53.92%` | `55.90%` | `57.57%` | `69.44%` | `49.58%` | `17.93%` | `59.04 / 56.87%` |
| `m6_pcgrad_deep` | `53.93 / 53.55%` | `53.72%` | `55.24%` | **`58.00%`** | **`70.58%`** | `48.77%` | `17.76%` | `58.97 /` **`57.28%`** |
| `m7_online_evoqm` | `52.86 / 53.39%` | `53.44%` | `55.54%` | `57.55%` | `69.11%` | `49.28%` | `17.79%` | `58.85 / 56.74%` |

### 3.2 Cross-Target Generalization (`val_v3` 25 Stratified 5-Modality Enzymes) & Independent True-Holo `Boltz-2` 3D Audit (`n=28`)

| Model | `VespaG` Win% | `ProSST-3D` Win% | `ESM3-3D` Win% | `ThermoMPNN` Win% | `OrbMol+ALPB` Win% (QC · med `ΔG`) | `Boltz-2` `scTM` ↑ | `scRMSD` ↓ | `pktLoc` ↓ | `RMSD<=2` ↑ | `pkt<=2` ↑ | **`Strict 3D`** ↑ | **`ipTM`** ↑ | **`Holo Pass`** ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v23_base` | — | — | — | — | — (`41/50` · `-30.87`) | `0.7661` | `5.31 Å` | `3.51 Å` | `32.1%` | `42.9%` | `32.1%` | `0.757` | `32.1%` |
| `v23_orbqm_dpo` | `44.0%` | `24.0%` | `40.0%` | **`84.0%`** | `61.9%` (**`44/50`** · **`-40.32`**) | `0.8072` | `4.56 Å` | `2.84 Å` | `42.9%` | **`60.7%`** | `42.9%` | `0.791` | **`53.6%`** |
| `v23_evorl_nextgen` | `32.0%` | `68.0%` | `60.0%` | `20.0%` | `57.1%` (`40/50` · `-31.85`) | `0.7669` | `4.69 Å` | `3.13 Å` | `32.1%` | `39.3%` | `28.6%` | `0.765` | `35.7%` |
| `evorl_v2_fixed` | `40.0%` | `68.0%` | `56.0%` | `40.0%` | `47.6%` (`42/50` · `-33.43`) | **`0.8180`** | **`4.20 Å`** | `2.87 Å` | `35.7%` | `53.6%` | `35.7%` | `0.751` | `42.9%` |
| `m1_soup_a035` | `28.0%` | `32.0%` | `52.0%` | `60.0%` | `52.4%` (`41/50` · `-30.15`) | `0.7799` | `4.82 Å` | `2.99 Å` | `35.7%` | `53.6%` | `35.7%` | `0.736` | `42.9%` |
| `m1_soup_a050` | `52.0%` | `40.0%` | `56.0%` | `40.0%` | `52.4%` (`41/50` · `-37.08`) | `0.7370` | `5.90 Å` | `3.75 Å` | `35.7%` | `39.3%` | `32.1%` | `0.752` | `32.1%` |
| `m1b_soupv2_best` | `36.0%` | `44.0%` | `44.0%` | `52.0%` | `52.4%` (`43/50` · `-35.98`) | `0.7525` | `5.77 Å` | `3.22 Å` | `32.1%` | `57.1%` | `32.1%` | `0.718` | `32.1%` |
| `m2_seqA_evo2qm` | `32.0%` | `44.0%` | `40.0%` | `52.0%` | `57.1%` (`43/50` · `-32.60`) | `0.7612` | `5.49 Å` | `3.47 Å` | `35.7%` | `42.9%` | `28.6%` | `0.743` | `35.7%` |
| `m3_seqB_qm2evo` | `48.0%` | `48.0%` | `52.0%` | `40.0%` | **`71.4%`** (`42/50` · `-38.99`) | `0.7594` | `5.46 Å` | `3.71 Å` | `32.1%` | `46.4%` | `28.6%` | `0.754` | `32.1%` |
| `m4_cotrain_alt` | **`64.0%`** | `56.0%` | **`76.0%`** | `56.0%` | `57.1%` (`43/50` · `-32.02`) | `0.7860` | `4.94 Å` | `3.36 Å` | `39.3%` | `46.4%` | `35.7%` | `0.737` | `35.7%` |
| **`m5_pareto_spatial`** | `44.0%` | **`72.0%`** | `52.0%` | `48.0%` | `52.4%` (`42/50` · `-31.66`) | `0.8020` | `4.36 Å` | **`2.51 Å`** | **`46.4%`** | `57.1%` | **`46.4%`** | **`0.807`** | **`53.6%`** |
| `m6_pcgrad_deep` | `48.0%` | `64.0%` | `60.0%` | `28.0%` | `33.3%` (`42/50` · `-32.87`) | `0.7768` | `5.05 Å` | `3.62 Å` | `42.9%` | `46.4%` | `39.3%` | `0.776` | `39.3%` |
| `m7_online_evoqm` | `52.0%` | `60.0%` | `56.0%` | `44.0%` | `28.6%` (`42/50` · `-23.42`) | `0.7743` | `5.13 Å` | `3.31 Å` | `32.1%` | `42.9%` | `32.1%` | `0.736` | `35.7%` |

---

## 4. Mechanistic Lessons Learned Across Coupling Depths

1. **Why `M5 (Pareto-Spatial Co-Train)` won 3D Holo + Evolution**: Separating spatial responsibilities (`pocket_diff_mask` for Pareto-gated QM-DPO + full-chain Online Mode-B EvoRL with active `ThermoMPNN sum(-ddG)` hinge) removes both *data conflict* (pruning the 6.35% QM pairs that harm stability/conservation) and *spatial noise* (preventing QM-DPO from fitting random scaffold diffs). It is the only model that simultaneously achieves `Strict 3D = 46.4%` (#1), `pktLoc = 2.51 Å` (#1), `ipTM = 0.807` (#1), `Holo Pass = 53.6%` (tied #1), and `ProSST-2048 3D = 72.0%` (#1).
2. **Why `M4 (Alternating Co-Train)` won all-5-target balance**: Interleaving full-sequence QM-DPO (`λ=0.60`) and EvoRL every 2 steps gives real-time regularization across both signals, beating Base on every single target (`VespaG`, `ProSST`, `ESM3`, `ThermoMPNN`, `OrbMol+ALPB`) and `late12` OOD (`54.70%`), though full-sequence QM-DPO is slightly less sharp on pocket local 3D geometry than `M5`'s pocket-masked decoupling (`pktLoc 3.36 Å` vs `2.51 Å`).
3. **Why Sequential Relays (`M2`, `M3`) and Linear Soup (`M1`) underperform Co-Training on 3D Holo**: Stage 2 partially erodes Stage 1's 3D Holo coherence (`Holo Pass 32.1%–35.7%` vs `OrbQM-DPO 53.6%` and `M5 53.6%`), and equal-weight soup (`α=0.50`) introduces mild interpolation loss in non-linear diffusion decoding (`scTM 0.7370`), whereas `α=0.35` preserves `Holo Pass = 42.9%`.
4. **Why Symmetric `PCGrad` (`M6`) favored Evo over QM**: `g_Evo` and `g_QM` conflicted on `45%–70%` of updates (`cos < 0`); because `‖g_Evo‖ > ‖g_QM‖`, symmetric 1:1 projection attenuated the smaller-norm QM gradient (`OrbMol` win `33.3%`) while strongly boosting OOD/non-enzyme/novel-family metrics. Asymmetric physics-priority projection (or norm-normalized PCGrad) is a direct follow-up.
5. **Why Online `M7` (`Online Evo+OrbQM GRPO`) underperformed on relaxed `OrbMol+ALPB`**: `M7` proved technical feasibility (`92.3%` live QC pass at `4.5 s/step` on RTX 5090), but skipping GFN-FF sidechain relaxation inside the online loop caused unrelaxed rotamer-clash noise to diverge from relaxed pocket energies (`28.6%` win rate after GFN-FF relaxation) and `20` updates (`160` steps) was under-trained relative to `100` updates in `M4/M5`. Adding fast GPU MLIP relaxation (e.g., 10-step OrbMol BFGS) inside `M7` is the clear next upgrade.

---

## 5. Directory Structure & Reproducibility

- `checkpoints.json` — Archived checkpoint registry, SHA256 hashes, and `encoder_bitwise_unchanged=True` audit.
- `scripts/` — All 16 self-contained precompute, training, evaluation, and True-Holo `Boltz-2` audit scripts:
  - Single-track: `precompute_evorl_600_5mod.py`, `train_v23_evorl_online_modeb.py`, `sample_pack_250_5mod.py`, `score_orbqm_alpb_250.py`, `train_v23_orbqm_dpo.py`
  - 7-method coupling: `phase1_gpu0_pareto_and_evorl_v2.py`, `phase1_gpu1_m1_soup.py`, `phase2_gpu1_m2_seqA.py`, `phase2_gpu0_m3_m4_m5_m6.py`, `phase2_gpu0_m7_online_evoqm_grpo.py`
  - Unified 4-axis & True-Holo `Boltz-2` audits: `eval_both_posttrain_suite.py`, `eval_boltz2_holo_scaled.py`, `phase3_gpu0_boltz2_all_fusion.py`, `phase3_gpu1_eval_all_fusion.py`, `phase3_gpu1_cross_all_fusion.py`, `eval_real_m7_all4.py`
- `data/` — Zero-leakage selection audit, 850 five-modality `OrbMol+ALPB` pairs, and 796 Pareto-gated conflict-free pairs.
- `results/` — Complete JSON outputs for all 13 models across all 4 evaluation axes (`unified_13model_leaderboard.json`, `boltz2_holo_all_fusion_summary.json`, `all_models_enzbench_valv3.json`, `all_models_evo4_valv3.json`, `all_models_orbqm_valv3.json`, and per-run `protocol_*.json`), plus Eval v2.0 fused-protocol archives (`eval_v2_enzbench_ec_bootstrap.json`, `eval_v2_enzbench_finalists.per_case.jsonl`, `eval_v2_esmfold109_unified_ci.json`, `eval_v2_boltz2_paired_ci.json`, and per-model `esmfold_109_*.per_case.jsonl`).

---

## 6. Fused Evaluation Protocol v2.0 (Combining `main` Rigor + `cloud` Physics/Holo Audits)

To unify the statistical rigor of the `main` branch (`2026-12-04`: `val128` diversity-matched temperature lock, `EC 1–7` slicing, `10,000`-resample paired bootstrap 95% CI + W/T/L, and `109`-enzyme ESMFold vs Official LigandMPNN AR) with our `cloud` cross-domain physics/evolution/True-Holo audits, we ran the complete fused **Eval v2.0** suite across the top 6 finalists (`v23_orbqm_dpo`, `evorl_v2_fixed`, `m1_soup_a035`, `m4_cotrain_alt`, `m5_pareto_spatial`, `m6_pcgrad_deep`) vs `V2.3-Base` and `Official LigandMPNN AR`.

### 6.1 `EnzBench-Dev 8+2`: `EC 1–7`, Temporal Split (`other69` vs `late12`), & Paired Bootstrap 95% CI

| Model | `EC 1` | `EC 2` | `EC 3` | `EC 4` | `EC 5` | `EC 6` | `EC 7` | `other69` / `late12` | `Δenz81` (95% CI · W/T/L) | `Δmetal` (95% CI) | `Δcovalent` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v23_base` | `46.25` | `59.03` | `58.66` | `53.82` | `57.15` | `53.91` | `46.87` | `53.23 / 53.73` | — | — | — |
| `v23_orbqm_dpo` | `46.68` | **`60.78`** | `57.58` | `52.75` | `56.65` | `55.56` | `46.30` | `53.43 / 53.09` | `+0.07 [-1.21, +1.32]` (38/16/27) | `+1.54 [-1.91, +4.74]` | **`+3.65 [+1.41, +6.81]`*** |
| `evorl_v2_fixed` | `45.94` | `59.42` | `58.95` | `52.59` | `55.77` | `55.04` | `48.03` | `53.26 / 53.98` | `+0.07 [-0.71, +0.86]` (33/18/30) | `+0.12 [-1.81, +2.60]` | `+1.13 [-0.13, +2.55]` |
| `m1_soup_a035` | **`48.80`** | `59.84` | `58.18` | **`54.44`** | `56.03` | **`55.85`** | `46.26` | **`53.99`** `/ 52.65` | `+0.48 [-0.54, +1.50]` (40/17/24) | `+1.78 [-0.34, +4.09]` | **`+3.40 [+1.17, +6.19]`*** |
| `m4_cotrain_alt` | `46.07` | `59.19` | `58.56` | `53.40` | **`57.50`** | `54.44` | `47.85` | `53.33 /` **`54.70`** | `+0.23 [-0.55, +0.99]` (**41**/11/29) | `+0.20 [-1.91, +1.99]` | `+0.85 [-1.02, +2.65]` |
| `m5_pareto_spatial` | `47.14` | `58.92` | `58.13` | `52.43` | `55.26` | `53.78` | **`48.19`** | `53.01 / 53.92` | `-0.16 [-1.00, +0.69]` (33/15/33) | `+0.88 [-1.10, +3.21]` | `-0.17 [-1.71, +1.35]` |
| `m6_pcgrad_deep` | `45.68` | `58.95` | **`59.43`** | `53.74` | `56.31` | `55.00` | `48.07` | `53.52 / 53.72` | `+0.24 [-0.43, +0.97]` (32/14/35) | **`+2.02 [+0.23, +4.34]`*** | `-0.98 [-2.11, +0.07]` |

*\* Statistically significant (`p < 0.05`, 10,000-resample paired bootstrap 95% CI strictly excludes 0).*

### 6.2 Diversity-Matched Control Check (`EnzBench-Dev 8+2`)
- **`v23_orbqm_dpo` warmed to `T=0.33/0.47`**: pocket diversity aligns to **`17.37%`** (matching `v23_base` `17.54%` & Official AR `17.42%`), while preserving **`metal = 69.51%` (`+0.95 pp`)** and **`covalent = 52.87%` (`+3.12 pp`)** — confirming genuine physical gains rather than low-entropy sharpening.
- **`evorl_v2_fixed` cooled to `T=0.28/0.43`**: pocket diversity **`18.21%`** (still above `v23_base` `17.54%`), yet `enz81` rises to **`53.88%` (`+0.58 pp`)** and zero-memory OOD **`late12` hits `54.74%` (`+1.01 pp` over Base)** — proving `evorl_v2_fixed`'s default-temperature recovery was mildly masked by its higher entropy (`19.21%`).

### 6.3 Dual-Tier 3D Verification: `109`-Enzyme Apo ESMFold (`n=218`) vs Official AR + True-Holo `Boltz-2` Paired Bootstrap 95% CI (`n=28`)

| Model (`8+2, T=0.31/0.46`) | **L4a Apo ESMFold (`n=218`)** `scTM` / `scRMSD` / `pktLoc` | **L4a** `TM>=.8` / `R<=2` / `P<=2` / `Strict` | **L4a** `ΔStrict` vs `Base 8+2` (95% CI) | **L4b True-Holo `Boltz-2` (`n=28`)** `ΔpktLoc` (95% CI) | **L4b** `ΔipTM` (95% CI) | **L4b** `ΔStrict` (95% CI) | **L4b** `ΔHoloPass` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `official_ar` (`AR T=0.10`) | `0.9498 / 2.227 / 1.129` | `97.71 / 72.48 / 81.65 / 68.35%` | `+3.21 [-1.84, +8.26]` | — | — | — | — |
| `v23_base_3p1` (`3+1`) | `0.9453 / 2.422 / 1.124` | `96.33 / 66.51 / 79.36 / 62.39%` | `-2.75 [-6.88, +1.84]` | — | — | — | — |
| `v23_base_8p2` (`8+2`) | `0.9471 / 2.274 / 1.052` | `96.79 / 70.64 / 81.65 / 65.14%` | 基线 | 基线 (`3.51 Å`) | 基线 (`0.757`) | 基线 (`32.1%`) | 基线 (`32.1%`) |
| `v23_orbqm_dpo` | `0.9469 / 2.278 / 1.064` | `96.79 / 69.27 / 82.11 / 65.14%` | `+0.00 [-3.67, +4.13]` | `-0.666 [-1.430, +0.057]` | **`+0.034 [+0.007, +0.061]`*** | `+10.7 [0.0, +21.4]` | **`+21.4 [+7.14, +39.29]`*** |
| `evorl_v2_fixed` | `0.9460 / 2.369 / 1.102` | `97.71 / 68.81 / 80.28 / 63.30%` | `-1.83 [-5.05, +1.38]` | `-0.641 [-1.514, +0.162]` | `-0.005 [-0.060, +0.044]` | `+3.6 [-7.14, +14.29]` | `+10.7 [-7.14, +28.57]` |
| `m1_soup_a035` | **`0.9481`** `/ 2.243 / 1.050` | `97.71 / 69.27 /` **`82.57`** `/ 64.22%` | `-0.92 [-5.51, +3.67]` | `-0.516 [-1.362, +0.345]` | `-0.021 [-0.090, +0.039]` | `+3.6 [0.0, +10.71]` | `+10.7 [-7.14, +28.57]` |
| `m4_cotrain_alt` | `0.9471 /` **`2.192`** `/ 1.046` | **`98.17`** `/ 69.27 / 79.36 / 62.84%` | `-2.29 [-6.88, +2.29]` | `-0.151 [-0.855, +0.515]` | `-0.019 [-0.080, +0.040]` | `+3.6 [-7.14, +14.29]` | `+3.6 [-14.29, +21.43]` |
| **`m5_pareto_spatial`** | `0.9467 / 2.286 /` **`1.039`** | **`98.17`** `/ 69.27 / 78.44 / 61.93%` | `-3.21 [-7.80, +1.38]` | **`-1.002 [-1.522, -0.525]`*** | **`+0.050 [+0.016, +0.087]`*** | **`+14.3 [+3.57, +25.00]`*** | **`+21.4 [+7.14, +35.71]`*** |
| `m6_pcgrad_deep` | `0.9474 / 2.223 / 1.045` | `97.71 / 69.72 / 81.19 / 64.68%` | `-0.46 [-4.13, +2.75]` | `+0.108 [-0.742, +0.999]` | `+0.019 [-0.026, +0.062]` | `+7.1 [0.0, +17.86]` | `+7.1 [-7.14, +21.43]` |

**Key Biophysical Takeaway (Why Dual-Tier 3D Matters)**:
- In **Apo ESMFold (`n=218`, no ligand present)**, `M4` (`scRMSD = 2.192 Å`), `M6` (`2.223 Å`), `M5` (`pktLoc = 1.039 Å`, `TM>=0.8 = 98.17%`), and `M1 Soup` (`pkt<=2Å = 82.57%`) surpass `Official LigandMPNN AR` on specific backbone/pocket metrics while `Strict` differences vs `V2.3-Base 8+2` lie within sampling noise (`95% CI` spans `0`).
- In **True-Holo `Boltz-2` (`n=28`, co-folded WITH native CCD ligands/metals, zero ESM-2 coupling)**, **`M5 (Pareto-Spatial Co-Train)`** delivers **statistically significant (`p < 0.05`) gains on ALL FOUR holo metrics simultaneously**: `ΔpktLoc = -1.002 Å [-1.522, -0.525]`, `ΔipTM = +0.050 [+0.016, +0.087]`, `ΔStrict = +14.3 pp [+3.57, +25.00]`, and `ΔHoloPass = +21.4 pp [+7.14, +35.71]`. Pockets optimized for real ligand coordination look neutral in ligand-free Apo ESMFold, yet lock into sub-2 Å geometry when co-folded with their actual catalytic ligand.

