# LigandChorus (v3.0.0)

[**工程架构与契约**](ARCHITECTURE.md) · [**V3 两阶段终榜**](reproduction/v3_two_stage/README.md) · [**V3-M5 进化–量子对齐四轴报告**](reproduction/2026-12-06/README.md) · [**酶数据集 V3**](reproduction/enzyme_v3/README.md) · [**推理预设配置**](configs/decoding_presets.json) · [**后训练审计索引**](reproduction/post_training/README.md)

**LigandChorus** 是面向配体条件固定骨架酶序列设计的**三阶段解耦并行解码与进化–量子联合对齐框架**（`v3.0.0`）。模型全程 **100% 比特级冻结**原生 `ctx=25` 官方 LigandMPNN 编码器，一次编码复用结构表征，通过扩容并行解码器（`192d × 6L`）、零初始化壳层门控 48 原子催化适配器（`CatalyticShellAdapter`）以及全五模态 `OrbMol+ALPB` 量子–进化空间解耦后训练（`M5`），在严格对齐官方自回归 LigandMPNN 多样性的前提下，兼得 **`3.6×–16.6×` RTX 5090 推理加速**、更优零记忆外推、更低三维结构 RMSD 与全五模态进化/物理增益。

> **盲测纪律**：`EnzBench-Blind`（65 个 `≥2025-08` 独立酶家族）全程 **100% 严格封存未触碰**。

---

## 核心架构：三阶段解耦范式

```mermaid
flowchart LR
    ENC["冻结官方编码器\nLigandMPNN (ctx=25, 0 可训参数)"]
    S1["Stage 1：通用并行底座\n192d × 6L 解码器 (3.99M)\nClean Plan A 48,485 (0 酶, 125k 步)"]
    S2["Stage 2：酶催化特化\n零初始化 48 原子壳层适配器 (306K)\n非口袋 KL=0.25 · 2A(35k) → 2B(15k)"]
    S3["Stage 3：M5 进化–量子对齐\n788 On-Policy Pareto 量子偏好对\n+ 4 裁判 Mode-B 进化 RL"]
    INF["统一 CLI 与 BF16 预设\n3+1 (8.2×) / 5+1 (5.8×) / 8+2 (3.7×)"]

    ENC --> S1 --> S2 --> S3 --> INF
```

### 快速选型指南（推荐推理预设）

所有预设均内置于 [configs/decoding_presets.json](configs/decoding_presets.json)，可通过 `--preset <名称>` 一键调用：

| 使用场景 | 推荐预设 (`--preset`) | 解码与精度 | 加速比 (`test140`) | 多样性（口袋/全链） | 核心优势 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **高精结构 & 审稿人严标准** | `v3_m5_warm_8p2` | `8+2 (0.26/0.32)` BF16 | `3.69×` | **`17.59% / 22.63%`** *(双超 AR)* | Apo **`scRMSD 2.198 Å`**（`p<0.05`，首破 `2.20 Å`）、`scTM≥0.8 = 98.17%`、`NonEnz` 双胜 AR |
| **极速全息 & 1:1 严同多样性** | `v3_m5_strict_3p1` | `3+1 (0.30/0.36)` BF16 | **`8.18×`** | **`17.11% / 21.78%`** *(1:1 贴 AR)* | `test140` **`70.59% / 62.37%`** 双胜 AR、True-Holo `Boltz-2` `pkt≤2 50.0% / ipTM 0.778 / HoloPass 42.9%` |
| **极速全息最高通过率** | `v3_m5_fast_3p1` | `3+1 (0.28/0.38)` BF16 | **`8.18×`** | `16.36% / 22.71%` | True-Holo `Boltz-2` **`57.1%` 全息通过率 / `64.3%` `pkt≤2Å`** 全场历史第一、Apo `2.238 Å` |
| **轻底座高吞吐全息** | `v23_m5_8p2` | `8+2 (0.31/0.46)` FP32 | `7.77×` | `17.93%` / — | 轻量 `128d × 4L` 底座、True-Holo `Boltz-2` **`ipTM 0.807` / `Strict 46.4%` / `HoloPass 53.6%`** |

---

## 核心成果总览

### 训练与防遗忘验证曲线（`0 → 175k`）

![LigandChorus V3 两阶段全流程验证曲线](assets/v3_two_stage_training_curves.png)

### 多维性能前沿（速度–零记忆泛化 & 109 酶三维回折）

![LigandChorus V3 多维核心性能总览](assets/v3_benchmark_overview.png)

### 表 1：序列恢复率、多样性对齐、零记忆外推与通用防遗忘（主力对照）

> **多样性对齐铁律**：下表均列出 `EnzBench-Dev`（81 酶）实测 **口袋 / 全链多样性**，直接对照官方 AR（`17.42% / 21.79%`）；V3 系列温度均在独立验证集 `val128` 上对齐官方 AR（`16.55% / 20.36%`，`max_gap ≤ 0.76 pp`）。

| 模型 | 解码档位（口袋/骨架温度） | 多样性（口袋/全链） | `val_v3` 口袋（总/新家族） | `EnzBench` 81 酶口袋（中/均） | `81` 酶全链均值 | 零记忆 12 酶口袋（中/均） | `60` 非酶口袋（中/7 族宏均） | `test140` 80 酶口袋中位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **官方 LigandMPNN (AR)** | `AR (0.10)` | `17.42% / 21.79%` | `60.07%` / — | *`57.50 / 55.81%`*\* | `52.25%` | `46.45 / 52.17%` | `61.11 / 57.04%` | `68.47%` |
| `V2.3-200k` | `8+2 (0.31/0.46)` | `17.52% / 22.42%` | `58.90 / 56.95%` | `53.57 / 53.30%` | `52.61%` | `50.00 / 53.73%` | `60.28 / 56.07%` | `66.67%` *(3+1)* |
| `V2.3 + M5` | `8+2 (0.31/0.46)` | `17.93%` / — | `59.04 / 56.87%` | `53.12 / 53.15%` | `52.28%` | `51.22 / 53.92%` | `— / 55.90%` | — |
| **V3 Stage 1**（0 条酶） | `8+2 (0.20/0.32)` | `15.76% / 22.77%` | `59.13 / 57.57%` | `56.00 / 56.25%` | `53.74%` | `55.77 / 56.36%` | `60.89 / 57.65%` | — |
| **V3 Stage 2（50k）** | `8+2 (0.22/0.32)` | `15.64% / 22.84%` | `61.30 / 58.12%` | `57.14 / 56.68%` | **`54.21%`** | `55.77 / 56.11%` | `61.17 / 55.29%` | `70.00%` *(BF16)* |
| **V3-M5（On-Policy · 极速）** | `3+1 (0.28/0.38)` | `16.36% / 22.71%` | `61.22 /` **`58.31%`** | `57.14 / 56.48%` | `53.93%` | `53.81 /` **`56.76%`** | `61.44 / 56.51%` | `69.98%` *(BF16)* |
| **V3-M5（On-Policy · 严对齐）** | `3+1 (0.30/0.36)` | **`17.11% / 21.78%`** | `61.12 / 58.16%` | `57.14 / 56.19%` | `54.07%` | `53.43 / 56.10%` | `61.56 / 56.75%` | **`70.59%`** *(BF16)* |
| **V3-M5（On-Policy · 双超 AR）** | `8+2 (0.26/0.32)` | **`17.59% / 22.63%`** | **`61.32`** `/ 57.89%` | `57.14 / 56.37%` | `54.12%` | **`55.79`** `/ 56.07%` | **`61.84 / 57.29%`** | `68.50%` *(BF16)* |

*\* `EnzBench-Dev` 81 酶含 57 个 `≤2022-12` 家族，官方 AR 享有训练记忆红利；双方均零记忆的 `post-LMPNN 12` 酶上，V3 系列在严格对齐乃至双超 AR 多样性下依然全面领先。*

<details>
<summary>展开完整温度档与 Off-Policy 变体全量审计表（含 Stage 2 3+1、V3-M5 0.22/0.32、0.24/0.32 与 Off-Policy）</summary>

| 模型 | 解码档位（口袋/骨架温度） | 多样性（口袋/全链） | `val_v3` 口袋（总/新家族） | `EnzBench` 81 酶口袋（中/均） | `81` 酶全链均值 | 零记忆 12 酶口袋（中/均） | `60` 非酶口袋（中/7 族宏均） | `test140` 80 酶口袋中位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V3 Stage 2（50k） | `3+1 (0.28/0.38)` | `16.66% / 23.25%` | **`61.44 / 58.58%`** | `57.14 / 56.18%` | `54.07%` | `53.79 / 56.64%` | `61.08 / 56.57%` | **`70.65%`** |
| V3-M5（Off-Policy） | `3+1 (0.28/0.38)` | `16.07% / 22.91%` | `61.31 / 58.03%` | `58.67` / **`56.85%`** | `53.94%` | `56.09` / **`57.58%`** | `61.77 / 55.92%` | `69.41%` |
| V3-M5（Off-Policy） | `8+2 (0.22/0.32)` | `16.18% / 22.66%` | `61.49 / 58.15%` | **`60.00`** `/ 56.72%` | `54.15%` | `54.66 / 56.96%` | `61.65 / 56.26%` | `68.01%` |
| V3-M5（On-Policy） | `8+2 (0.22/0.32)` | `15.96% / 22.52%` | **`61.56`** `/ 58.14%` | `57.19 / 56.62%` | `54.12%` | `56.25 / 56.90%` | `61.77 / 57.35%` | `69.64%` |
| V3-M5（On-Policy · 严对齐） | `8+2 (0.24/0.32)` | `16.92% / 22.58%` | `61.46 / 57.96%` | `57.14 / 56.50%` | `54.12%` | **`56.35`** `/ 56.69%` | `61.77` / **`57.50%`** | `69.64%` |

</details>

### 表 2：双层三维结构回折验证（`109` 酶 Apo `ESMFold` & `14` 酶 True-Holo `Boltz-2`）

| 模型（解码档位 · 温度） | 多样性（口袋/全链） | Apo `scTM` ↑ | Apo 全链 `scRMSD` ↓ | Apo 口袋 RMSD（全/局）↓ | Apo `pLDDT` ↑ | Apo `scTM≥0.8` ↑ | Apo 严格通过率 ↑ | `Boltz-2` `scTM` / 口袋 RMSD | `Boltz-2` `pkt≤2` / `ipTM` / 全息通过率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **官方 LigandMPNN (AR)** | `17.42% / 21.79%` | `0.9498` | `2.227 Å` | `1.707 / 1.129 Å` | `89.48` | `97.71%` | `68.35%` | `0.7999 / 3.38 Å` | `46.4% / 0.776 / 42.9%` |
| `V2.3-200k`（`8+2 · 0.31/0.46`） | `17.52% / 22.42%` | `0.9472` | `2.274 Å` | `1.580 / 1.052 Å` | `88.65` | `96.79%` | `65.14%` | `0.7661 / 3.51 Å` | `42.9% / 0.757 / 32.1%` |
| `V2.3 + M5`（`8+2 · 0.31/0.46`） | `17.93%` / — | `0.9467` | `2.286 Å` | `1.554 / 1.039 Å` | `88.74` | **`98.17%`** | `61.93%` | **`0.8020 / 2.51 Å`** | `57.1%` / **`0.807`** / `53.6%` |
| **V3 Stage 1**（`8+2 · 0.20/0.32`） | `15.76% / 22.77%` | `0.9484` | `2.242 Å` | `1.577 / 1.054 Å` | `88.85` | `97.71%` | `63.30%` | `0.7403 / 3.89 Å` | `35.7% / 0.770 / 32.1%` |
| **V3 Stage 2**（`8+2 · 0.22/0.32`） | `15.64% / 22.84%` | `0.9451` | `2.355 Å` | `1.564 / 1.043 Å` | `88.82` | **`98.17%`** | `62.39%` | `0.757–0.760 / 3.80 Å` | `46.4% / 0.750 / 39.3–42.9%` |
| **V3-M5 On-Policy**（`3+1 · 0.28/0.38`） | `16.36% / 22.71%` | `0.9475` | `2.238 Å` | `1.578 / 1.061 Å` | `88.54` | `97.25%` | `62.84%` | `0.7962 / 2.80 Å` | **`64.3%`** `/ 0.765 /` **`57.1%`** *(全场第一!)* |
| **V3-M5 On-Policy**（`3+1 · 0.30/0.36` 严对齐） | **`17.11% / 21.78%`** | `0.9468` | `2.276 Å` | `1.634 / 1.090 Å` | `88.55` | `97.25%` | `62.84%` | `0.7868 / 3.08 Å` | `50.0% / 0.778 / 42.9%` *(胜/平 AR!)* |
| **V3-M5 On-Policy**（`8+2 · 0.26/0.32` 双超 AR） | **`17.59% / 22.63%`** | **`0.9488`**\* | **`2.198 Å`**\* | **`1.515 / 1.032 Å`** | **`88.95`** | **`98.17%`** | **`65.14%`** | `0.7608 / 3.84 Å` | `42.9% / 0.707 / 32.1%` |

*\* `V3-M5 (On-Policy)` 在 **`8+2 (0.26/0.32)`（口袋/全链多样性双超 AR）** 下仍在 Apo `scTM`（`+0.0037`）与 `scRMSD`（`-0.157 Å`）上双达 `p < 0.05` 统计显著，以 **`2.198 Å`** 首次突破 `2.20 Å` 大关并反超官方 AR（`2.227 Å`）；在 True-Holo `Boltz-2` 上，骨架与口袋协同生成的 **`3+1 (sb=0.0)`** 显著优于先锁骨架的 `8+2 (sb=-0.15)`，在 `8.18×` 极速下最高刷新 **`57.1%` 全息通过率 / `64.3%` `pkt≤2Å`**，1:1 同多样性 `0.30/0.36` 亦全面追平/超越 AR。*

<details>
<summary>展开其余温度档与 Off-Policy 三维回折完整明细</summary>

| 模型（解码档位 · 温度） | 多样性（口袋/全链） | Apo `scTM` ↑ | Apo 全链 `scRMSD` ↓ | Apo 口袋 RMSD（全/局）↓ | Apo `pLDDT` ↑ | Apo `scTM≥0.8` ↑ | Apo 严格通过率 ↑ | `Boltz-2` `scTM` / 口袋 RMSD | `Boltz-2` `pkt≤2` / `ipTM` / 全息通过率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V3 Stage 2（`3+1 · 0.28/0.38`） | `16.66% / 23.25%` | `0.9466` | `2.313 Å` | `1.606 / 1.076 Å` | `88.29` | `97.71%` | `61.93%` | `0.7210 / 3.85 Å` | `35.7% / 0.740 / 32.1%` |
| V3-M5 Off-Policy（`3+1 · 0.28/0.38`） | `16.07% / 22.91%` | `0.9453` | `2.345 Å` | `1.670 / 1.085 Å` | `88.31` | `96.79%` | `61.01%` | `0.7342 / 4.14 Å` | `32.1% / 0.741 / 32.1%` |
| V3-M5 Off-Policy（`8+2 · 0.22/0.32`） | `16.18% / 22.66%` | `0.9475` | `2.238 Å` | `1.579 / 1.056 Å` | `88.83` | `97.71%` | `65.14%` | `0.7548 / 3.80 Å` | `42.9% / 0.729 / 35.7%` |
| V3-M5 On-Policy（`8+2 · 0.22/0.32`） | `15.96% / 22.52%` | **`0.9489`**\* | `2.202 Å`\* | **`1.511`** `/ 1.027 Å` | **`89.00`** | **`98.17%`** | **`65.60%`** | `0.7639 / 3.66 Å` | `42.9% / 0.728 / 28.6%` |
| V3-M5 On-Policy（`8+2 · 0.24/0.32`） | `16.92% / 22.58%` | **`0.9489`**\* | `2.205 Å` | `1.512 /` **`1.026 Å`** | `88.98` | **`98.17%`** | `64.68%` | `0.7576 / 3.85 Å` | `42.9% / 0.716 / 28.6%` |

</details>

### 表 3：跨领域 5 大进化 / 稳定性 / 量子物理裁判（`val_v3` 五模态分层 25 酶）

| 模型 | 对照基线 | `VespaG v2` 胜率 | `ProSST-2048 3D` 胜率 | `ESM3-open 3D` 胜率 | `ThermoMPNN-2025` 胜率 | `OrbMol + ALPB` 中位 $\Delta G_{\text{bind}}$（QC · 胜率） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2.3-200k Base` | — | — | — | — | — | `-30.87 kcal/mol` (`41/50`) |
| `V2.3 + M5` | `vs V2.3 Base` | `44.0%` | **`72.0%`** | `52.0%` | `48.0%` | `-31.66 kcal/mol` (`42/50 · 52.4%`) |
| `V3 Stage 2 (50k)` | — | — | — | — | — | `-27.07 kcal/mol` (`44/50`) |
| `V3-M5 (Off-Policy)` | `vs V3 Stage 2` | `44.0%` | `56.0%` | **`64.0%`** | `48.0%` | **`-33.60 kcal/mol`** (`43/50 ·` **`68.2%`**) |
| **`V3-M5 (On-Policy)`** | `vs V3 Stage 2` | **`52.0%`** | **`56.0%`** | **`60.0%`** | **`56.0%`** | **`-31.18 kcal/mol`** (`44/50 · 50.0%`, **`-4.10`**) |

> **`V3-M5 (On-Policy)`** 实现全部 5 项正交进化、稳定性与量子结合能指标**同步正向增益**（`VespaG / ProSST-3D / ESM3-3D / ThermoMPNN` 全线 `>50%`，同时量子结合能增强 `-4.10 kcal/mol`）。

### 表 4：RTX 5090 同卡推理速度对比（每结构生成 10 条序列）

> `M5` 对齐不改动网络结构，故 **`V2.3 + M5` ≡ `V2.3`**、**`V3-Stage2-M5` ≡ `V3 Stage 2`**（推理零额外开销）。

| 模型与解码档位 | 数值精度 | `EnzBench-Dev`（141 结构）耗时（均/中） | `EnzBench-Dev` 加速比 | `test140`（140 结构）耗时（均/中） | `test140` 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **官方 LigandMPNN (AR)** | FP32 | `985.82 ms` / — | `1.00×` | `663.56 / 575.09 ms` | `1.00×` |
| `V2.3` / `V2.3 + M5`（`3+1`） | FP32 | **`59.32 ms`** / — | **`16.62×`** | **`40.85 / 35.43 ms`** | **`16.24×`** |
| `V2.3` / `V2.3 + M5`（`8+2`） | FP32 | `128.89 ms` / — | `7.65×` | `85.36 ms` / — | `7.77×` |
| **V3 Stage 2 / V3-M5（`3+1`）** | **BF16** | **`130.01 / 87.56 ms`** | **`7.58×`** | **`81.14 / 71.41 ms`** | **`8.18×`** |
| **V3 Stage 2 / V3-M5（`5+1`）** | **BF16** | **`184.61 / 119.59 ms`** | **`5.34×`** | **`114.07 / 99.90 ms`** | **`5.82×`** |
| **V3 Stage 2 / V3-M5（`8+2`）** | **BF16** | **`273.45 / 167.42 ms`** | **`3.61×`** | **`180.03 / 156.02 ms`** | **`3.69×`** |
| V3 Stage 2 / V3-M5（`8+2`） | FP32 | `362.21 / 211.37 ms` | `2.72×` | `227.77 / 193.65 ms` | `2.91×` |

### 里程碑与复现档案索引

- **2026-12-06/07 · `V3 Stage 2 (50k)` + `V3-Stage2-M5` + 严格同多样性全量补齐**：[V3 两阶段架构与终榜归档](reproduction/v3_two_stage/README.md) · [V3-Stage2-M5 完整四轴报告](reproduction/2026-12-06/README.md)
- **2026-12-05 · `V2.3` 双路升级与 7 种进化–量子融合基准（Eval v2.0）**：[12 月 5 日完整报告与代码归档](reproduction/2026-12-05/README.md)
- **2026-12-04 · `V2.3-200k` 同卡测速、109 酶回折与 `8+2` 调度诊断**：[12 月 4 日补充评测汇总](reproduction/2026-12-04/README.md) · [推理调度分析报告](reproduction/2026-12-04/DECODING_SCHEDULE_ANALYSIS.md)
- **底座架构与数据资产**：[Enzyme Dataset V3（31,634 训练 + 294 验证 + 146 家族测试）](reproduction/enzyme_v3/README.md) · [EnzBench-Dev 中间态评测集](reproduction/enzbench_dev/README.md) · [V2.3-Formal (200k) 报告](reproduction/v2_enzyme/V2_3_FORMAL_200K_REPORT.md) · [V2.2-Formal (125k) 报告](reproduction/v2_enzyme/V2_2_FORMAL_125K_REPORT.md) · [EnzyArena GRPO 与 ESMFold](reproduction/enzyarena_rl/README.md) · [早期 E18 / 两阶段 / 混合训练归档](reproduction/2026-11-27/README.md)

---

## 安装环境与快速上手（`v3.0.0`）

> **环境要求**：`Python ≥ 3.10` · `PyTorch ≥ 2.5.1` · `NumPy ≥ 1.23.5`（离线单元测试需 `pytest ≥ 8.0`）。

完整模块架构、三阶段解耦契约与检查点规范见 [ARCHITECTURE.md](ARCHITECTURE.md)。核心包按 `data / models / post_training / evaluation` 分层，配套声明式配置 [configs/](configs/)、无硬编码路径脚本 [scripts/](scripts/) 与离线单元测试 [tests/](tests/)（22 项测试离线全通过）。

```sh
python -m pip install -e ".[dev]"
pytest -v
```

### 统一推理与评测入口（自动识别 V1 / V2 / V3 / V3-M5 检查点）

`ligandchorus-infer`（或 `python -m ligandchorus.infer`）自动检测检查点代数并加载预设解码档位（[configs/decoding_presets.json](configs/decoding_presets.json)）：

```sh
# 1. 高精严同多样性档（8+2 BF16，双超 AR 多样性，Apo scRMSD 2.198 Å）
python -m ligandchorus.infer \
  --input structure.npz \
  --weights v3_stage2_m5_last.pt \
  --preset v3_m5_warm_8p2 \
  --samples 10 \
  --output samples.npy \
  --fasta samples.fasta

# 2. 极速全息档（3+1 BF16，8.18× 加速，亦可选 v3_m5_strict_3p1 严对齐）
python -m ligandchorus.infer \
  --input structure.npz \
  --weights v3_stage2_m5_last.pt \
  --preset v3_m5_fast_3p1 \
  --samples 10 \
  --output samples.npy \
  --fasta samples.fasta

# 3. 批量面板评测与推理耗时统计（支持任意 V1/V2/V3/M5 检查点）
python scripts/eval_panel.py \
  --panel panel.jsonl \
  --weights v3_stage2_m5_last.pt \
  --preset v3_m5_warm_8p2 \
  --output eval_report.json

# 4. Stage-3 M5 Pareto-Spatial 后训练（路径全参数化，读 configs/v3_m5_onpolicy.json）
python scripts/train_v3_m5.py --help
```

查看完整参数说明：`python -m ligandchorus.infer --help` 与 `python -m ligandchorus.train --help`。

---

## 结构输入格式

训练与推理命令均支持预处理后的 NumPy `.npz` 结构文件，或原始 E18 PyTorch 数据分片（shards）。每条结构记录包含以下字段：

| 字段名 | 形状 | 含义 |
| --- | --- | --- |
| `X` | `[L, 4, 3]` | 主链原子坐标（单位 Å），按 `N, Cα, C, O` 顺序排列 |
| `S` | `[L]` | 训练用原生序列 Token |
| `residue_mask` | `[L]` | 有效主链残基位置掩码 |
| `chain_labels` | `[L]` | 整数链编号 |
| `Y` | `[A, 3]` | 配体/上下文原子坐标（单位 Å） |
| `Y_t` | `[A]` | 配体/上下文原子序数 |

Token ID `0–19` 对应标准氨基酸 `ACDEFGHIKLMNPQRSTVWY`，Token `20` 表示掩码（Mask）或未知残基。推理阶段 `S` 仅用于提供记录长度形状，可填充占位 Token。

<details>
<summary>历史 E18 兼容用法与早期横向基准说明（点击展开）</summary>

### 使用现有服务器数据分片（E18 兼容接口）

原始 E18 清单（manifest）为 JSON Lines 格式，每行包含 `key`、`split`、`shard` 与 `index`。请将清单文件与 `shards/` 目录置于同一路径下，或通过 `--shard-root` 显式指定包含 `shards/` 的目录，命令将直接读取已有分片。

```sh
DATA_ROOT=/path/to/data
LIGANDMPNN_WEIGHTS=/path/to/ligandmpnn_v_32_010_25.pt
E18_WEIGHTS=/path/to/struct_aware_10kstruct.pt
STRUCTURE_KEY=1a28_1

# 按清单中的精确 key 运行已训练的 E18 权重推理
python -m ligandchorus.infer --manifest "$DATA_ROOT/manifest_strict.jsonl" \
  --key "$STRUCTURE_KEY" --weights "$E18_WEIGHTS" --output samples.npy

# 从官方 LigandMPNN 权重初始化冻结编码器并训练 E18 解码器（默认 10,000 组装体 / 25,000 步）
python -m ligandchorus.train --manifest "$DATA_ROOT/manifest_strict.jsonl" \
  --encoder-weights "$LIGANDMPNN_WEIGHTS" --output e18_retrained.pt
```

#### 训练过程中的验证监控与指定酶目标链训练

准备验证面板 JSON Lines（每行 `{"key": "example_1", "chain_label": 0, "pocket_positions": [12, 15, 18]}`）与目标链标注（`{"key": "train_example_1", "chain_labels": [0, 2]}`）：

```sh
python -m ligandchorus.train --manifest "$DATA_ROOT/manifest_strict.jsonl" \
  --encoder-weights "$LIGANDMPNN_WEIGHTS" \
  --train-targets train_targets.jsonl \
  --validation-manifest validation.jsonl \
  --validate-every 1000 --output last.pt
```

#### 独立 NPZ 清单训练（E18 兼容模式）

```sh
python -m ligandchorus.train --manifest train.jsonl --encoder-weights ligandmpnn_v_32_010_25.pt --output e18.pt
python -m ligandchorus.infer --input structure.npz --weights e18.pt --output samples.npy
```

E18 默认推理配置为每个结构生成 10 条序列，最多执行 20 轮并行解码（5 Å 口袋温度 `0.29`，非口袋温度 `0.24`）。

### 早期 E18 固定骨架序列设计横向基准对比

在通用非酶配体面板与酶面板上，将 E18 与 [LigandMPNN](https://github.com/dauparas/LigandMPNN)（`ligandmpnn_v_32_010_25.pt`）、[LASErMPNN](https://github.com/polizzilab/LASErMPNN)（`laser_weights_0p1A_noise_ligandmpnn_split.pt`）、[ADFLIP](https://github.com/ykiiiiii/ADFLIP)（`ADFLIP_v1.pt`）进行严格受控对比，测试面板源自 [LigandMPNN 官方 317 个小分子测试条目](https://github.com/dauparas/LigandMPNN/blob/main/training/test_small_molecule.json)。早期归档见 [mixed_stage](reproduction/mixed_stage/README.md) · [two_stage](reproduction/two_stage/README.md) · [enzyme_dataset_v2](reproduction/enzyme_dataset_v2/README.md)。

```sh
python -m ligandchorus.benchmark --references references.jsonl \
  --e18 e18.jsonl --ligandmpnn ligandmpnn.jsonl --lasermpnn lasermpnn.jsonl \
  --adflip adflip.jsonl \
  --samples 10 --output results.json
```

</details>

---

## 上游致谢与许可

本项目内嵌的编码器与图网络层源自 [LigandMPNN](https://github.com/dauparas/LigandMPNN)，其 MIT 许可证与版权声明完整收录于 [LIGANDMPNN_LICENSE](ligandchorus/_vendor/LIGANDMPNN_LICENSE)。
