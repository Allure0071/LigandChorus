# LigandChorus

[单阶段 80/20 混合训练与 140 结构正式结果](reproduction/mixed_stage/README.md) · [混合训练报告](reproduction/mixed_stage/REPORT.md)  
[两阶段训练与 140 个结构的正式结果](reproduction/two_stage/README.md) · [两阶段报告 PDF](reproduction/two_stage/REPORT.pdf)  
[酶数据集 V2：8,487 清洗训练集与 59 家族时间外推测试集](reproduction/enzyme_dataset_v2/README.md) · [**酶数据集 V3：31,634 全模态全息训练集 + 294 验证集 + 146 家族测试集**](reproduction/enzyme_v3/README.md) · [**EnzBench-Dev (`test_dev_v3`) 中间态评测集与四模型榜单**](reproduction/enzbench_dev/README.md)  
[V2/V2.1/V2.2/V2.3 酶感知并行架构](reproduction/v2_enzyme/README.md) · [V2.2-Formal (125k) 报告](reproduction/v2_enzyme/V2_2_FORMAL_125K_REPORT.md) · [**V2.3-Formal (200k · Enzyme V3) 正式结果报告**](reproduction/v2_enzyme/V2_3_FORMAL_200K_REPORT.md) · [**V3 两阶段架构（Stage 1 纯通用并行底座 + Stage 2 酶催化特化）**](reproduction/v3_two_stage/README.md)  
[EnzyArena 实证驱动的酶活性 GRPO 强化学习](reproduction/enzyarena_rl/README.md) · [V2.2-125k GRPO 实测](reproduction/enzyarena_rl/docs/03_V2_2_125k_GRPO_StageA与ModeB实测报告.md) · [ESMFold 独立回折验证](reproduction/enzyarena_rl/docs/04_V2_2_125k_ESMFold独立三维回折验证报告.md) · [**全程 Mode-B 强化学习与基底协同方案 (D05)**](reproduction/enzyarena_rl/docs/05_全程ModeB强化学习与基底协同训练方案.md)

**LigandChorus** 是面向配体条件固定骨架酶序列设计的结构感知并行解码研究实现（源自 E18 架构，并持续演进至 V2.2 干净残差并行解码器与 GRPO 后训练体系）。模型冻结官方 LigandMPNN 编码器，训练轻量级图解码器以并行恢复被掩码的残基序列；推理从全掩码序列出发，复用一次编码得到的结构表征，并按空间区域（活性口袋 / 非口袋骨架）应用差异化采样温度。

[后训练评测归档](reproduction/post_training/README.md) 汇总 GRPO 与 QM-DPO 的公开结果和审计入口。

## 核心成果总览（主分支最新进展）

> **核心研究架构（`LigandChorus V3` 三阶段解耦范式）**：
> 1. **Stage 1（通用并行底座，0 条酶数据）**：100% 比特级冻结原生 `ctx=25` 官方 LigandMPNN 编码器，扩容并行解码器至 `192d × 6L`（`3.99M`），纯非酶 `Clean Plan A (48,485)` 训满 `125k` 步，独立证明并行解码器即可追平并局部反超官方 AR；
> 2. **Stage 2（酶催化特化，50k 步）**：在口袋壳层（`shell == True`）外挂零初始化 48 原子 `CatalyticShellAdapter`（`306K`），配合非口袋前向 KL 锚定（`λ=0.25`）与 `Phase 2A (35k 全量酶 V3) → Phase 2B (15k 纯 Tier-1 晶体精修)`，实现零遗忘的全模态催化能力跃升；
> 3. **Stage 3（`M5` Pareto-Spatial 进化–量子联合对齐）**：基于 `V3 Stage 2 (50k)` 现采五模态口袋，经 `OrbMol + GFN2-ALPB`（`92.35%` QC 通过率）与 Pareto 门控构建 `788` 条 100% on-policy 偏好对，联合 4 裁判在线 Mode-B 进化 RL 精修。
>
> **盲测纪律**：`EnzBench-Blind`（65 个 `≥2025-08` 独立酶家族）全程 **100% 严格封存未触碰**。

### 训练与防遗忘验证曲线（`0 → 175k`）

![LigandChorus V3 两阶段全流程验证曲线](assets/v3_two_stage_training_curves.png)

### 多维性能前沿（速度–零记忆泛化 & 109 酶三维回折）

![LigandChorus V3 多维核心性能总览](assets/v3_benchmark_overview.png)

### 表 1：序列恢复率、多样性对齐、零记忆外推与通用防遗忘对比

> **多样性对齐铁律**：下表所有模型均列出在 `EnzBench-Dev`（81 酶）上实测的 **口袋 / 全链多样性**，直接对照官方 AR 基线（`17.42% / 21.79%`）；V3 系列温度均在独立验证集 `val128` 上对齐官方 AR（`16.55% / 20.36%`，最大偏差 `≤ 0.76 pp`）。

| 模型 | 解码档位（口袋/骨架温度） | 多样性（口袋/全链） | `val_v3` 口袋（总/新家族） | `EnzBench` 81 酶口袋（中/均） | `81` 酶全链均值 | 零记忆 12 酶口袋（中/均） | `60` 非酶口袋（中/7 族宏均） | `test140` 80 酶口袋中位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **官方 LigandMPNN (AR)** | `AR (0.10)` | `17.42% / 21.79%` | `60.07%` / — | *`57.50 / 55.81%`*\* | `52.25%` | `46.45 / 52.17%` | `61.11 / 57.04%` | `68.47%` |
| `V2.3-200k` | `8+2 (0.31/0.46)` | `17.52% / 22.42%` | `58.90 / 56.95%` | `53.57 / 53.30%` | `52.61%` | `50.00 / 53.73%` | `60.28 / 56.07%` | `66.67%` *(3+1)* |
| `V2.3 + M5` | `8+2 (0.31/0.46)` | `17.93%` / — | `59.04 / 56.87%` | `53.12 / 53.15%` | `52.28%` | `51.22 / 53.92%` | `— / 55.90%` | — |
| **V3 Stage 1**（0 条酶） | `8+2 (0.20/0.32)` | `15.76% / 22.77%` | `59.13 / 57.57%` | `56.00 / 56.25%` | `53.74%` | `55.77 / 56.36%` | `60.89 / 57.65%` | — |
| **V3 Stage 2（50k）** | `3+1 (0.28/0.38)` | `16.66% / 23.25%` | **`61.44 / 58.58%`** | `57.14 / 56.18%` | `54.07%` | `53.79 / 56.64%` | `61.08 / 56.57%` | **`70.65%`** *(BF16)* |
| **V3 Stage 2（50k）** | `8+2 (0.22/0.32)` | `15.64% / 22.84%` | `61.30 / 58.12%` | `57.14 / 56.68%` | **`54.21%`** | `55.77 / 56.11%` | `61.17 / 55.29%` | `70.00%` *(BF16)* |
| **V3-M5（Off-Policy）** | `3+1 (0.28/0.38)` | `16.07% / 22.91%` | `61.31 / 58.03%` | `58.67` / **`56.85%`** | `53.94%` | `56.09` / **`57.58%`** | `61.77 / 55.92%` | `69.41%` *(BF16)* |
| **V3-M5（Off-Policy）** | `8+2 (0.22/0.32)` | `16.18% / 22.66%` | `61.49 / 58.15%` | **`60.00`** `/ 56.72%` | `54.15%` | `54.66 / 56.96%` | `61.65 / 56.26%` | `68.01%` *(BF16)* |
| **V3-M5（On-Policy）** | `3+1 (0.28/0.38)` | `16.36% / 22.71%` | `61.22 / 58.31%` | `57.14 / 56.48%` | `53.93%` | `53.81 / 56.76%` | `61.44 / 56.51%` | `69.98%` *(BF16)* |
| **V3-M5（On-Policy · 严对齐）** | `3+1 (0.30/0.36)` | **`17.11% / 21.78%`** | `61.12 / 58.16%` | `57.14 / 56.19%` | `54.07%` | `53.43 / 56.10%` | `61.56 / 56.75%` | **`70.59%`** *(BF16)* |
| **V3-M5（On-Policy）** | `8+2 (0.22/0.32)` | `15.96% / 22.52%` | **`61.56`** `/ 58.14%` | `57.19 / 56.62%` | `54.12%` | `56.25 / 56.90%` | `61.77 / 57.35%` | `69.64%` *(BF16)* |
| **V3-M5（On-Policy · 严对齐）** | `8+2 (0.24/0.32)` | `16.92% / 22.58%` | `61.46 / 57.96%` | `57.14 / 56.50%` | `54.12%` | **`56.35`** `/ 56.69%` | `61.77` / **`57.50%`** | `69.64%` *(BF16)* |
| **V3-M5（On-Policy · 双超 AR）** | `8+2 (0.26/0.32)` | **`17.59% / 22.63%`** | `61.32 / 57.89%` | `57.14 / 56.37%` | `54.12%` | `55.79 / 56.07%` | **`61.84`** `/ 57.29%` | `68.50%` *(BF16)* |

*\* `EnzBench-Dev` 81 酶含 57 个 `≤2022-12` 家族，官方 AR 享有训练记忆红利；双方均零记忆的 `post-LMPNN 12` 酶上，V3 系列最高领先官方 AR **`+9.90 / +5.41 pp`**；在严格同多样性（`8+2 0.26/0.32`，口袋/全链多样性双超 AR）下仍全面领先官方 AR。*

### 表 2：双层三维结构回折验证（`109` 酶 Apo `ESMFold` & `14` 酶 True-Holo `Boltz-2`）

| 模型（解码档位 · 温度） | 多样性（口袋/全链） | Apo `scTM` ↑ | Apo 全链 `scRMSD` ↓ | Apo 口袋 RMSD（全/局）↓ | Apo `pLDDT` ↑ | Apo `scTM≥0.8` ↑ | Apo 严格通过率 ↑ | `Boltz-2` `scTM` / 口袋 RMSD | `Boltz-2` `pkt≤2` / `ipTM` / 全息通过率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **官方 LigandMPNN (AR)** | `17.42% / 21.79%` | `0.9498` | `2.227 Å` | `1.707 / 1.129 Å` | `89.48` | `97.71%` | `68.35%` | `0.7999 / 3.38 Å` | `46.4% / 0.776 / 42.9%` |
| `V2.3-200k`（`8+2 · 0.31/0.46`） | `17.52% / 22.42%` | `0.9472` | `2.274 Å` | `1.580 / 1.052 Å` | `88.65` | `96.79%` | `65.14%` | `0.7661 / 3.51 Å` | `42.9% / 0.757 / 32.1%` |
| `V2.3 + M5`（`8+2 · 0.31/0.46`） | `17.93%` / — | `0.9467` | `2.286 Å` | `1.554 / 1.039 Å` | `88.74` | **`98.17%`** | `61.93%` | **`0.8020 / 2.51 Å`** | `57.1%` / **`0.807`** / `53.6%` |
| **V3 Stage 1**（`8+2 · 0.20/0.32`） | `15.76% / 22.77%` | `0.9484` | `2.242 Å` | `1.577 / 1.054 Å` | `88.85` | `97.71%` | `63.30%` | `0.7403 / 3.89 Å` | `35.7% / 0.770 / 32.1%` |
| **V3 Stage 2**（`3+1 · 0.28/0.38`） | `16.66% / 23.25%` | `0.9466` | `2.313 Å` | `1.606 / 1.076 Å` | `88.29` | `97.71%` | `61.93%` | `0.7210 / 3.85 Å` | `35.7% / 0.740 / 32.1%` |
| **V3 Stage 2**（`8+2 · 0.22/0.32`） | `15.64% / 22.84%` | `0.9451` | `2.355 Å` | `1.564 / 1.043 Å` | `88.82` | **`98.17%`** | `62.39%` | `0.757–0.760 / 3.80 Å` | `46.4% / 0.750 / 39.3–42.9%` |
| **V3-M5 Off-Policy**（`3+1 · 0.28/0.38`） | `16.07% / 22.91%` | `0.9453` | `2.345 Å` | `1.670 / 1.085 Å` | `88.31` | `96.79%` | `61.01%` | `0.7342 / 4.14 Å` | `32.1% / 0.741 / 32.1%` |
| **V3-M5 Off-Policy**（`8+2 · 0.22/0.32`） | `16.18% / 22.66%` | `0.9475` | `2.238 Å` | `1.579 / 1.056 Å` | `88.83` | `97.71%` | `65.14%` | `0.7548 / 3.80 Å` | `42.9% / 0.729 / 35.7%` |
| **V3-M5 On-Policy**（`3+1 · 0.28/0.38`） | `16.36% / 22.71%` | `0.9475` | `2.238 Å` | `1.578 / 1.061 Å` | `88.54` | `97.25%` | `62.84%` | `0.7962 / 2.80 Å` | **`64.3%`** `/ 0.765 /` **`57.1%`** *(全场第一!)* |
| **V3-M5 On-Policy**（`3+1 · 0.30/0.36` 严对齐） | **`17.11% / 21.78%`** | `0.9468` | `2.276 Å` | `1.634 / 1.090 Å` | `88.55` | `97.25%` | `62.84%` | `0.7868 / 3.08 Å` | `50.0% / 0.778 / 42.9%` *(胜/平 AR!)* |
| **V3-M5 On-Policy**（`8+2 · 0.22/0.32`） | `15.96% / 22.52%` | **`0.9489`**\* | `2.202 Å`\* | **`1.511`** `/ 1.027 Å` | **`89.00`** | **`98.17%`** | **`65.60%`** | `0.7639 / 3.66 Å` | `42.9% / 0.728 / 28.6%` |
| **V3-M5 On-Policy**（`8+2 · 0.24/0.32` 严对齐） | `16.92% / 22.58%` | **`0.9489`**\* | `2.205 Å` | `1.512 /` **`1.026 Å`** | `88.98` | **`98.17%`** | `64.68%` | `0.7576 / 3.85 Å` | `42.9% / 0.716 / 28.6%` |
| **V3-M5 On-Policy**（`8+2 · 0.26/0.32` 双超 AR） | **`17.59% / 22.63%`** | `0.9488`\* | **`2.198 Å`**\* | `1.515 / 1.032 Å` | `88.95` | **`98.17%`** | `65.14%` | `0.7608 / 3.84 Å` | `42.9% / 0.707 / 32.1%` |

*\* `V3-M5 (On-Policy)` 在 **`8+2 (0.26/0.32)`（口袋/全链多样性双超官方 AR！）** 下仍在 Apo `scTM`（`+0.0037`）与 `scRMSD`（`-0.157 Å`）上双达 `p < 0.05` 统计显著，且全链 **`scRMSD = 2.198 Å` 首次突破 `2.20 Å` 大关、正面超越官方 AR（`2.227 Å`）**；`8+2 (0.24/0.32)` 创 **`pkt_RMSD 局部 1.026 Å`** 全场最低；在 **True-Holo `Boltz-2`** 上，骨架与口袋协同生成的 **`3+1 (sb=0.0)`** 在 `7.58×–8.18×` BF16 极速档下于 `0.28/0.38` 刷新 **`57.1%` 全息通过率 / `64.3%` 口袋 `≤2 Å`** 纪录，严格 1:1 同多样性 `0.30/0.36` 同样全面追平/超越官方 AR（`pkt≤2 50.0%`、`ipTM 0.778`、`HoloPass 42.9%`、`test140` 80 酶中位 `70.59%` / 60 非酶 `62.37%` 双胜 AR）。*

### 表 3：RTX 5090 同卡推理速度对比（每结构生成 10 条序列）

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

- **2026-12-06 · `V3 Stage 2 (50k)` + `V3-Stage2-M5` + BF16/`test140` 测速**：[V3 两阶段架构与终榜归档](reproduction/v3_two_stage/README.md) · [V3-Stage2-M5 完整四轴报告](reproduction/2026-12-06/README.md)
- **2026-12-05 · `V2.3` 双路升级与 7 种进化–量子融合基准（Eval v2.0）**：[12 月 5 日完整报告与代码归档](reproduction/2026-12-05/README.md)
- **2026-12-04 · `V2.3-200k` 同卡测速、109 酶回折与 `8+2` 调度诊断**：[12 月 4 日补充评测汇总](reproduction/2026-12-04/README.md) · [推理调度分析报告](reproduction/2026-12-04/DECODING_SCHEDULE_ANALYSIS.md)
- **底座架构与数据资产**：[Enzyme Dataset V3（31,634 训练集 + 294 验证 + 146 家族测试）](reproduction/enzyme_v3/README.md) · [V2.3-Formal (200k) 报告](reproduction/v2_enzyme/V2_3_FORMAL_200K_REPORT.md) · [V2.2-Formal (125k) 报告](reproduction/v2_enzyme/V2_2_FORMAL_125K_REPORT.md) · [EnzyArena GRPO 与 ESMFold](reproduction/enzyarena_rl/README.md) · [11 月 27 日 E18 复现归档](reproduction/2026-11-27/README.md)

## 安装环境与工程架构

完整模块架构、三阶段解耦契约与检查点规范见 [ARCHITECTURE.md](ARCHITECTURE.md)。核心包按 `data / models / post_training / evaluation` 分层，配套声明式配置 [configs/](configs/)、无硬编码路径脚本 [scripts/](scripts/) 与离线单元测试 [tests/](tests/)；历史实验与论文归档完整保留于 [reproduction/](reproduction/)。

```sh
python -m pip install -e ".[dev]"
pytest -v
```

### 统一推理入口（自动识别 V1 / V2 / V3 / V3-M5 检查点）

`ligandchorus-infer`（或 `python -m ligandchorus.infer`）自动检测检查点代数并加载预设解码档位（[configs/decoding_presets.json](configs/decoding_presets.json)）：

```sh
# V3-M5 极速全息档（3+1 BF16，可选同时导出 FASTA）
python -m ligandchorus.infer \
  --input structure.npz \
  --weights v3_stage2_m5_last.pt \
  --preset v3_m5_fast_3p1 \
  --samples 10 \
  --output samples.npy \
  --fasta samples.fasta

# 批量面板评测与推理耗时统计（支持任意 V1/V2/V3/M5 检查点）
python scripts/eval_panel.py \
  --panel panel.jsonl \
  --weights v3_stage2_m5_last.pt \
  --preset v3_m5_prec_8p2 \
  --output eval_report.json

# Stage-3 M5 Pareto-Spatial 后训练（路径全参数化，读 configs/v3_m5_onpolicy.json）
python scripts/train_v3_m5.py --help
```

查看完整参数说明：`python -m ligandchorus.infer --help` 与 `python -m ligandchorus.train --help`。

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

## 使用现有服务器数据分片

原始 E18 清单（manifest）为 JSON Lines 格式，每行包含 `key`、`split`、`shard` 与 `index`。请将清单文件与 `shards/` 目录置于同一路径下，或通过 `--shard-root` 显式指定包含 `shards/` 的目录，命令将直接读取已有分片。

先将以下环境变量指向服务器数据目录及两个本地权重文件：

```sh
DATA_ROOT=/path/to/data
LIGANDMPNN_WEIGHTS=/path/to/ligandmpnn_v_32_010_25.pt
E18_WEIGHTS=/path/to/struct_aware_10kstruct.pt
STRUCTURE_KEY=1a28_1
```

按清单中的精确 `key` 对指定结构运行已训练的 E18 权重推理：

```sh
python -m ligandchorus.infer --manifest "$DATA_ROOT/manifest_strict.jsonl" \
  --key "$STRUCTURE_KEY" --weights "$E18_WEIGHTS" --output samples.npy
```

如需重新训练，请从官方 LigandMPNN 权重初始化冻结编码器。训练脚本默认按清单顺序选取前 10,000 个 `split=train` 组装体，并训练解码器 25,000 个优化步：

```sh
python -m ligandchorus.train --manifest "$DATA_ROOT/manifest_strict.jsonl" \
  --encoder-weights "$LIGANDMPNN_WEIGHTS" --output e18_retrained.pt
```

服务器端流程已在 PyTorch 2.5.1 与 NumPy 1.23.5 环境下验证通过，请使用可信项目存储中的数据分片。

### 训练过程中的验证监控

准备一份固定的 JSON Lines 验证面板，每行指定结构清单 `key`、数值型 `chain_label` 以及该记录中基于 0 索引的 `pocket_positions`。每个 `key` 必须显式指向 `split=valid` 记录；请针对所选配体预先计算口袋标注，并仅提供目标链上有效且已知的残基位置。验证面板单行示例：

```json
{"key": "example_1", "chain_label": 0, "pocket_positions": [12, 15, 18]}
```

```sh
python -m ligandchorus.train --manifest "$DATA_ROOT/manifest_strict.jsonl" \
  --encoder-weights "$LIGANDMPNN_WEIGHTS" --validation-manifest validation.jsonl \
  --validate-every 1000 --output last.pt
```

验证将在每个指定间隔步以及最终优化步自动执行，输出目标链掩码交叉熵损失，以及结构级中位数指标（目标链恢复率、口袋恢复率、口袋平均两两序列多样性）。验证默认使用 E18 采样配置为每个结构生成 10 条序列；`--validation-seed` 用于固定跨检查点的掩码与采样随机种子。训练将把最早达到最高验证口袋恢复率的检查点保存为 `best.pt`，最终权重保存至 `--output`；两者均包含完整的模型状态字典，可直接用于 `ligandchorus.infer`。

### 指定酶目标链监督训练

使用 `--train-targets train_targets.jsonl` 可在截断 `--structures` 数量之前，筛选出带有明确链标注的 `split=train` 记录。该文件使用结构记录 `key` 与对应的数值型 `chain_labels`（需由经核验的链标注生成）。单行示例：

```json
{"key": "train_example_1", "chain_labels": [0, 2]}
```

模型会保留完整的复合物三维几何上下文，仅列表内目标链上的有效已知残基参与掩码训练损失计算；掩码训练与验证期间，目标掩码外的原生序列 Token 均会被隐藏。该参数可与 `--validation-manifest` 联合使用。

## 使用独立 NPZ 文件输入

独立训练清单为 JSON Lines 格式，每行以 `{"path": "structures/example.npz"}` 指定一个训练组装体（相对路径基于清单文件所在目录解析）。训练时传入官方 `ligandmpnn_v_32_010_25.pt` 以初始化冻结编码器，推理时加载输出的完整 E18 状态字典即可：

```sh
python -m ligandchorus.train --manifest train.jsonl --encoder-weights ligandmpnn_v_32_010_25.pt --output e18.pt
python -m ligandchorus.infer --input structure.npz --weights e18.pt --output samples.npy
```

默认推理配置为每个结构生成 10 条序列，最多执行 20 轮并行解码；采样器对 Cα 距上下文原子 5 Å 以内的口袋位置使用温度 `0.29`，其余位置使用温度 `0.24`。解码过程保留已采样残基，并在所有掩码位置均被填充后自动停止，输出为对应原始主链位置的采样 Token ID。模型权重与结构数据集需单独提供。

## 固定骨架序列设计横向基准对比

在通用非酶配体面板与酶面板上，将 E18 与 LigandMPNN、LASErMPNN、ADFLIP 进行严格受控对比：所有模型输入完全一致的主链坐标、配体几何、目标残基映射与采样条数；对所有模型隐藏目标链原生氨基酸身份与侧链坐标；仅在评测阶段使用原生侧链重原子来界定距指定配体 5 Å 以内的活性口袋位置。

| 模型 | 检查点与推理配置说明 |
| --- | --- |
| E18 | 使用在酶验证面板上选定的检查点。 |
| [LigandMPNN](https://github.com/dauparas/LigandMPNN) | 使用官方发布的 `ligandmpnn_v_32_010_25.pt`（开启配体上下文）。 |
| [LASErMPNN](https://github.com/polizzilab/LASErMPNN) | 使用官方发布的 `laser_weights_0p1A_noise_ligandmpnn_split.pt` 并记录配体预处理方式。 |
| [ADFLIP](https://github.com/ykiiiiii/ADFLIP) | 使用官方发布的 `ADFLIP_v1.pt` 单结构模式，记录采样调度与步数/置信度阈值。 |

外部基线均直接使用官方发布权重、不作微调；各模型的采样超参须在测试前于验证集/开发集上完成标定并锁定。跨模型统一采样条数，并在对比计算开销时如实记录推理速度、硬件型号与解码步数。

测试面板源自 [LigandMPNN 官方 317 个小分子测试条目](https://github.com/dauparas/LigandMPNN/blob/main/training/test_small_molecule.json)。冻结面板前，按与配体接触的目标链对每个合格条目进行酶/非酶分类，并与 E18 训练/验证集及三项外部基线的公开参考集执行精确条目与同源性泄露审计；在定稿训练前保留测试家族，并记录所有核查过的参考集。更晚时间窗口的时间外推盲测集须独立报告。

评测脚本读取一份参考 JSON Lines 文件以及每个模型的一份规范化预测文件（每条结构占一行）。参考行包含 `key`、`residue_ids`、`native_sequence` 与 0 索引 `pocket_positions`；预测行包含 `key`、相同顺序的 `residue_ids` 与采样 `sequences`。请将原始输出规范化对齐至目标链残基顺序，并从采样列表中排除任何输入或参考序列；同时随预测结果妥善归档输入文件、残基映射、代码版本、权重校验和、推理配置与随机种子。重复采样计入采样预算，且相同序列对之间的成对距离计为 0。

```sh
python -m ligandchorus.benchmark --references references.jsonl \
  --e18 e18.jsonl --ligandmpnn ligandmpnn.jsonl --lasermpnn lasermpnn.jsonl \
  --adflip adflip.jsonl \
  --samples 10 --output results.json
```

评测报告会输出逐结构的目标链恢复率、口袋恢复率、口袋平均两两序列距离，以及跨结构的均值与中位数汇总。每个参与对比的模型均须提供完整的对齐预测集合。`--rfd4-proteina` 仅限用于带有独立重叠审计与独立输出文件的补充评测。历史 `benchmark_outputs` 转换工具仍予保留，用于复现早期结果。

## 上游致谢与许可

本项目内嵌的编码器与图网络层源自 [LigandMPNN](https://github.com/dauparas/LigandMPNN)，其 MIT 许可证与版权声明完整收录于 [LIGANDMPNN_LICENSE](ligandchorus/_vendor/LIGANDMPNN_LICENSE)。
