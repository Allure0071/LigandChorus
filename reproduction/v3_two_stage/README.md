# LigandChorus V3 Two-Stage 架构与实测归档（Stage 1 通用并行底座 + Stage 2 酶催化特化）

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

本目录归档 **LigandChorus V3 两阶段架构** 的模型定义、训练/评测脚本、消融实证、检查点 SHA256 清单与阶段性完整结果。

> **核心研究叙事**：彻底解耦「**通用固定骨架并行化（Stage 1，0 条酶数据）**」与「**酶催化活性位点特化（Stage 2，48 原子壳层适配器 + 纯晶体抛光）**」，清晰回答相对官方自回归 LigandMPNN 的双重优势来源。  
> **严格盲测纪律**：`EnzBench-Blind`（65 个 `≥2025-08` 独立酶家族）全程严格封存未触碰。

---

## 一、目录索引

- **模型定义**：
  - [`models/v3_stage1_model.py`](models/v3_stage1_model.py) — `LigandChorusV3Base`（100% 比特级冻结原生 `ctx=25` 官方编码器 + `192d × 6L` Clean-Residual & Zero-Init Gated EdgeUpdate 并行解码器，`3,992,852` 参数）
  - [`models/v3_stage2_model.py`](models/v3_stage2_model.py) — `CatalyticShellAdapter`（零初始化壳层门控 48 原子催化适配器，`306,240` 参数，仅作用于 `shell == True`）
- **训练与评测脚本**：
  - [`scripts/train_v3_stage1_base.py`](scripts/train_v3_stage1_base.py) — 正式 Stage 1（125k 步纯非酶 Clean Plan A）+ 自动双模式校准 + `EnzBench-Dev` + 109 酶 ESMFold
  - [`scripts/fix_stage1_8p2_calib_esmfold.py`](scripts/fix_stage1_8p2_calib_esmfold.py) — 扩展 `8+2` 温度下界网格校准修正 + `EnzBench-Dev` + 109 酶 ESMFold
  - [`scripts/train_v3_stage2_enzyme.py`](scripts/train_v3_stage2_enzyme.py) — 正式 Stage 2（Phase 2A 35k 全量酶 V3 + Phase 2B 15k 纯 Tier-1 晶体抛光 + 非口袋 KL 锚点 `λ=0.25`）
  - [`scripts/eval_v3_step1_boltz2_bf16.py`](scripts/eval_v3_step1_boltz2_bf16.py) — Step 1 补充评测（RTX 5090 `EnzBench-Dev` FP32/BF16 测速 + True-Holo `Boltz-2` 补齐 `Official AR / Stage 1 / Stage 2` + `Stage 2 3+1` 109 酶 ESMFold）
  - [`scripts/bench_v3_test140_speed.py`](scripts/bench_v3_test140_speed.py) — RTX 5090 `test140`（140 结构 × 10 序列）FP32/BF16 同卡测速与 `V3 Stage 2` 精度核验
  - [`scripts/eval_v3_m5_3p1_suite.py`](scripts/eval_v3_m5_3p1_suite.py) — `V3-Stage2-M5`（On-Policy & Off-Policy）`3+1` 极速档补测（`test140` + True-Holo `Boltz-2` + 109 酶 Apo `ESMFold`）
  - [`scripts/eval_v3_m5_calib_boltz2.py`](scripts/eval_v3_m5_calib_boltz2.py) — `V3-Stage2-M5 (On-Policy)` 独立 `val128` 严格同多样性重校准 + `EnzBench-Dev` + True-Holo `Boltz-2` 机理核验
  - [`scripts/eval_v3_m5_calib_full_fill.py`](scripts/eval_v3_m5_calib_full_fill.py) — 方案 B 三档严格同多样性配置全量补齐（`val_v3` + `test140` + `109` 酶 Apo `ESMFold` + Bootstrap 95% CI）
  - [`scripts/pilot_stage2_enzyme_spec.py`](scripts/pilot_stage2_enzyme_spec.py) / [`scripts/pilot_stage2b_shell_adapter.py`](scripts/pilot_stage2b_shell_adapter.py) — 架构消融 Pilot 2a（反面：解冻编码器 `V_C` + 强切 `ctx=48`）与 Pilot 2b（正面：冻结编码器 + 壳层门控适配器）
- **资产与结果**：
  - [`checkpoints.json`](checkpoints.json) — 服务器权重路径与完整 SHA256 校验清单（二进制 `.pt` 按仓库 `.gitignore` 规则不入 git 库）
  - `results/` — 全部校准表、训练验证曲线、正式报告与 109 酶逐例 ESMFold JSONL

---

## 二、五大核心改造（相对 `V2.3-200k`）

1. **两阶段范式解耦**：Stage 1 使用 **100% 纯非酶 `planA_general_clean_48485`（0 条酶数据）** 训满 `125k` 步；Stage 2 从锁定 `stage1_last.pt`（SHA256 `363f26b7...`）出发专注酶催化特化。
2. **解码器扩容 + 高上下文偏置训练**：官方 LigandMPNN 编码器保持 **100% 比特级冻结（原生 `ctx=25`）**；并行解码器由 `128d × 4L (1.17M)` 扩容至 **`192d × 6L (3.99M)`**；采用 **60% 高上下文偏置掩码 + 40% 自条件 Remask 纠错**，直接对齐多步并行精修。
3. **零初始化壳层门控 48 原子 `CatalyticShellAdapter`（Stage 2 专属）**：独立读取最近 48 个配体原子，编码 `38d` 物理/化学特征（16 维虚拟-Cβ RBF、8 维 Cα RBF、4 维局部标架方向、9 类周期表催化元素分组、1 维**共价邻近指示**）与 `12d` 多壳层全局摘要（含配体空间展布 `spread` 与最近金属距离），经 4 头跨注意力严格仅在 `shell == True` 残基上以零门控注入，保证 Step 0 比特级无漂移且非口袋骨架 0 干扰。
4. **防遗忘双保险 + 两阶段酶晶体课程（Stage 2）**：在非口袋掩码残基（`~shell`）上施加 **`kl_non_shell = 0.25`** 前向 KL 锚定至冻结 Stage 1 副本，口袋壳层零 KL 束缚 + `pocket_weight = 1.6`；差分学习率（Adapter `2.0e-4` / Decoder `3.0e-5`）；Phase 2A（35k，75% 酶 V3 温和短板加权 + 25% Plan A）→ Phase 2B（15k，75% 纯 Tier-1 实验晶体酶零抖动抛光 + 25% Plan A）。
5. **推理端 `8+2 (sb=-0.15)` 壳层后置精修 + 扩展双模式多样性校准**：骨架先定型、口袋后定型再经 2 轮 20% Remask 消除并行侧链冲突，并将 `8+2` 校准网格下扩至 `outside ∈ [0.24..0.36]` 消除骨架过热。

---

## 三、核心实测结果

### 1. Stage 1 通用并行底座（`125k` 步，0 条酶数据，已锁定）

| 模型（模式 / 温度） | `EnzBench-Dev` 81 酶口袋 (中/均) | `81` 酶整链均值 | **`post-LMPNN 12` 零记忆 (中/均)** | `NonEnz-60` (中/7 族) | ESMFold `scTM` / `scRMSD` | ESMFold `pkt_RMSD` (全/局) | ESMFold `pLDDT` / `scTM≥0.8` | ESMFold `≤2Å` / `Strict` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2.3-200k` (`3+1`, 含酶) | 54.55 / 53.23% | 52.59% | 51.37 / 54.15% | 61.77 / 57.72% | 0.9453 / 2.422 Å | 1.674 / 1.124 Å | 88.30 / 96.33% | 66.51 / 62.39% |
| `V2.3-200k` (`8+2 warm`, 含酶) | 53.57 / 53.30% | 52.61% | 49.61 / 53.66% | 60.28 / 56.07% | 0.9472 / 2.274 Å | 1.580 / 1.052 Å | 88.65 / 96.79% | 70.64 / 65.14% |
| **V3 Stage 1 (`3+1`, `0.28/0.38`)** *(0 酶)* | **57.14 / 55.64%** | 53.60% | 52.22 / 53.97% | 60.94 / 56.84% | — | — | — | — |
| **V3 Stage 1 (`8+2 calfix`, `0.20/0.32`)** *(0 酶)* | 56.00 / **56.25%** | **53.74%** *(胜 AR +1.49)* | **55.77 / 56.36%** *(胜 AR +9.32/+4.19)* | 60.89 / **57.65%** *(胜 AR +0.61)* | **0.9484 / 2.242 Å** | **1.577 / 1.054 Å** *(双胜 AR!)* | **88.85 / 97.71%** *(平 AR!)* | 67.89 / 63.30% |
| `Official LigandMPNN (AR)` *(含 57/81 记忆)* | *57.50 / 55.81%\** | 52.25% | 46.45 / 52.17% | 61.11 / 57.04% | 0.9498 / 2.227 Å | 1.707 / 1.129 Å | 89.48 / 97.71% | 72.48 / 68.35% |

- **五大模态亮点（`Stage 1 8+2 calfix`，0 酶）**：`catalytic_metal` **`77.39%`**（超 AR `+4.08 pp`）、`short_peptide` **`55.44%`**（超 AR `+6.52 pp`）、`multi_ligand` **`52.30%`**（超 AR `+0.25 pp`、超 V2.3 `+5.22 pp`）；仅 **`covalent` (`45.34%`)** 与 `organic_small_mol` (`50.38%`) 低于 AR/V2.3，为 Stage 2 留出清晰催化特化靶点。

### 2. Stage 2 酶催化特化完整走势（`Step 0 → 50,000`，Phase 2A 35k + Phase 2B 15k 纯晶体抛光已完训）

| 步数 | `val_v3` Pocket | `val_v3` In-Fam | **`val_v3` Novel Fam** | `val_v3` Chain | **`val_v3` LOO** | `val_v3` `covalent` | **`val128` Pocket / Chain** (防遗忘) | `gate` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0 (Stage 1 锁死起点) | 59.13% | 59.86% | 57.57% | 57.22% | 63.40% | 61.11% | 55.73% / 55.82% | `0.0000` |
| 15k (Phase 2A) | 59.58% | 60.74% | 57.13% | 57.27% | 64.68% | 60.92% | 56.22% / 55.84% | `0.0130` |
| 30k (Phase 2A) | 60.21% | 61.43% | 57.61% | 57.53% | 65.17% | 60.83% | 55.79% / 55.88% | `0.0203` |
| 35k (Phase 2A 收官) | 60.31% (`+1.18`) | 61.48% (`+1.62`) | 57.83% (`+0.26`) | 57.57% (`+0.35`) | 64.87% | 61.55% (`+0.44`) | 56.25% / 55.94% | `0.0217` |
| 40k (Phase 2B-T1) | 60.55% (`+1.42`) | 61.77% (`+1.91`) | 57.94% (`+0.36`) | 57.72% (`+0.50`) | **65.66%** | 61.51% (`+0.40`) | **56.67%** / 56.06% | `0.0213` |
| 45k (Phase 2B-T1) | 60.95% (`+1.82`) | 62.41% (`+2.55`) | 57.83% (`+0.25`) | 57.79% (`+0.57`) | 65.51% | **62.92%** (`+1.81`) | 56.26% / 56.15% | `0.0217` |
| **50k (Stage 2 终版)** | **61.44%** (`+2.31`) | **62.79%** (`+2.93`) | **58.58%** (`+1.00`) | **57.84%** (`+0.62`) | 65.30% | 62.35% (`+1.24`) | 56.45% / **56.16%** (`+0.72/+0.34`) | **`0.0220`** |

**Stage 2 (`50k`) 双模式校准、`EnzBench-Dev` 与 109 酶 ESMFold 终榜**（完整 JSON 见 [`results/stage2_final_report.json`](results/stage2_final_report.json)）：
- **`3+1`（`T=0.28/0.38`, `max_gap=0.76pp`）**：`81` 酶口袋 **`57.14% / 56.18%`**、整链 `54.07%`、`post-LMPNN 12` **`53.79% / 56.64%`**、`multi_ligand` `53.35%`、`NonEnz-60` `61.08% / 56.57%`（`149.3 ms, 6.60×`）。
- **`8+2`（`T=0.22/0.32, sb=-0.15`, `max_gap=0.67pp`）**：`81` 酶口袋 **`57.14% / 56.68%`**（超 AR `+0.87 pp`）、整链 **`54.21%`**（超 AR `+1.96 pp`）、`post-LMPNN 12` **`55.77% / 56.11%`**（超 AR `+9.32/+3.94 pp`）、`multi_ligand` **`53.67%`**、`EC 1` **`48.49%`**、`NonEnz-60` `61.17% / 55.29%`（`353.4 ms, 2.79×`）。
- **109 酶 Apo ESMFold（`8+2, T=0.22/0.32`, `n=218`）**：`scTM = 0.9451`、`scRMSD = 2.355 Å`、`pkt_RMSD 全局 = 1.564 Å`（胜 AR `1.707 Å` & Stage 1 `1.577 Å`）、`pkt_RMSD 局部 = 1.043 Å`（胜 AR `1.129 Å` & Stage 1 `1.054 Å`）、`pLDDT = 88.82`、`pocket_pLDDT = 87.58`、**`scTM ≥ 0.8 = 98.17%`**（胜 AR `97.71%`）、`scRMSD ≤ 2 Å = 67.89%`、`pkt ≤ 2 Å = 80.28%`、`Strict = 62.39%`。
- **109 酶 Apo ESMFold（`3+1` 极速档, `T=0.28/0.38`, `n=218`）**（见 [`results/step1_boltz2_bf16_report.json`](results/step1_boltz2_bf16_report.json) 与 [`results/esmfold_109_stage2_3p1.per_case.jsonl`](results/esmfold_109_stage2_3p1.per_case.jsonl)）：`scTM = 0.9466`、`scRMSD = 2.313 Å`（胜 `V2.3 3+1` `2.422 Å`）、`pkt_RMSD 全局 = 1.606 Å`（胜 AR `1.707 Å`）、`pkt_RMSD 局部 = 1.076 Å`（胜 AR `1.129 Å`）、`pLDDT = 88.29`、**`scTM ≥ 0.8 = 97.71%`**（平 AR）、`scRMSD ≤ 2 Å = 66.97%`、`pkt ≤ 2 Å = 78.44%`、`Strict = 61.93%`。

### 3. RTX 5090 同卡测速（FP32 vs BF16 · `EnzBench-Dev` & `test140`）与 True-Holo `Boltz-2` 基准补全

原始数据见 [`results/step1_boltz2_bf16_report.json`](results/step1_boltz2_bf16_report.json) 与 [`results/v3_test140_speed_report.json`](results/v3_test140_speed_report.json)。注：`V3-Stage2-M5` 与 `V3 Stage 2` 架构完全一致，推理速度零额外开销。

| 模型与解码档位 | 精度 | `EnzBench-Dev` 耗时 (均/中) | `EnzBench-Dev` 加速比 | `test140` 耗时 (均/中) | `test140` 加速比 | `test140` 80 酶口袋 (中/均) | `test140` 60 非酶 (中/7 族) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方 LigandMPNN (AR) | FP32 | `985.82 ms` / — | `1.00×` | `663.56 / 575.09 ms` | `1.00×` | `68.47%` / — | `61.88%` / — |
| `V2.3-200k` / `V2.3 + M5` (`3+1`) | FP32 | `59.32 ms` / — | `16.62×` | `40.85 / 35.43 ms` | `16.24×` | `66.67%` / — | `63.15% / 58.02%` |
| `V2.3-200k` / `V2.3 + M5` (`8+2`) | FP32 | `128.89 ms` / — | `7.65×` | `85.36 ms` / — | `7.77×` | — | — |
| V3 Stage 1 (`3+1`) | FP32 / **BF16** | — | — | `96.21` / **`78.54 ms`** | `6.90×` / **`8.45×`** | — | — |
| V3 Stage 1 (`8+2`) | FP32 / **BF16** | — | — | `224.66` / **`177.45 ms`** | `2.95×` / **`3.74×`** | — | — |
| **V3 Stage 2 / V3-M5 (`3+1`)** | FP32 | `161.83 / 107.70 ms` | `6.09×` | `99.29 / 85.20 ms` | `6.68×` | `70.28 / 68.01%` | **`61.94`** `/ 55.91%` |
| **V3 Stage 2 / V3-M5 (`3+1`)** | **BF16** | **`130.01 / 87.56 ms`** | **`7.58×`** | **`81.14 / 71.41 ms`** | **`8.18×`** | **`70.65 / 68.07%`** | `61.25 / 56.55%` |
| **V3 Stage 2 / V3-M5 (`5+1`)** | **BF16** | **`184.61 / 119.59 ms`** | **`5.34×`** | **`114.07 / 99.90 ms`** | **`5.82×`** | `70.28 / 67.98%` | `60.24 / 56.27%` |
| **V3 Stage 2 / V3-M5 (`8+2`)** | FP32 | `362.21 / 211.37 ms` | `2.72×` | `227.77 / 193.65 ms` | `2.91×` | `69.44 / 67.91%` | `61.44 / 57.10%` |
| **V3 Stage 2 / V3-M5 (`8+2`)** | **BF16** | **`273.45 / 167.42 ms`** | **`3.61×`** | **`180.03 / 156.02 ms`** | **`3.69×`** | `70.00 / 67.68%` | `61.10 / 56.23%` |

- **True-Holo `Boltz-2`（`n=28`, 14 WT 可折叠原生 CCD 酶，无 MSA 单序列）统一补充对照**：
  - `Official LigandMPNN (AR)`：`scTM = 0.7999`, `scRMSD = 4.60 Å`, `pktLoc = 3.38 Å`, `RMSD≤2Å = 39.3%`, `pkt≤2Å = 46.4%`, `Strict = 35.7%`, `ipTM = 0.776`, `HoloPass = 42.9%`
  - `V3 Stage 1 (8+2, 0 酶)`：`scTM = 0.7403`, `scRMSD = 5.84 Å`, `pktLoc = 3.89 Å`, `RMSD≤2Å = 25.0%`, `pkt≤2Å = 35.7%`, `Strict = 25.0%`, `ipTM = 0.770`, `HoloPass = 32.1%`
  - `V3 Stage 2 (3+1)`：`scTM = 0.7210`, `scRMSD = 5.72 Å`, `pktLoc = 3.85 Å`, `RMSD≤2Å = 35.7%`, `pkt≤2Å = 35.7%`, `Strict = 28.6%`, `ipTM = 0.740`, `HoloPass = 32.1%`
  - `V3 Stage 2 (8+2)`：`scTM = 0.7570`, `scRMSD = 5.49 Å`, `pktLoc = 3.81 Å`, `RMSD≤2Å = 28.6%`, **`pkt≤2Å = 46.4%`（`+10.7 pp` vs Stage 1，持平 AR）**, `Strict = 28.6%`, `ipTM = 0.743`, **`HoloPass = 39.3%`（`+7.2 pp` vs Stage 1 & V2.3 Base）**

### 4. `V3-Stage2-M5` 极速档（`3+1`）全套补测与独立 `val128` 同多样性重校准

原始数据见 [`results/v3_m5_3p1_suite_report.json`](results/v3_m5_3p1_suite_report.json)、[`results/v3_m5_calib_boltz2_report.json`](results/v3_m5_calib_boltz2_report.json) 与 `esmfold_109_v3_m5_{onpolicy,offpolicy}_3p1.per_case.jsonl`。

- **`3+1` 极速档 109 酶 Apo ESMFold + True-Holo `Boltz-2` + `test140`（BF16 `7.58×–8.18×`）**：
  - **`V3-M5 (On-Policy, 3+1 0.28/0.38)`**：`test140` 80 酶中位 **`69.98%`** / 60 非酶中位 **`62.17%`**（双胜 AR `68.47% / 61.88%`）；Apo `ESMFold` **`scTM = 0.9475 / scRMSD = 2.238 Å`**（距 AR 仅差 `0.011 Å`）、口袋 RMSD `1.578 / 1.061 Å`（双胜 AR）、`pLDDT = 88.54`、`Strict = 62.84%`；True-Holo `Boltz-2` 爆发至 **`scTM = 0.7962 / pktLoc = 2.80 Å / pkt≤2 = 64.3% / Strict = 42.9% / HoloPass = 57.1%`**（全场历史第一）。
  - **`V3-M5 (Off-Policy, 3+1 0.28/0.38)`**：`test140` `69.41% / 62.02%`；Apo `ESMFold` `scTM = 0.9453 / scRMSD = 2.345 Å / pkt 1.670 / 1.085 Å / Strict = 61.01%`；True-Holo `Boltz-2` `HoloPass = 32.1%`（证实 On-Policy 在 3D 全息结合上的 `+25.0 pp` 压倒性优势）。
- **独立 `val128` 严格同多样性重校准全量补齐（`V3-M5 On-Policy`，详据见 [`results/v3_m5_calib_full_fill_report.json`](results/v3_m5_calib_full_fill_report.json)）**：
  - **`3+1 (0.30/0.36)`**（`val128 max_gap = 0.63 pp`，`EnzBench-Dev` `17.11% / 21.78%` 几乎 1:1 贴齐 AR `17.42% / 21.79%`）：`val_v3` `61.12% / 58.16%`、`test140` **`70.59% / 62.37%`**（双胜 AR）、Apo `ESMFold` `scTM = 0.9468 / scRMSD = 2.276 Å / pkt 1.634 / 1.090 Å / Strict = 62.84%`、True-Holo `Boltz-2` **`pktLoc = 3.08 Å / pkt≤2 = 50.0% / ipTM = 0.778 / HoloPass = 42.9%`**（8× 速且 1:1 同多样性下全面追平/超越 AR）。
  - **`8+2 (0.24/0.32)`**（`val128 max_gap = 0.51 pp` 最严对齐）：`val_v3` `61.46% / 57.96%`、`test140` `69.64% / 61.82%`、Apo `ESMFold` **`scTM = 0.9489* / scRMSD = 2.205 Å`（胜 AR）/ `pkt 1.512 / 1.026 Å`（局部全场最低）/ `pLDDT = 88.98 / tm≥0.8 = 98.17% / Strict = 64.68%`**。
  - **`8+2 (0.26/0.32)`**（`val128 max_gap = 0.60 pp`，`EnzBench` 多样性 **`17.59% / 22.63%`** 双超 AR）：`val_v3` `61.32% / 57.89%`、`test140` `68.50% / 61.80%`、Apo `ESMFold` **`scTM = 0.9488* / scRMSD = 2.198 Å*`（`p<0.05` 显著，首次破 `2.20 Å` 刷新全场最低！）/ `pkt 1.515 / 1.032 Å / pLDDT = 88.95 / tm≥0.8 = 98.17% / Strict = 65.14%`**。

### 5. 前期架构消融摘要（Pilot 2a vs Pilot 2b）
- **Pilot 2a（反面，10k 早停）**：解冻官方编码器 `V_C` + 强切 `ctx=25→48` 造成跨家族表征退化（`loo_nov 60.01% → 58.49%`、`chn -2.23 pp`），证实官方编码器必须全程 100% 冻结。
- **Pilot 2b（正面，15k 完整）**：冻结原生 `ctx=25` 编码器 + 零初始化壳层门控 48 原子适配器 + Phase 2B 纯晶体抛光，零遗忘保住 `NonEnz-60`（`-0.02 pp`），并将 `EnzBench-Dev` (`8+2w`) 81 酶口袋均值提升 `+0.87 pp`、`EC 1` 提升 `+2.22 pp`（详据见 [`results/pilot_stage2b_full_report.json`](results/pilot_stage2b_full_report.json)）。
