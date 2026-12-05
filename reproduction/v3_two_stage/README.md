# LigandChorus V3 Two-Stage 架构与实测归档（Stage 1 通用并行底座 + Stage 2 酶催化特化）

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

### 2. Stage 2 酶催化特化 Phase 2A 收官走势（`Step 0 → 35,000`，Phase 2B 纯晶体抛光运行中）

| 步数 | `val_v3` Pocket | `val_v3` In-Fam | **`val_v3` Novel Fam** | `val_v3` Chain | **`val_v3` LOO** | `val_v3` `covalent` | **`val128` Pocket / Chain** (防遗忘) | `gate` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0 (Stage 1 锁死起点) | 59.13% | 59.86% | 57.57% | 57.22% | 63.40% | 61.11% | 55.73% / 55.82% | `0.0000` |
| 15k (Phase 2A) | 59.58% | 60.74% | 57.13% | 57.27% | 64.68% | 60.92% | 56.22% / 55.84% | `0.0130` |
| 30k (Phase 2A) | 60.21% | 61.43% | 57.61% | 57.53% | **65.17%** | 60.83% | 55.79% / 55.88% | `0.0203` |
| **35k (Phase 2A 收官)** | **60.31%** (`+1.18`) | **61.48%** (`+1.62`) | **57.83%** (`+0.26`) | **57.57%** (`+0.35`) | 64.87% | **61.55%** (`+0.44`) | **56.25% / 55.94%** (`+0.52/+0.12`) | **`0.0217`** |

> Phase 2B（`35,001 → 50,000` 纯 Tier-1 晶体酶抛光）+ 自动双模式校准 + `EnzBench-Dev` + 109 酶 ESMFold 完成后将追加归档终榜报告至本目录。

### 3. 前期架构消融摘要（Pilot 2a vs Pilot 2b）
- **Pilot 2a（反面，10k 早停）**：解冻官方编码器 `V_C` + 强切 `ctx=25→48` 造成跨家族表征退化（`loo_nov 60.01% → 58.49%`、`chn -2.23 pp`），证实官方编码器必须全程 100% 冻结。
- **Pilot 2b（正面，15k 完整）**：冻结原生 `ctx=25` 编码器 + 零初始化壳层门控 48 原子适配器 + Phase 2B 纯晶体抛光，零遗忘保住 `NonEnz-60`（`-0.02 pp`），并将 `EnzBench-Dev` (`8+2w`) 81 酶口袋均值提升 `+0.87 pp`、`EC 1` 提升 `+2.22 pp`（详据见 [`results/pilot_stage2b_full_report.json`](results/pilot_stage2b_full_report.json)）。
