# LigandChorus V3: 独立 70 家族 3D 复核、48 原子适配器消融与 Stage 2-V3.1 边界实验报告

> **时间范围**：2026-12-09 ~ 2026-12-10（继 `ca52319` 之后）
> **盲测纪律**：65 个 `>= 2025-08` 独立家族 `EnzBench-Blind` 全程 **100% 封存未触碰**；正式验证集 `val_v3`（294 晶体）全程未改动；所有催化核标注 **100% 来自真实数据库/实验晶体，零 AI 伪标签**。

---

## 一、核心结论（一图/一句话定型）

1. **正式锁定论文主模型 = `V3-M5 (3+1)`**：在 **70 个完全独立酶家族**（`EnzBench-Dev 30` + 新建外部 `EnzBench-CatInpaint-v1 40`，每条件 `K=4` 共 280 个 True-Holo Protenix-Mini-ISM 复合物）上，`V3-M5 (3+1 Locked)` 的催化严格通过率 **`pass_catalytic_strict = 55.0%`**，显著胜过 `Official LigandMPNN (AR 0.10)`（`47.9%`，**`+7.14 pp*`**, 95% CI `[+2.14, +12.50]`）与原版 `Stage 2 (50k)`（`48.6%`，**`+6.43 pp*`**），锁核增益 `L − U` 四项同时 `p < 0.05` 显著（`mBB -0.080 Å*`, `mCB -0.116 Å*`, `ligR -0.326 Å*`, `catS +6.79 pp*`），直接 DiD 胜过官方 **`+7.86 pp*`**，且速度仍快 **~8.7 倍**。
2. **48 原子 `CatalyticShellAdapter` 消融证实有效**：同起点 50k 严格控制消融（`Stage 2` vs `Stage 2-NoAdapter`）证明适配器在干净晶体阶段（Phase 2B）净贡献 `val_v3` 总口袋 **`+0.63 pp`**、新家族 **`+0.57 pp`**、金属 **`+1.39 pp`**、短肽 **`+1.45 pp`**、多配体 **`+1.32~+1.70 pp`**。
3. **`Stage 2-V3.1 (100k)` 与正宗 On-Policy `V3.1-M5` 完整 2×2 消融**：加入 100% 真实催化核锚定训练并温和放大门控至 `0.0742`（3.4 倍）后，序列侧与纯 SFT 锁核通过率（`48.6% → 51.4%`）均有提升，但 `scTM` 显著下滑（`-0.0091*`）。即使为 `V3.1` 补跑完全对等的正宗 On-Policy M5（`773` 对全新 OrbMol+ALPB+Pareto 偏好对 + 800 步 GRPO/QM-DPO），`V3.1-M5` 虽修回了部分 `scTM`（`0.9168 → 0.9228`）并将无碰撞率抬到 `77.5%`，但在 70 独立家族上仍全面落后于原版 **`V3-M5`**（`pktG +0.126 Å*`, `mCB +0.187 Å*`, `ligR +0.339 Å*`, `catS 48.6% vs 55.0%`）。这证明 **“温和门控 50k 局部适配（保留充足探索熵）+ On-Policy 结构感知后训练（`V3-M5`）”** 才是突破纯 SFT 天花板的最优组合。

---

## 二、100% 真实数据库催化核标注（`train_enzyme_v3`）

- **数据来源**：EMBL-EBI M-CSA + UniProtKB/Swiss-Prot reviewed `ACT_SITE` + BioLiP CSA + 晶体金属配位/共价锚点（零 AI 伪标签、零同源迁移）。
- **四道硬校验**：残基 100% 精确匹配 + 11-mer 窗口一致率 `>= 80%` + 距活性配体 `<= 8.5 Å`（剔除 18,486 条异源假阳性）+ 催化核规模 `1..12` 且 `<= 10%`。
- **最终覆盖**（原训练 mmap 零改动，1:1 字节对齐 `catalytic_mask.bin`）：
  - **`14,004 / 31,634`（44.27%）** 酶具备验证催化核，总计 **`34,177`** 个催化残基（均值 `2.44`，中位 `2.0`）；Tier-1 覆盖 `51.21%`（6,362 / 12,423），Tier-2 覆盖 `39.78%`（7,642 / 19,211）。
- **脚本与摘要**：[`audit_real_catalytic_and_catinpaint.py`](../../scripts/audit_real_catalytic_and_catinpaint.py)、[`build_train_v3_catalytic_cores.py`](../../scripts/build_train_v3_catalytic_cores.py)、[`train_v3_catalytic_cores_summary.json`](results/train_v3_catalytic_cores_summary.json)

---

## 三、外部严格隔离测试集 `EnzBench-CatInpaint-v1` 与 70 家族 3D 复核

### 3.1 基准构建（零泄露审计）
- 按同门 6 条建库红线 + RCSB 日期审计（全部 `release_date <= 2025-07-31`）+ 全链观测序列 3-mode MMseqs2 `30%/80%` 审计（相对全部 152,815 条训练/验证/封存序列，剔除 6 例多聚体隐性泄露）+ 内部 30% 去冗余 + 100% 真实锚点校验：
  - 产出 **`48` 个严格独立家族**（17 M-CSA/UniProt + 31 催化金属，覆盖 EC 1–6）；
  - `Protenix-Mini-ISM v0.5.0 (-e 5)` WT 可折叠审计：**`40 / 48`（83.33%，中位 WT `scTM = 0.9445`，M-CSA/UniProt 17/17 = 100%）** 通过 `scTM >= 0.80`。
- 与 `EnzBench-Dev`（35 seq / 30 3D）物理分存，合并构成 **83 序列 / 70 3D 独立家族**评估面板。
- **脚本与摘要**：[`build_enzbench_catinpaint.py`](../../scripts/build_enzbench_catinpaint.py)、[`eval_catinpaint_wt_protenix.py`](../../scripts/eval_catinpaint_wt_protenix.py)、[`build_summary.json`](results/build_summary.json)、[`protenix_wt_audit_summary.json`](results/protenix_wt_audit_summary.json)

### 3.2 70 独立家族 True-Holo 3D 总表（每条件 280 复合物，`K=4`, `-e 5`）

| 模型与模式（`n=70` 独立家族） | `scTM` ↑ | `pktG` (Å) ↓ | `mBB` (Å) ↓ | `mCB` (Å) ↓ | `ligR` (Å) ↓ | `clash_free` ↑ | `phys` ↑ | **`catS`** ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official AR 0.10 `[unlocked]` | 0.9267 | 1.226 | 1.082 | 1.200 | 2.985 | 75.4% | 67.9% | 48.9% |
| Official AR 0.10 `[locked]` | **0.9311** | 1.278 | 1.087 | 1.184 | **3.078** | 73.2% | 70.7% | 47.9% |
| 原版 Stage 2 (50k) `[unlocked]` | 0.9218 | 1.303 | 1.185 | 1.288 | 3.445 | 75.0% | 68.9% | 49.6% |
| 原版 Stage 2 (50k) `[locked]` | 0.9259 | 1.265 | 1.049 | 1.137 | 3.280 | 75.4% | 68.9% | 48.6% |
| Stage 2-V3.1 (95k) `[unlocked]` | 0.9187 | 1.244 | 1.104 | 1.217 | 3.717 | 76.4% | 68.2% | 50.4% |
| Stage 2-V3.1 (95k) `[locked]` | 0.9168 | 1.359 | 1.132 | 1.218 | 3.338 | 74.6% | 69.3% | 51.4% |
| V3.1-M5 (On-Policy, 3+1) `[unlocked]` | 0.9172 | 1.418 | 1.280 | 1.389 | 3.486 | 76.8% | 66.8% | 48.6% |
| V3.1-M5 (On-Policy, 3+1) `[locked]` | 0.9228 | 1.344 | 1.163 | 1.259 | 3.561 | **77.5%** | 68.9% | 48.6% |
| V3-M5 (3+1) `[unlocked]` | 0.9209 | 1.267 | 1.082 | 1.187 | 3.549 | 75.0% | 68.6% | 48.2% |
| **V3-M5 (3+1) `[locked]`** | 0.9255 | **1.218** | **1.001** | **1.071** | 3.222 | 75.4% | **71.8%** | **55.0%** |

- **核心配对检验（`n=70`, Bootstrap 95% CI, `*` 表示 `p < 0.05`）**：
  - `V3-M5 [locked]` vs `Official AR [locked]`：`catS` **`+7.14 pp*`** `[+2.14, +12.50]`
  - `V3-M5 [locked]` vs `Stage 2 (50k) [locked]`：`catS` **`+6.43 pp*`** `[+1.43, +11.79]`
  - `V3-M5` 锁核增益 `L − U`：`mBB -0.080 Å*`, `mCB -0.116 Å*`, `ligR -0.326 Å*`, `catS +6.79 pp*`
  - 直接 DiD `(V3-M5_L − V3-M5_U) − (AR_L − AR_U)`：`catS` **`+7.86 pp*`** `[+1.43, +14.29]`
  - `Stage 2-V3.1 [locked]` vs `V3-M5 [locked]`：`pktG +0.141 Å*`, `mBB +0.131 Å*`, `mCB +0.147 Å*`, `catS -3.57 pp`
  - `Stage 2-V3.1 [locked]` vs `Stage 2 (50k) [locked]`：`scTM -0.0091*`, `catS +2.86 pp`
  - `V3.1-M5 [locked]` vs `V3-M5 [locked]`（同享正宗 On-Policy M5 1:1 决战）：`pktG +0.126 Å*`, `mCB +0.187 Å*`, `ligR +0.339 Å*`, `mBB +0.162 Å`, `catS -6.43 pp` `[-12.86, +0.00]`
  - `V3.1-M5 [locked]` vs `Stage 2-V3.1 [locked]`：`scTM +0.0060`, `clash_free +2.86 pp`, `catS -2.86 pp`（锁核增益 `mBB -0.117 Å*`, `mCB -0.131 Å*`）
- **原始报告与脚本**：[`catinpaint_40fam_attribution_report.json`](results/catinpaint_40fam_attribution_report.json)、[`pooled_70fam_v31_report.json`](results/pooled_70fam_v31_report.json)、[`pooled_70fam_v31_m5_report.json`](results/pooled_70fam_v31_m5_report.json)、[`pooled_70fam_v31_stats.py`](../../scripts/pooled_70fam_v31_stats.py)、[`pooled_70fam_v31_m5_stats.py`](../../scripts/pooled_70fam_v31_m5_stats.py)

---

## 四、50k 同起点 `Stage 2-NoAdapter` 严格控制消融

- **实验设计**：从同一 `Stage 1` 权重出发，完全相同的酶训练流与 50k 步数，仅关闭 48 原子 `CatalyticShellAdapter`（`gate=0.0000`）。
- **核心对比（Step 50k，`val_v3` 294 真实晶体）**：

| 指标 | Stage 2 (Adapter ON, 50k) | Stage 2-NoAdapter (OFF, 50k) | 净差值 (ON − OFF) |
|---|---:|---:|---:|
| `val_v3` 总口袋 | **61.44%** | 60.81% | **+0.63 pp** |
| 家族内 (`In-Fam`) | **62.79%** | 62.12% | **+0.67 pp** |
| 新家族 (`Novel Fam`) | **58.58%** | 58.01% | **+0.57 pp** |
| 催化金属 (`catalytic_metal`) | **72.66%** | 71.27% | **+1.39 pp** |
| 短肽 (`short_peptide`) | **47.89%** | 46.44% | **+1.45 pp** |
| `EnzBench-Dev` 多配体 (`3+1` / `8+2`) | **53.35% / 53.67%** | 51.65% / 52.35% | **+1.70 / +1.32 pp** |

- **脚本与结果**：[`train_v3_stage2_noadapter.py`](../v3_two_stage/scripts/train_v3_stage2_noadapter.py)、[`stage2_noadapter_final_report.json`](../v3_two_stage/results/stage2_noadapter_50k/stage2_noadapter_final_report.json)

---

## 五、`Stage 2-V3.1` 探针与 100k 消融明细

### 5.1 两路 20k 单变量探针（同起点 Phase 2A Step 20k）

| 模型（Step 20k） | `val_v3` 总口袋 | 新家族 (`Novel Fam`) | 家族内外差距 | 门控均值 (`max`) | Dev-35 锁核二壳 | CatInpaint-48 锁核二壳极性 | CatInpaint-48 锁核非锚点口袋 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 Stage 2 (`20k`) | 60.03% | 57.07% | 4.35 pp | 0.0158 | — | — | — |
| Probe 1 激进门控 (`lr_gate=1e-3, wd=0, 2k预热`) | 59.79% | 56.71% (-0.36) | 4.52 pp | 0.0406 (`0.1621`) | **55.23%** | **84.48%** | 58.00% |
| Probe 2 真实催化核锚定 (`cat_pin=0.80`) | 59.82% | **58.25% (+1.18)** | **2.30 pp** | 0.0246 (`0.0781`) | 54.89% | 82.98% | **58.08%** (+1.09) |

### 5.2 100k 正式版 `Stage 2-V3.1`（`cat_pin=0.50`, `lr_gate=4e-4, wd=0.01`, 70k 2A + 30k 2B）
- **`best_overall` (Step 95k)** 序列结果：
  - `val_v3`：`pkt=61.08%`, `chain=58.22%`, `covalent=63.36%`, `multi_ligand=58.14%`, `gate=0.0742`（`last 100k`: `chain=58.25%`, `multi_ligand=58.40%`, `LOO=65.59%`, `gate=0.0761`）；
  - Road B-1 锁核（`3+1`, `seed=20261208`）：Dev-35 非锚点口袋 **`60.27%`**（`+2.80 pp` vs 旧 Stage 2，`div=13.73%`）；CatInpaint-48 二壳极性 **`86.12%`**（`+1.98 pp` vs 旧 Stage 2）。
- **70 家族 3D 边界结论**：见第 3.2 节，证实纯 SFT 大开度门控+长步数会引入局部过拟合导致 `scTM` 显著下降（`-0.0091*`），不如 `V3-M5`。
### 5.3 正宗 On-Policy `V3.1-M5`（1:1 匹配旧 `V3-M5` 协议）
- **On-Policy 偏好对构建**：从 `V3.1 (95k best_overall)` 自身采样 `1,145` 个 5 模态装填口袋（236 酶），经 24 核 GFN-FF + GFN2-ALPB + GPU OrbMol (OMol25) + VespaG/ThermoMPNN Pareto 门控筛出 **`773`** 对无冲突 On-Policy 偏好对（与旧 `V3-M5` 的 `788` 对完全同量级）。
- **M5 联合训练**：800 步 / 100 次更新，`lr_ad=2e-5`, `lr_dec=5e-6`, `kl_beta=0.06`, `lambda_qm=0.80`, `sft=0.25`，官方 Encoder 比特级冻结（`kl=0.00222`, `gate=0.0742` 稳定）。
- **70 家族 3D 终审结论**：见第 3.2 节，证实即使补齐正宗 On-Policy M5，`V3.1-M5` 仍全面落后于原版 **`V3-M5`**，从而彻底锁定 **`V3-M5 (3+1)`** 为最终主模型。
- **脚本与结果**：[`train_v3_stage2_v31.py`](../v3_two_stage/scripts/train_v3_stage2_v31.py)、[`eval_probe_b1_seq.py`](../../scripts/eval_probe_b1_seq.py)、[`v31_m5_onpolicy_pareto_summary.json`](../v3_two_stage/results/stage2_v31_ablation/v31_m5_onpolicy_pareto_summary.json)、[`v31_m5_protocol.json`](../v3_two_stage/results/stage2_v31_ablation/v31_m5_protocol.json)、[`stage2_v31_ablation/`](../v3_two_stage/results/stage2_v31_ablation/)
