# Clean-64 全原子催化几何 12 模型双裁判三维复折对比报告

- **日期**：2026-12-22
- **协议**：`Eval v4.0`（`Protenix-Mini-ISM` Equal5 vs `SimpleFold2-850M` 零 MSA 单序列 `seed=42`，**不混合跨裁判置信度**）
- **基准**：`Clean-64`（64 家族 = `Dev-24 + CatInpaint-40`，`aligned_63` 排除 `dev_4m7t`），`K=4`，20 条件 × 256 设计结构 = 5,120 结构 + 64 WT = **5,184** 个 `SimpleFold2-850M` 结构；**`Blind-65` 未接触**。
- **完整性校验**：WT 与全部 20 条件 `n_families=64`、`n_samples_total=256`、`n_missing_ligand_atoms=0`；早先评完的 `v42_m5_1__locked` / `unlocked` 已在完整 64 WT 参考到位后完成辅助字段 `motif_allatom_vs_wt_rmsd` 补评（`220 → 256`，核心指标 100% 不变）。
- **统计检验**：`20,000` 次配对 Bootstrap 95% CI（`seed=20261219`），`*` 表示 CI 不跨 0。
- **数据文件**：[clean64_dual_referee_12models_20261222.json](clean64_dual_referee_12models_20261222.json)

---

## 一、WT 基线审计（SimpleFold2-850M，n=64）

| 指标 | 数值 |
|---|---:|
| 可折数（`scTM >= 0.80`） | **63 / 64**（唯一未折出：`cat_3ke6`） |
| `n_missing_ligand_atoms` | **0** |
| `catStrict` / `aligned63` | 54.69% / 53.97% |
| `catStrict(MA)` | 73.44% |
| `clashFree` | 76.56% |
| `mean scTM` | 0.9615 |
| `motif_bb_global` / `lig_rmsd_pkt` | 0.6437 Å / 2.3129 Å |

---

## 二、核心结论

1. **双裁判在 12 模型全局排序上一致，在内部相近模型的锁定态排序上出现分化。**
   - `unlocked` 12 模型 Spearman：`catStrict` **`r = 0.7395`**，`lig_rmsd_pkt` `r = 0.5455`。
   - `unlocked` 8 内部模型：`catStrict` `r = 0.6108`；`locked` 8 内部模型：`catStrict` **`r = -0.5389`**、`scTM` `r = -0.1429`、`motif_bb_global` `r = -0.5000`（`lig_rmsd_pkt` 仍保持 `r = 0.5952`）。
2. **`Official LigandMPNN (AR)` 与 `V4 LightPin Base` 在双裁判 `unlocked` 下稳居前二。**
   - `Official AR`：`PTX catStrict 53.67%` / `SF2 57.03%`，`MA 69.45% / 75.78%`，`lig 1.903 / 1.797 Å`。
   - `V4 LightPin Base`：`PTX 52.66%` / `SF2 55.47%`（`locked` 下 `SF2` 同样排第 1，`54.69%`）。
3. **`V4.2-M5.1`（`main_2064`）在 `Clean-64` 上未复现 `RoadA-WT74` 的绝对领先优势，与 `V4.2 Base` 六项核心指标双裁判均判 `neutral`。**
   - `V4.2-M5.1` vs `V4.2 Base`：`locked` 下 `catStrict` `PTX -0.08 pp / SF2 -1.56 pp`，`unlocked` 下 `+0.62 pp / -0.78 pp`（`aligned_63` 与 `SF2-WT` 可折交集 `n=63` 同样全为 `neutral`）。
   - 与 `RoadA-WT74` 的差异边界：`RoadA-WT74` 无催化核锁定约束、侧重无约束全原子 holo 复折（`V4.2-M5.1` 在 `SF2` 下以 `PhysHoloPass = 60.81%`、`scTM = 0.9501` 排第 1，且 `pass_pktg2` 对 `V4.2 Base` 双裁判 `consistent_improve` `+5.41* / +4.05* pp`）；而 `Clean-64` 叠加了 `motif_bb_global <= 1.5 Å` 与严格无碰撞门控，且 `CatInpaint-40` 权重占 62.5%，这说明当前的 Evo-RL 后训练增益尚未转化为催化壳层严格无碰撞与 motif 精度的提升。
4. **对外部基线：`V4.2-M5.1` 显著领先 `ProteinMPNN`，与 `Official AR` 仅在 `SF2 lig_rmsd_pkt` 上小幅落后；对 `ADFLIP` 存在明确裁判分歧。**
   - vs `ProteinMPNN`：**2 项 `consistent_improve`**（`catStrict(MA)` `+16.72* / +9.77* pp`，`lig_rmsd_pkt` `-2.3266* / -2.0330* Å`）。
   - vs `Official AR`：`catStrict`、`MA`、`clashFree`、`scTM`、`motif_bb_global` 均 `neutral`；`lig_rmsd_pkt` 为 `+0.3153 / +0.5283* Å`（`single_referee_only`）。
   - vs `ADFLIP`：`Protenix` 判 `V4.2-M5.1` 在 `catStrict(MA)`（`+8.20* pp`）与 `lig_rmsd_pkt`（`-0.5866* Å`）显著占优，而 `SimpleFold2` 给出相反方向（`-6.25 pp`、`+0.3138 Å`，`referee_disagreement`）；这是本次新增第二裁判暴露的最大外部基线偏差。

---

## 三、全量榜单

### 3.1 `unlocked` 12 模型（按 SimpleFold2 `catStrict` 降序）

| 模型 | PTX `catStrict` | PTX `MA` | PTX `clashFree` | PTX `scTM` | PTX `mBB` | PTX `lig` | SF2 `catStrict` | SF2 `a63` | SF2 `MA` | SF2 `clashFree` | SF2 `scTM` | SF2 `mBB` | SF2 `lig` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official LigandMPNN (AR) | **53.67%** | **69.45%** | 78.12% | **0.9320** | 1.073 | **1.903** | **57.03%** | **57.14%** | **75.78%** | 71.88% | 0.9425 | 0.915 | **1.797** |
| V4 LightPin Base | 52.66% | 63.83% | 78.52% | 0.9263 | 1.163 | 2.443 | 55.47% | 55.16% | 73.44% | **77.73%** | 0.9413 | **0.899** | 1.962 |
| V3 Base | 52.34% | 64.30% | 73.44% | 0.9223 | 1.099 | 2.529 | 54.30% | 53.97% | 72.27% | 75.00% | 0.9339 | 1.024 | 2.383 |
| V4.1 Base | 49.61% | 64.61% | 74.22% | 0.9272 | 1.078 | 2.418 | 52.34% | 51.98% | 73.05% | 72.66% | 0.9376 | 0.996 | 2.187 |
| V4.2 Base | 50.62% | 64.77% | 78.91% | 0.9196 | 1.116 | 2.123 | 51.95% | 51.19% | 71.48% | 74.61% | 0.9337 | 0.995 | 2.026 |
| ADFLIP | 46.02% | 56.25% | 74.61% | 0.9285 | **1.064** | 2.805 | 51.17% | 51.59% | 75.00% | 68.75% | **0.9432** | 0.999 | 2.012 |
| V4.2-M5.1 (`main_2064`) | 51.25% | 64.45% | **79.30%** | 0.9210 | 1.148 | 2.219 | 51.17% | 50.79% | 68.75% | 75.00% | 0.9291 | 1.169 | 2.325 |
| V4 Pure Base | 48.52% | 61.17% | 77.34% | 0.9177 | 1.216 | 2.505 | 51.17% | 50.79% | 68.75% | 72.66% | 0.9396 | 0.937 | 2.330 |
| LASErMPNN | 47.50% | 61.80% | 73.83% | 0.9231 | 1.116 | 2.681 | 48.83% | 48.02% | 66.02% | 69.92% | 0.9319 | 1.137 | 2.414 |
| V3.1 Base | 50.86% | 63.36% | 78.91% | 0.9174 | 1.275 | 2.318 | 48.44% | 48.41% | 66.80% | 72.66% | 0.9392 | 0.985 | 2.133 |
| V4.2-M5.1-b800 (`baseline_800`) | 48.67% | 61.48% | 77.73% | 0.9185 | 1.112 | 2.437 | 46.09% | 45.63% | 68.36% | 70.31% | 0.9361 | 1.050 | 2.038 |
| ProteinMPNN | 37.73% | 47.73% | 73.05% | 0.9291 | 1.109 | 4.545 | 44.14% | 44.84% | 58.98% | 73.05% | 0.9391 | 0.940 | 4.358 |

### 3.2 `locked` 8 内部模型（按 SimpleFold2 `catStrict` 降序）

| 模型 | PTX `catStrict` | PTX `MA` | PTX `clashFree` | PTX `scTM` | PTX `mBB` | PTX `lig` | SF2 `catStrict` | SF2 `a63` | SF2 `MA` | SF2 `clashFree` | SF2 `scTM` | SF2 `mBB` | SF2 `lig` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V4 LightPin Base | 49.45% | 62.73% | 72.66% | 0.9232 | 1.128 | 2.406 | **54.69%** | **54.76%** | 72.27% | **77.34%** | **0.9446** | **0.805** | 2.112 |
| V3.1 Base | 51.80% | 64.69% | **79.69%** | 0.9248 | 1.092 | 2.256 | 54.30% | 53.97% | 73.05% | 75.00% | 0.9418 | 0.898 | 2.268 |
| V4.2 Base | 49.69% | 65.31% | 71.48% | 0.9192 | 1.121 | **2.059** | 53.91% | 53.57% | 73.44% | 72.27% | 0.9378 | 0.892 | **1.831** |
| V4.1 Base | 50.55% | 65.55% | 73.44% | 0.9258 | 1.085 | 2.450 | 53.91% | 53.17% | **75.00%** | 74.22% | 0.9442 | 0.834 | 2.218 |
| V4.2-M5.1 (`main_2064`) | 49.61% | 63.52% | 76.95% | 0.9212 | 1.092 | 2.251 | 52.34% | 51.59% | 74.61% | 71.09% | 0.9371 | 0.925 | 2.041 |
| V4 Pure Base | **52.42%** | 64.22% | 78.91% | 0.9275 | 1.051 | 2.321 | 51.17% | 51.19% | 71.09% | 74.61% | 0.9392 | 0.900 | 2.327 |
| V4.2-M5.1-b800 (`baseline_800`) | 52.34% | **65.70%** | 75.39% | 0.9254 | 1.118 | 2.307 | 50.39% | 49.60% | 72.66% | 71.48% | 0.9298 | 1.024 | 2.054 |
| V3 Base | 50.86% | **65.70%** | 74.61% | **0.9281** | **1.017** | 2.309 | 47.27% | 47.22% | 69.53% | 72.27% | 0.9365 | 1.041 | 2.212 |

---

## 四、关键配对 Bootstrap 对比（`all_64`，20,000 次，`seed=20261219`）

| 对比（B − A） | 指标 | Protenix Δ (95% CI) | SimpleFold2 Δ (95% CI) | 判定 |
|---|---|---:|---:|:---:|
| `v42_m5_1` vs `v42_base` (`locked`) | `catStrict` | `-0.08 pp [-3.98, +3.75]` | `-1.56 pp [-7.81, +5.08]` | `neutral` |
| `v42_m5_1` vs `v42_base` (`locked`) | `catStrict(MA)` | `-1.80 pp [-5.31, +1.48]` | `+1.17 pp [-3.52, +5.86]` | `neutral` |
| `v42_m5_1` vs `v42_base` (`locked`) | `lig_rmsd_pkt` | `+0.1919 [-0.1424, +0.5950]` | `+0.2100 [-0.0386, +0.5479]` | `neutral` |
| `v42_m5_1` vs `v42_base` (`unlocked`) | `catStrict` | `+0.62 pp [-2.42, +3.67]` | `-0.78 pp [-6.25, +5.08]` | `neutral` |
| `v42_m5_1` vs `v42_base` (`unlocked`) | `catStrict(MA)` | `-0.31 pp [-3.28, +2.58]` | `-2.73 pp [-7.42, +1.56]` | `neutral` |
| `v42_m5_1` vs `v42_base` (`unlocked`) | `lig_rmsd_pkt` | `+0.0959 [-0.1006, +0.3266]` | `+0.2999 [-0.1434, +0.8027]` | `neutral` |
| `v42_m5_1` vs `b800` (`unlocked`) | `catStrict` | `+2.58 pp [-1.02, +6.48]` | `+5.08 pp [-0.78, +11.33]` | `neutral` |
| `v42_m5_1` vs `b800` (`unlocked`) | `lig_rmsd_pkt` | `-0.2186* [-0.4452, -0.0355]` | `+0.2877 [-0.1670, +0.7950]` | `referee_disagreement` |
| `v42_m5_1` vs `official_ar` (`unlocked`) | `catStrict` | `-2.42 pp [-8.12, +3.28]` | `-5.86 pp [-14.45, +2.73]` | `neutral` |
| `v42_m5_1` vs `official_ar` (`unlocked`) | `lig_rmsd_pkt` | `+0.3153 [-0.2002, +0.9348]` | `+0.5283* [+0.0699, +1.0763]` | `single_referee_only` |
| `v42_m5_1` vs `adflip` (`unlocked`) | `catStrict(MA)` | `+8.20 pp* [+2.03, +14.61]` | `-6.25 pp [-14.06, +1.17]` | `referee_disagreement` |
| `v42_m5_1` vs `adflip` (`unlocked`) | `lig_rmsd_pkt` | `-0.5866* [-1.0528, -0.1421]` | `+0.3138 [-0.5974, +1.1632]` | `referee_disagreement` |
| `v42_m5_1` vs `lasermpnn` (`unlocked`) | `catStrict` | `+3.75 pp [-2.42, +10.00]` | `+2.34 pp [-6.64, +11.33]` | `neutral` |
| `v42_m5_1` vs `proteinmpnn` (`unlocked`) | `catStrict(MA)` | `+16.72 pp* [+8.36, +25.55]` | `+9.77 pp* [+0.78, +19.14]` | **`consistent_improve`** |
| `v42_m5_1` vs `proteinmpnn` (`unlocked`) | `lig_rmsd_pkt` | `-2.3266* [-3.4268, -1.3551]` | `-2.0330* [-3.2235, -0.8911]` | **`consistent_improve`** |

> `v42_m5_1` vs `v42_base` 在 `aligned_63`（`n=63`）与 `SF2-WT` 可折交集（`n=63`，排除 `cat_3ke6`）上结论完全一致，全部为 `neutral`。注：本次未检出 `Protenix` 侧 Clean-64 WT 审计 JSON，因此交集子集仅以 `SF2-WT` 可折集标注，未标为双裁判 WT 交集。

---

## 五、锁定增益（`Δ_inpaint = locked − unlocked`）与子面板观察

| 内部模型 | PTX `Δ catStrict` | SF2 `Δ catStrict` | PTX `Δ MA` | SF2 `Δ MA` | 判定 (`catStrict` / `MA`) |
|---|---:|---:|---:|---:|:---:|
| `v42_m5_1` | -1.64 pp | +1.17 pp | -0.94 pp | +5.86 pp | `neutral` / `neutral` |
| `v42_m5_1_b800` | +3.67 pp | +4.30 pp | +4.22 pp | +4.30 pp | `neutral` / `single_referee_only` |
| `v42_base` | -0.94 pp | +1.95 pp | +0.55 pp | +1.95 pp | `neutral` / `neutral` |
| `v41_base` | +0.94 pp | +1.56 pp | +0.94 pp | +1.95 pp | `neutral` / `neutral` |
| `v4_pure_base` | +3.91 pp | +0.00 pp | +3.05 pp | +2.34 pp | `single_referee_only` / `neutral` |
| `v4_lightpin_base` | -3.20 pp | -0.78 pp | -1.09 pp | -1.17 pp | `neutral` / `neutral` |
| `v31_base` | +0.94 pp | +5.86 pp | +1.33 pp | +6.25 pp | `neutral` / `single_referee_only` |
| `v3_base` | -1.48 pp | -7.03 pp | +1.41 pp | -2.73 pp | `single_referee_only` / `neutral` |

- **子面板提示（`Dev-24` vs `CatInpaint-40`，`catStrict`）**：`Official AR` 在双裁判下均保持 `CatInpaint-40` 高位（`PTX 44.75% / SF2 51.88%`）；`V4.2-M5.1` 在 `Dev-24` 接近基线（`unlocked` `PTX 65.83% / SF2 56.25%`），但 `CatInpaint-40` 明显低于 `Official AR`（`PTX 42.50% / SF2 48.12%`）。

---

## 六、对后续工作的直接启示

1. **不能只用单一三维裁判下结论**：在 `Clean-64` 内部相近模型的 `locked` 榜单上，两个独立裁判的 `catStrict` 排序呈负相关（`r = -0.5389`），说明单一 `n=64, K=4` 的二值通过率噪声较大，且 `ADFLIP` 存在明显的跨裁判系统性分歧。
2. **催化核锚定（`cat_pin`）仍值得补做干净单变量对照**：`V4 LightPin Base` 在双裁判 `unlocked` 下均列第 2（`PTX 52.66% / SF2 55.47%`）、在 `SF2 locked` 下排第 1（`54.69%`，`motif_bb_global = 0.805 Å` 全场最优），这与之前记录的“在原版 50k 温和门控下单独测 `cat_pin`”假设方向一致。
3. **本轮代码待归档项**：`reproduction/v4_2_eval/eval_clean64_simplefold2.py` 目前仅在本地未跟踪并已部署至远端；确认需要时可补充单元测试、更新 `EVALUATION_PROTOCOL.md` 与 `eval_summary.{json,md}` 后统一提交 `main`。
