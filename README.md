# LigandChorus

[单阶段 80/20 混合训练与 140 结构正式结果](reproduction/mixed_stage/README.md) · [混合训练报告](reproduction/mixed_stage/REPORT.md)  
[两阶段训练与 140 个结构的正式结果](reproduction/two_stage/README.md) · [两阶段报告 PDF](reproduction/two_stage/REPORT.pdf)  
[酶数据集 V2：8,487 清洗训练集与 59 家族时间外推测试集](reproduction/enzyme_dataset_v2/README.md) · [**酶数据集 V3：31,634 全模态全息训练集 + 294 验证集 + 146 家族测试集**](reproduction/enzyme_v3/README.md) · [**EnzBench-Dev (`test_dev_v3`) 中间态评测集与四模型榜单**](reproduction/enzbench_dev/README.md)  
[V2/V2.1/V2.2/V2.3 酶感知并行架构](reproduction/v2_enzyme/README.md) · [V2.2-Formal (125k) 报告](reproduction/v2_enzyme/V2_2_FORMAL_125K_REPORT.md) · [**V2.3-Formal (200k · Enzyme V3) 正式结果报告**](reproduction/v2_enzyme/V2_3_FORMAL_200K_REPORT.md) · [**V3 两阶段架构（Stage 1 纯通用并行底座 + Stage 2 酶催化特化）**](reproduction/v3_two_stage/README.md)  
[EnzyArena 实证驱动的酶活性 GRPO 强化学习](reproduction/enzyarena_rl/README.md) · [V2.2-125k GRPO 实测](reproduction/enzyarena_rl/docs/03_V2_2_125k_GRPO_StageA与ModeB实测报告.md) · [ESMFold 独立回折验证](reproduction/enzyarena_rl/docs/04_V2_2_125k_ESMFold独立三维回折验证报告.md) · [**全程 Mode-B 强化学习与基底协同方案 (D05)**](reproduction/enzyarena_rl/docs/05_全程ModeB强化学习与基底协同训练方案.md)

**LigandChorus** 是面向配体条件固定骨架酶序列设计的结构感知并行解码研究实现（源自 E18 架构，并持续演进至 V2.2 干净残差并行解码器与 GRPO 后训练体系）。模型冻结官方 LigandMPNN 编码器，训练轻量级图解码器以并行恢复被掩码的残基序列；推理从全掩码序列出发，复用一次编码得到的结构表征，并按空间区域（活性口袋 / 非口袋骨架）应用差异化采样温度。

[后训练评测归档](reproduction/post_training/README.md) 汇总 GRPO 与 QM-DPO 的公开结果和审计入口。

## 主分支当前最新进展

- **12 月 6 日 `V3 Stage 2 (50k)` 完训收官 + `V3-Stage2-M5 (On-Policy / Off-Policy)` 进化–量子联合后训练**：
  - **`V3 Stage 2` 50k 终版落盘 + Step 1 补全评测（BF16/`test140` 测速 · True-Holo `Boltz-2` 基线 · `3+1` ESMFold）**：完成 Phase 2B 纯 Tier-1 晶体抛光（`35k→50k`），`val_v3` 口袋均值升至 **`61.44%`**（`novel_fam 58.58%`），`EnzBench-Dev 8+2 (0.22/0.32)` 达 **`57.14% / 56.68%`**（整链 `54.21%`、`post-LMPNN 12` `55.77% / 56.11%`），`test140` 80 酶口袋中位冲至 **`70.65%`**（超越官方 AR `68.47%` 与 V2.3 `66.67%`），109 酶 ESMFold `8+2` `scTM≥0.8 = 98.17%` / `pkt_RMSD 1.564 / 1.043 Å`、`3+1` `scTM 0.9466 / scRMSD 2.313 Å / scTM≥0.8 97.71%`；RTX 5090 BF16 同卡测速（`V3 Stage 2` 与 `V3-Stage2-M5` 同架构零额外开销）达 `EnzBench-Dev` **`3+1 130.0 ms (7.58×)` / `5+1 184.6 ms (5.34×)` / `8+2 273.5 ms (3.61×)`**、`test140` **`3+1 81.1 ms (8.18×)` / `5+1 114.1 ms (5.82×)` / `8+2 180.0 ms (3.69×)`**，并补齐 True-Holo `Boltz-2` 上 `Official AR (42.9%)`、`V3 Stage 1 (32.1%)` 与 `V3 Stage 2 (8+2: 39.3%, pkt≤2Å 46.4% 平 AR)` 同协议基线；详见 [V3 两阶段架构与终榜归档](reproduction/v3_two_stage/README.md)。
  - **`V3-Stage2-M5 (On-Policy)`（主力推荐）**：基于 `V3 Stage 2 (50k)` 现采 `1,150` 个五模态口袋经 `OrbMol + ALPB`（`92.35%` QC 通过率）与 Pareto 门控生成 **`788` 条**零冲突 on-policy 偏好对，结合 600 酶 4-Judge Online Mode-B 进化 RL 与差分学习率联合后训练；在 **109 酶 Apo ESMFold** 上实现统计学显著提升（`p < 0.05`：**`scTM = 0.9489` `+0.0038`、`scRMSD = 2.202 Å` `-0.153 Å` 正面超越官方 AR `2.227 Å`**、`pkt 全局/局部 = 1.511 / 1.027 Å` 全场第一、`pLDDT = 89.00`、`Strict = 65.60%` `+3.21 pp` 并行第一），**5 大跨目标进化与量子指标全线正向**（`VespaG 52% / ProSST 56% / ESM3 60% / ThermoMPNN 56%`、`OrbMol+ALPB` 中位 `-31.18 kcal/mol`），并将 **`val_v3` 推至 `61.56%`**、`NonEnz-60` 修复至 **`61.77% / 57.35%`**（双胜官方 AR）。同步归档 `Off-Policy` 变体（`EnzBench-Dev 8+2` 中位 **`60.00%`**、`OrbMol+ALPB -33.60 kcal/mol` `68.2%` 胜率）。详见 [12 月 6 日 V3-Stage2-M5 完整报告](reproduction/2026-12-06/README.md)。

- **12 月 5 日 V3 两阶段底座重构（`Stage 1` 通用并行底座已锁定 + `Stage 2` 酶催化特化 Phase 2A 收官）**：彻底解耦通用并行化与酶催化特化。**Stage 1（`192d × 6L` 并行解码器 `3.99M` + 100% 冻结原生 `ctx=25` 官方编码器，100% 纯非酶 Plan A 训 125k 步，0 酶数据）** 在 `EnzBench-Dev`（`8+2 calfix, 0.20/0.32`）上实现 81 酶口袋均值 **`56.25%`**（反超官方 AR `55.81%`、超 V2.3 `+3.02 pp`）、零记忆 `post-LMPNN 12` **`55.77% / 56.36%`**（超 AR `+9.32 / +4.19 pp`）、`NonEnz-60` 宏均 **`57.65%`**（超 AR `+0.61 pp`），109 酶 ESMFold 达 `scTM 0.9484` / `scRMSD 2.242 Å` / `pkt_RMSD 1.577 Å`（双胜 AR）。**Stage 2（零初始化壳层门控 48 原子 `CatalyticShellAdapter` + 非口袋 KL 防遗忘锚点）** 完成 Phase 2A 35k 步后 `val_v3` 冲至 **`60.31%`**（`novel_fam 57.83%`、`LOO 65.17%`、`covalent 61.55%`），同时 `val128` 零遗忘反升至 **`56.25% / 55.94%`**。详见 [V3 两阶段架构与实测归档](reproduction/v3_two_stage/README.md)。

- **12 月 5 日 V2.3 双路升级与 7 种进化-量子融合基准（Eval v2.0）**：基于 `V2.3-200k (26ea835)` 完成新一代 4 裁判在线 Mode-B 进化 RL（`VespaG v2 + ProSST-2048 3D + ESM3-open 1.4B 3D` × `ThermoMPNN-2025`）与全五模态 `OrbMol + ALPB` 量子 DPO（`93.2%` QC 通过率、`850` 条偏好对），并系统评测 7 种融合架构（Rewarded Soup/TIES、双向序贯、交替联合、Pareto 空间解耦、PCGrad 梯度手术与在线 Physics-in-the-Loop 联合 GRPO）及 Eval v2.0 融合体检（`EC 1–7`、同多样性校验、`109` 酶 ESMFold 对打官方 AR、True-Holo `Boltz-2` 10,000 次配对 Bootstrap 95% CI）。冠军 **`M5 (Pareto-Spatial Co-Train)`** 在独立 True-Holo `Boltz-2` 四项核心指标全部显著（`p < 0.05`，零退化 `6W/8T/0L`：`ΔpktLoc -1.002 Å`、`ΔipTM +0.050`、`ΔStrict +14.3 pp`、`ΔHoloPass +21.4 pp`），同时 `ProSST-2048 3D` 胜率 `72.0%` 全场第一。详见 [12 月 5 日完整报告与代码归档](reproduction/2026-12-05/README.md)。

- **12 月 4 日补充评测**：归档 RTX 5090 同卡测速（V2.3 平均 40.85 ms，较官方基线快 16.24×）、val128 的 109 酶回折与 EnzBench-Dev 后训练对照。见 [结果汇总](reproduction/2026-12-04/README.md)。

- **底座架构（`V2.3-Formal 200k`）**：在零架构改动前提下，使用清洗版 Plan A（`48,485`）+ `Enzyme Dataset V3` 全量（`31,634`）扁平二进制 `mmap` 与 `60:40` 均匀混采（Tier-1 `1.0` / Tier-2 `0.8` + `0.15 Å` 轻抖动）完成 `200k` 步训练与精细温度校准（`v2_step200000.pt @ 0.28/0.43`）；`val128` 均值达 `56.23%`（`+1.47 pp` vs V2.2），`test140` 80 酶口袋中位达 `66.67%`（`+2.50 pp` vs V2.2）、60 非酶中位 `63.15%` / 宏均值 `58.02%` 双双正面超越官方自回归 LigandMPNN，RTX 5090 单结构耗时 `43.2 ms`（`~17–20×` 加速），详见 [V2.3-Formal (200k) 正式结果报告](reproduction/v2_enzyme/V2_3_FORMAL_200K_REPORT.md)。
- **底座架构（`V2.2-Formal 125k`）**：完成 4 层 Clean-Residual + 虚拟 Cβ + 边更新并行解码器在 Plan A 80/20 混合池（`50,000` 通用 + `5,044` 酶）上的 `125k` 步正式训练与双区温度标定，详见 [V2.2-Formal (125k) 正式结果报告](reproduction/v2_enzyme/V2_2_FORMAL_125K_REPORT.md)。
- **后训练强化学习（`EnzyArena GRPO` & `ESMFold`）**：在冻结编码器的 `V2.2-125k` 上完成 Stage-A（1600 步）与 Stage-B Mode-B（800 步）实测及 `122` 酶 ESMFold 独立三维回折验证，并实现全程 Mode-B 逐残基优势与通用蛋白 SFT 回放代码（D05），详见 [Stage-A/Mode-B 实测报告](reproduction/enzyarena_rl/docs/03_V2_2_125k_GRPO_StageA与ModeB实测报告.md) 与 [ESMFold 回折报告](reproduction/enzyarena_rl/docs/04_V2_2_125k_ESMFold独立三维回折验证报告.md)。
- **全模态全息酶数据库（`Enzyme Dataset V3`）**：已定稿交付 **`31,634` 条全息训练酶**（Tier-1 实验晶体 `12,423` + Tier-2 严档本地 AlphaFill `19,211`，覆盖 `9,092` 个 30% 家族、全 EC 1–7 与五大配体模态）、**`294` 条全模态验证集 `val_v3`** 以及 **`146` 独立家族主测试集 `test_v3_struct`**（含 `65` 家族绝对时间盲测与 `81` 家族分层留出），全链观测序列三模式复审实现 **`0` 测试泄漏、`0` Donor 泄漏**，详见 [Enzyme Dataset V3 总览](reproduction/enzyme_v3/README.md)。

[2026-11-27 复现归档包](reproduction/2026-11-27/README.md) 记录了早期酶训练 E18 检查点、验证集校准推理配置，以及在 80 个酶结构与 60 个非酶结构上完成的四模型对比结果，包含复现命令、服务器资产路径与校验和，以及汇总与逐结构评测报告。

## 安装环境

```sh
python -m pip install -e .
```

训练与推理入口可通过以下命令查看完整参数说明：`python -m ligandchorus.train --help` 与 `python -m ligandchorus.infer --help`。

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
