# LigandChorus

[单阶段 80/20 混合训练与 140 结构正式结果](reproduction/mixed_stage/README.md) · [混合训练报告](reproduction/mixed_stage/REPORT.md)  
[两阶段训练与 140 个结构的正式结果](reproduction/two_stage/README.md) · [两阶段报告 PDF](reproduction/two_stage/REPORT.pdf)  
[酶数据集 V2：8,487 清洗训练集与 59 家族时间外推测试集](reproduction/enzyme_dataset_v2/README.md) · [**酶数据集 V3：31,634 全模态全息训练集 + 294 验证集 + 146 家族测试集**](reproduction/enzyme_v3/README.md)  
[V2/V2.1/V2.2 酶感知并行架构](reproduction/v2_enzyme/README.md) · [V2-Pilot 诊断](reproduction/v2_enzyme/PILOT_DIAGNOSIS.md) · [V2.1 诊断](reproduction/v2_enzyme/V2_1_PILOT_DIAGNOSIS.md) · [V2.2 (40k) 诊断](reproduction/v2_enzyme/V2_2_PILOT_DIAGNOSIS.md) · [**V2.2-Formal (125k) 正式结果报告**](reproduction/v2_enzyme/V2_2_FORMAL_125K_REPORT.md)  
[EnzyArena 实证驱动的酶活性 GRPO 强化学习](reproduction/enzyarena_rl/README.md) · [V2.2-125k GRPO 实测](reproduction/enzyarena_rl/docs/03_V2_2_125k_GRPO_StageA与ModeB实测报告.md) · [ESMFold 独立回折验证](reproduction/enzyarena_rl/docs/04_V2_2_125k_ESMFold独立三维回折验证报告.md) · [全程 Mode-B 强化学习与基底协同方案 (D05)](reproduction/enzyarena_rl/docs/05_全程ModeB强化学习与基底协同训练方案.md)  
[**V2.2→QM-DPO 全流程实验与审计总报告 (Q0–Q3 / R0–R4 / 109 酶 ESMFold)**](https://github.com/Allure0071/LigandChorus/blob/v2.2-audit-report/reports/round_v22_to_qmdpo_20261203/V2_2%E8%87%B3%E5%BD%93%E5%89%8D%E5%85%A8%E6%B5%81%E7%A8%8B%E5%AE%9E%E9%AA%8C%E4%B8%8E%E5%AE%A1%E8%AE%A1%E6%80%BB%E6%8A%A5%E5%91%8A.md) · [**LigandChorus V3 演进与评测方案（待定）**](https://github.com/Allure0071/LigandChorus/blob/v2.2-audit-report/LigandChorus_V3_%E5%AE%8C%E6%95%B4%E6%BC%94%E8%BF%9B%E4%B8%8E%E8%AF%84%E6%B5%8B%E6%96%B9%E6%A1%88_%E5%BE%85%E5%AE%9A.md) · [原始 JSON 审计快照 (`v2.2-audit-report`)](https://github.com/Allure0071/LigandChorus/tree/v2.2-audit-report/reports/round_v22_to_qmdpo_20261203/raw_json)

**LigandChorus** 是面向配体条件固定骨架酶序列设计的结构感知并行解码研究实现（源自 E18 架构，并持续演进至 V2.2 干净残差并行解码器、GRPO 强化学习与量子物理偏好对齐 `QM-DPO` 体系）。模型冻结官方 LigandMPNN 编码器，训练轻量级图解码器以并行恢复被掩码的残基序列；推理从全掩码序列出发，复用一次编码得到的结构表征，并按空间区域（活性口袋 / 非口袋骨架）应用差异化采样温度。

## 最新阶段进展摘要（2026-12-03 · `V2.2-125k` 审计与后训练验收）

完整审计报告与 17 份原始 JSON 归档于 [`v2.2-audit-report`](https://github.com/Allure0071/LigandChorus/tree/v2.2-audit-report) 分支（代码升级见 [`feat/r1-r2-grpo-audit`](https://github.com/Allure0071/LigandChorus/tree/feat/r1-r2-grpo-audit) 与 [`feat/general-mmap-store`](https://github.com/Allure0071/LigandChorus/tree/feat/general-mmap-store)）：

- **量子物理评测底座验收（`Q0` / `Q1`）**：建立**固定天然口袋残基 + 截断端中性化 + 3 种子中位**的 `GFN2-xTB // GFN-FF (ALPB)` 物理打分协议，216 构象 **`100%` 数值收敛与洁净质控通过**，重复打包中位噪声压至 **`0.362 kcal/mol`**，大边际对排序一致性 `87.0%`。
- **GRPO 深度审计与 D05 `2×2` 消融排雷（`R0–R4`）**：
  - `R1` 补齐 SaProt 显式三维 `3Di` 路径，实证现有 `Stage-B` 在 `explicit_3di (aa_given_3di)` 下仍以 **`19/24 (79.2%)`** 胜过 Base，但与旧 `aa+#` 的酶内排序 Spearman 仅 `0.393`；`R2` 补齐 `16/16` 专项单测并量化低温 `k3` 偏差（`3.28×`）。
  - `R3/R4` 修复通用蛋白回放 `KeyError: 'loss_mask'` Bug，实测抓获 D05 未中心化 `--mode-b-token-adv`（`Arm C/D`）的严重 **Masked-PLL 奖励投机**（ESMFold 严苛折叠通过率从 `63.30%` 崩至 `15.14%`），并锁定 **`Arm B`（原有混合优势 + 通用蛋白 SFT 回放）** 为最稳健 GRPO 配方。
- **`Q3 QM-DPO` 独立三维回折全面突破（`Q2` / `Q3` / `109` 酶 ESMFold）**：仅用 `70` 酶 / `332` 对量子偏好 / `168` 次更新，`Q3 QM-DPO` 在独立 `109` 酶 ESMFold 三维回折 **`10/10` 项指标全面超越 Base 与最优 GRPO**，且同步提升 80-酶口袋恢复率与 60-非酶泛化：

| 模型（均从 `V2.2-125k` 同起点微调） | 80-酶 口袋中位 | 60-非酶 整链均值 | 24-酶 量子中位 $\Delta E$ | 109-酶 ESMFold `pLDDT` | **109-酶 `口袋 RMSD ≤ 2Å`** | **109-酶 严苛全通过率** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2_2_base`** | `65.75%` | `49.01%` | `-54.37` | `88.32` | `79.36%` | `63.30%` |
| **`Arm B`（最优 GRPO, 150 upd）** | `66.62%` | `49.31% (+0.30)` | — | `88.20` | `80.28% (+0.92)` | `62.39%` |
| **`Arm D`（D05 失败对照, 150 upd）** | `56.25%` *(崩)* | `36.65%` *(崩)* | — | `79.66` *(崩)* | `47.25%` *(崩)* | `15.14% (-48.2 pp)` |
| **`Q3 QM-DPO`（量子微调, 168 upd）** | **`68.04% (+2.29)`** | **`49.81% (+0.80)`** | **`-64.11`** | **`88.80 (+0.48)`** | **`83.03% (+3.67 pp)`** | **`64.68% (+1.38 pp)`** |

- **下一阶段衔接**：基于 `1.59 GiB mmap` 通用仓 + **`Enzyme Dataset V3`（`31,634` 全息酶）** 升级下一代底座；主盲测集 `test_v3_struct`（`146` 独立家族，含原 `59` 密封集）全程 **100% 封存未触碰**。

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
