# V4.2 Base 实验登记

**2026-12-19 05:34:46（北京时间）更新：V4.2 Base 两阶段训练已完整完成，`status.json` 状态为 `completed`，`final_summary.json` 已生成。** 2026-12-18 16:52 启动；Stage 1 150,000 步于次日 01:24:02 完成（8.53h），自动校验后 Stage 2 60,000 步于 05:34:46 完成（4.18h）；两段均退出 0，encoder 位级冻结。原始登记内容保留，实际运行与验证结果见文末「实际执行记录」。这是训练中验证集成绩，尚非 General-93 / Clean-64 / Non-enzyme-60 / Blind-65 正式评测。

## 版本与对照

| 项目 | 登记内容 |
|---|---|
| 对照模型 | [V4.1 Base](MODEL_VERSIONS.md)，历史权重 SHA-256 前 12 位为 `877bdfed1bbd` |
| 拟用数据 | [V4.1 Dataset](../reproduction/dataset_v4_1/README.md)，冻结提交 `0a135bd95264861c7ccb3391d7e3693eb37e8e5a` |
| 数据清单 | [SHA256SUMS](../reproduction/dataset_v4_1/SHA256SUMS)，清单自身 SHA-256 为 `e99d93d3038254c9acdb57c203498a4fdbf0f5e62d569f722f5beaaa7622e03b` |
| 计划预算 | General 150,000 步，Enzyme 60,000 步，共 210,000 步。实际完成步数待记录 |
| 版本假设 | 计划沿用 V4.1 Base 架构和其余主要策略。具体实现与历史版本的一致性尚未核验 |

本轮同时变更数据组成、验证划分和训练预算。对照结论只能描述整套方案的差异。旧验证曲线与本轮验证曲线使用不同样本，不能直接用分数差衡量改进。

## 配置对照说明

下表区分用户指定的计划值与运行时实测值。步数按各阶段分别计数，累计数仅用于汇总进度。计划中 Enzyme 的 60,000 步全部属于第二阶段。两个阶段按 General、Enzyme 的顺序连续进行，衔接已由 [run_v4_2.py](../reproduction/v4_2/run_v4_2.py) 实现；Stage 2 只在 Stage 1 退出码 0、步数/编码器冻结/checkpoint SHA 校验通过后启动。

| 阶段 | V4.1 Base 历史步数 | V4.2 计划数据 | V4.2 计划步数 | 增量 | 增幅 |
|---|---:|---|---:|---:|---:|
| General | 125,000 | General V4.1 Cap 12 | 150,000 | 25,000 | 20.00% |
| Enzyme | 55,000 | Enzyme V4.1 Train | 60,000 | 5,000 | 9.09% |
| 合计 | 180,000 | 两阶段 | 210,000 | 30,000 | 16.67% |

本次按明确指定的两个阶段目标数登记。初稿从增量反推的 General 137,500 步与档案不符，已更正。历史合计包含沿用的第一阶段权重所对应的步数。步数增幅不能直接换算成样本遍历轮数或计算量增幅。

### V4.1 Base 历史核验

以 Balanced 55k 末步权重为起点，使用训练协议中的初始权重摘要追溯第一阶段。归档标识分别为 `v3_two_stage_20261204/stage1_general_base_192d6L` 和 `v3_v4data_20261214/track_balanced55k_quotav1/stage2_v4_qv1_bal_55k`。

| 核对项 | 历史记录 | 交叉证据 |
|---|---|---|
| General 数据 | planA_general_clean_48485 | 协议记录池名，现存 meta.jsonl 为 48,485 行。未核对整池逐文件指纹 |
| General 末步 | 125,000 | protocol.json 与 val128_curve.json、valv3_zeroshot_curve.json 两条曲线末步一致，各 13 条记录 |
| 第一阶段末步权重 | stage1_last.pt | 文件摘要与 stage1_final_report.json 和第二阶段协议的 init_stage1_sha256 一致 |
| 第一阶段快照 | stage1_step125000.pt | 与末步文件的整包摘要不同。两个归档内 338 个同名张量存储块逐一核对，内容全部一致 |
| Enzyme 数据 | quota_v1 原池 38,299 行 | 协议与总结指向同一原池，S.bin 实测摘要与协议及[数据审计](../reproduction/dataset_v4_1/enzyme/audit.json)一致。原池行数不代表每条都被抽到 |
| Enzyme 末步 | 55,000 | 协议、train_summary.json 和 val_v3_curve.json 末步一致，曲线最后一条与总结中的最终验证记录相同 |
| 历史酶阶段验证 | val_v3，294 条 | 12 个不同验证步的样本数均为 294。与新版 343 条分开记录 |
| 编码器 | 两阶段报告均记载参数逐位未变 | 依据各自总结，未重新逐参数计算 |
| 归档耗时 | General 10.71 小时，Enzyme 3.90 小时 | 各阶段报告独立计时，不能据此认定两段连续运行 |
| 最终模型 | stage2_v4_last.pt | 实测摘要与训练总结一致，前缀匹配模型版本表中的 V4.1 Base |

下列 SHA-256 对应本次只读核验的原始文件。两阶段同名协议分开标识。

| 归档文件 | SHA-256 |
|---|---|
| General protocol.json | `89a0f497fa13fe7ff652f9647581f900dfe15d0cc7ae8ab7b1f0b90b87e678eb` |
| General stage1_final_report.json | `a0da810a897294d0e2222a9dc24f491c1a55142c04061ca2864280a92b476134` |
| General stage1_last.pt | `363f26b7bda9adf72fcb68ddabfdeb1230cd03a37c23d9933adceaa9c389ab74` |
| Enzyme protocol.json | `a4fca8fa9a4ddc5ade08859fd50d0d6105e08fa5cfe0b1e957d71783a1551a88` |
| Enzyme train_summary.json | `48c8c2d1bc466335ee894b0d6e4525e39f0962a662bfa5f0aeb25734f37223fc` |
| Enzyme val_v3_curve.json | `95e4340126885c96b1b3d9ed3035e79cc73dd346eff6fb80828ece36588ba7a2` |
| Enzyme stage2_v4_last.pt | `877bdfed1bbd0296b04401f982a3130e4fd1409a33705529f07a71cc84d36772` |

### 版本与字段口径

| 字段 | 记录约定 | 需要区分的内容 |
|---|---|---|
| 模型版本 | V4.2 Base | 对照为 V4.1 Base，M5 和 Potts 属于独立实验 |
| 数据版本 | V4.1 Dataset | 它与历史 V4.1 模型同名，冻结时间不同 |
| 验证划分 | V4.1-val.1 | 343 条为独立留出，旧版 294 条不计入 |
| 步数 | 分列计划值、实际值和计数单位 | 尚未确认历史日志按批次还是优化器更新计步 |
| 训练策略 | 记录继承项和实际差异 | 已核对并写入 [可执行配置](../configs/v4_2_training.json)；架构、批量、优化器、学习率计划、回放比例、随机种子及保存频率沿用 V4.1 实际运行值 |
| 阶段衔接 | 记录两段作业标识、时间及产物指纹 | 串联代码、Stage 1 权重 SHA 传递及 8 步 smoke 已验证；正式运行待 Stage 1 结束后记录 |

“沿用 V4.1”表示实验意图。未经核对的字段保留为待确认，不能填成默认值或已通过。

## 数据验收

本地 [verify.py](../reproduction/dataset_v4_1/verify.py) 已通过。16 个归档文件的摘要与清单相符。General 共 62,166 条，Enzyme 训练 37,956 条，验证 343 条。酶池两份索引完整覆盖 38,299 条，互不重叠。训练与验证 C95 无交集。该检查未读取服务器原池或盲测内容。

| 用途 | 记录范围 | 当前状态 |
|---|---|---|
| 验证 | V4.1-val.1 族内 186 条、新家族 157 条 | 待实测 |
| 常规结构 | General-93 | 待实测 |
| 催化几何 | Clean-64，与 General-93 共享 24 个 PDB | 待实测 |
| 非酶回归 | Non-enzyme-60 V4.1，24 个目标链序列簇 | 待实测 |
| 独立盲测 | Blind-65 | 保持封存 |

三个公开面板覆盖 193 个不同 PDB。各面板独立报告，比较时核对双方的面板版本、有效样本数和评分代码版本。缺失结果保留为空。

## 运行和归档记录

| 待记录字段 | General | Enzyme |
|---|---|---|
| 作业编号与代码提交 | — | — |
| 环境版本与 GPU 型号 | — | — |
| 开始和结束时间（含时区） | — | — |
| 实际步数与结束状态 | — | — |
| 峰值显存与异常记录 | — | — |
| 日志和验证曲线位置 | — | — |
| 权重文件与 SHA-256 | — | — |

数据冻结提交只标识划分版本。实际运行代码、权重和评测结果须各自记录来源。

## 实际执行记录（2026-12-18）

- 可执行配置：[`configs/v4_2_training.json`](../configs/v4_2_training.json)；运行归档 `v42_20261218/`（含配置快照 `config.snapshot.json`）。
- 实现入口：[`reproduction/v4_2/README.md`](../reproduction/v4_2/README.md)。分叉自经指纹核对的 V3 Stage-1、V4-Data Stage-2 及 V3.1 loss；只替换数据/验证加载、步数与检查点来源，并补上 Stage-2 的 `--resume` 可恢复保存。
- 固定变更：General V4.1 Cap 12 62,166（Stage 1 全部；Stage 2 的 25% 通用回放同源）150,000 步（batch 4、lr 1.5e-4、warmup 1,000、remask 0.4、seed 20261204、每 10,000 步验证）。Enzyme V4.1 Train 37,956（由冻结 38,299 原池的 `train_indices.npy` 取子集，排除 343 条验证）60,000 步，沿用实际 2A=30,000，因此 2B=30,000（batch 4、lr_adapter/gate 2e-4、lr_dec 3e-5、weight_preset balanced、cat_pin 0.2→0.0、kl 0.25、pocket_weight 1.6、warmup 500、val/resume 每 5,000 步、seed 20261214）。
- 验证：两个训练器只用 `V4.1-val.1` 343 条（族内 186 / 新家族 157）。v41_validation.py 从冻结 val.jsonl 与 V4 详细元数据合并 pocket_positions；旧 val128/val_v3 评估与旧自动后评估不参与 V4.2 训练。Blind-65 未加载。
- 数据/编码器指纹：预检核验 General header/meta、train_indices、val_indices、val.jsonl、V4 详细元数据、S.bin、catalytic_mask、encoder 共 9 项全部通过；train/val 索引互斥且恰好覆盖 38,299 原池。
- Smoke（2026-12-18 08:51:02–08:51:40 UTC，GPU 2）：8 步 Stage1 → 自动 Stage2 均退出 0；Stage1 `encoder_bitwise_unchanged=true`，val n=6；Stage2 校验 Stage1 SHA、val n=6、encoder 冻结。正式运行前已清理 smoke 产物。
- 正式运行（归档目录 `v42_20261218/`，GPU 2 RTX 5090）：2026-12-18 16:52:00 CST 启动。Stage 1 PID 106753 于 2026-12-19 01:24:02 CST 正常结束（8.53h，150,000/150,000 步，returncode 0，encoder 位级未变），权重 `stage1_general/stage1_last.pt`，SHA-256 `75dd77ccda146f3f83f3789266b713e84d27a5bfbcc8060fa2b8775dbefa350d`。总控核验其 report SHA、步数及 encoder 后自动启动 Stage 2（PID 122784）；Stage 2 于 05:34:46 CST 正常结束（4.18h，60,000/60,000 步，returncode 0，encoder 位级未变），最终权重 `stage2_enzyme/v4_2_stage2_last.pt`，SHA-256 `479cdcbee6d6812877fe11cd7151b64d552dcd4d1790f96d4396a2d84358d94d`。墙钟总耗时 12h42m46s。`status.json`=completed，`final_summary.json` 已由总控生成；两阶段 log/protocol/验证曲线/检查点均在对应 stage 子目录。
- 训练中验证（V4.1-val.1 343 条；仅验证，不是正式测试）：Stage 1 末步150,000 口袋恢复率53.99%、全链50.88%、新家族口袋52.73%、LOO58.45%；曲线最高口袋恢复率54.09%@100k，末步接近峰值。Stage 2 初始化 step0 口径口袋54.00%、全链51.22%、族内55.12%、新家族52.66%；末步60,000 口袋56.94%、全链52.45%、族内58.43%、新家族55.17%、LOO62.20%、adapter gate abs mean0.02012 (max0.0514)。相对 Stage 2 step0，口袋+2.94pp、全链+1.23pp、族内+3.31pp、新家族+2.51pp；口袋峰值56.96%@40k，随后基本平台波动。`best_valv41_novel.pt` / `best_valv41_overall.pt` 与末步权重分开保留，后续评测应明确选用哪一个。

## 正式评测记录（2026-12-19，独立测试面板）

入口与复现脚本：[`reproduction/v4_2_eval/`](../reproduction/v4_2_eval/README.md)；归档目录 `base_eval_v41_20261219/`，本地汇总 [`results/eval_summary.md`](../reproduction/v4_2_eval/results/eval_summary.md) 与 [`eval_summary.json`](../reproduction/v4_2_eval/results/eval_summary.json)。评测权重为 **V4.2 Base 最终末步** `v4_2_stage2_last.pt`（SHA-256 `479cdcbee6d6812877fe11cd7151b64d552dcd4d1790f96d4396a2d84358d94d`），未使用测试成绩调参；General-93 / Non-enzyme-60 / RoadA-WT74 / Clean-64 均来自冻结的 V4.1 评测数据，未读取 Blind-65。

校准只用 `V4.1-val.1` 343 条与历史多样性窗口（口袋 15.10%、全链 20.00%、10 条/结构、3+1 BF16）。V4.2 选中 `T_in=0.26 / T_out=0.30`，val 口袋/全链多样性 15.35% / 20.12%；其他五个历史基模选中 `0.24 / 0.30`。所有正式面板各模型独立使用自己的校准预设。外部对照不调温，沿用原生设置：Official LigandMPNN（T=0.10、no side-chain context）、Official ProteinMPNN（v_48_020、T=0.10）、LASErMPNN（0.1A split、T=0.10）、ADFLIP（fixed dt=0.125、T=0.10）；外部对照只跑原生 **Unlocked** 条件。

| 模型 | T_in/out | General-93 口袋/全链 | Non-enzyme-60 族均值/全样本口袋 | RoadA-WT74 scTM / scRMSD / ligC | WT74 physStrict | Clean-64 Equal5 Locked / Unlocked |
|---|---:|---:|---:|---:|---:|---:|
| V4.2 Base | 0.26 / 0.30 | 57.41 / 55.41 | 50.87 / 51.03 | 0.9256 / 1.9743 / 7.2518 | 50.68% | 49.69% / 50.62% |
| V4.1 Base | 0.24 / 0.30 | 57.67 / 55.28 | 49.60 / 49.68 | 0.9252 / 2.0058 / 6.4054 | 54.05% | 50.55% / 49.61% |
| V4 Pure Base | 0.24 / 0.30 | 58.10 / 55.37 | 50.64 / 50.69 | 0.9272 / 2.0502 / 7.1452 | 54.05% | 52.42% / 48.52% |
| V4 LightPin Base | 0.24 / 0.30 | 58.13 / 55.31 | 50.42 / 50.45 | 0.9222 / 2.1151 / 7.0278 | 55.41% | 49.45% / 52.66% |
| V3.1 Base | 0.24 / 0.30 | 58.28 / 55.67 | 50.27 / 50.32 | 0.9242 / 2.0351 / 6.9681 | 55.41% | 51.80% / 50.86% |
| V3 Base | 0.24 / 0.30 | 57.45 / 55.32 | 50.16 / 50.04 | 0.9266 / 1.9759 / 7.3566 | 54.05% | 50.86% / 52.34% |
| Official LigandMPNN | 原生 | 56.60 / 52.86 | 50.10 / 50.34 | 0.9160 / 2.1415 / 7.4524 | 57.43% | — / 53.67% |
| Official ProteinMPNN | 原生 | 38.23 / 47.25 | 32.12 / 32.42 | 0.9194 / 2.0225 / 9.3707 | 45.27% | — / 37.73% |
| LASErMPNN | 原生 | 53.92 / 54.01 | 43.23 / 43.08 | 0.9018 / 2.5085 / 7.6587 | 54.73% | — / 47.50% |
| ADFLIP | 原生 | 51.94 / 50.37 | 39.58 / 40.08 | 0.9238 / 1.9380 / 7.3122 | 45.95% | — / 46.02% |

评测口径：General-93 与 Non-enzyme-60 V4.1 为 10 条生成/结构；RoadA-WT74 为 K=2 生成/酶 × 5 条 Protenix-Mini-ISM v0.5.0 轨迹（每条酶取 Protenix ranking_score 最高的轨迹；74 条 = 旧可折 62 + Rare-12）；Clean-64 为 64 族 × 4 条生成/族 × 5 轨迹，Locked/Unlocked 为锚点条件；Equal5 为 64 族通过率的未加权平均，分母为 64×4×5 轨迹族内等权。RoadA 主指标 mean_scTM；Clean-64 质量核查 aligned=63、mismatch=1、incomplete=0（65 族参考口径中的1对错配旧标签）。外部对照的 Clean-64 只完成原生 Unlocked，因此不能填 Locked 或与内部 Locked 混比。所有外部对照均由只读上游模型从冻结 PDB 重新生成序列，不读取测试原生序列。原始脚本、日志、逐结构指标与 Protenix 预测均在结果根目录及个人远端仓库留档；本轮只改动个人目录与本地工作树，未推送到 GitHub。

## V4.2-M5.1 后训练与正式评测记录（2026-12-20）

入口与复现脚本：[`reproduction/v4_2_m5_1/README.md`](../reproduction/v4_2_m5_1/README.md)；完整汇总见 [`reproduction/v4_2_m5_1/results/eval_summary.md`](../reproduction/v4_2_m5_1/results/eval_summary.md) 与 [`eval_summary.json`](../reproduction/v4_2_m5_1/results/eval_summary.json)。

- **权重与运行**：基于 `V4.2 Base`（SHA-256 `479cdcbee6d6`），使用 `2,064` 个严格 Tier-1 C30 进化缓存 + `3,244` 条严格 Pareto 偏好对（`726` 个独立 C30，`QC 87.97%`）完成 P0/P1 修复版双分支后训练；按 `V4.1-val.1` 护栏选定 `main_2064/best.pt`（`step_0800.pt`，SHA-256 `ada519dddeb5c7c5a9c80f3ab7e4477751dc41c91d7638000b43addaf97d4689`，`probe_kl = 0.000710`，`encoder_bitwise_unchanged=true`）。
- **校准**：`V4.1-val.1` 选中 `T_in=0.26 / T_out=0.30`（口袋多样性 `15.15%`、全链多样性 `20.07%`），与 `V4.2 Base` 同校准温度。
- **四公开面板核心结果（20,000 次配对 Bootstrap vs `V4.2 Base`）**：`RoadA-WT74` 严格通过 `50.68% → 54.73%`（`81/148`，`+4.05 pp`），其中 `pass_pktg2`（`+5.41 pp`）、`pass_holo_iptm07`（`+6.08 pp`）、`mean_pkt_global`（`−0.1516 Å`）、`mean_pkt_local`（`−0.1000 Å`）、`mean_ipTM`（`+0.0163`）五项 95% CI 全部跨零显著改善；`General-93` 口袋 `57.26%`（`−0.15 pp`）；`Non-enzyme-60` 24 簇口袋 **`51.22%`**（`+0.35 pp`）；`Clean-64` Locked `Equal5` `49.61%`（对齐 63 族 `49.92%`）、Locked `clash_free` **`76.95%`**（`+5.47 pp`），Unlocked `Equal5` **`51.25%`**（`+0.63 pp`）。
- **封存声明**：`Blind-65` 全程未读取、未评测。
