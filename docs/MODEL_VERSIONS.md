# LigandChorus 模型版本对照

[← LigandChorus 首页](../README.md) · [文档与归档](../README.md#docs)

| 名称 | 指代 | 状态 |
| --- | --- | --- |
| V4.2-M5.1 | V4.2 后训练模型（P0/P1 修复版 M5） | 基于 `V4.2 Base` 完成双分支后训练（`main_2064/best.pt`，`step_0800.pt`，SHA-256 `ada519dddeb5`），见[管线说明](../reproduction/v4_2_m5_1/README.md)与[正式评测汇总](../reproduction/v4_2_m5_1/results/eval_summary.md) |
| V4.2 Base | 本轮重训模型 | 使用 [V4.1 数据集](../reproduction/dataset_v4_1/README.md) 完成训练（`v4_2_stage2_last.pt`，`479cdcbee6d6`），见[实验登记](V4_2_EXPERIMENT.md)与[十模型评测汇总](../reproduction/v4_2_eval/results/eval_summary.md) |
| V4.1 Base / V4.1-M5 | 已归档模型 | 早于本次划分，见下方权重表 |
| V4.1 数据集 | 2026-12-18 冻结的数据划分 | [训练与验证](../reproduction/dataset_v4_1/README.md#splits) · [测试面板](../reproduction/dataset_v4_1/README.md#panels) |

[历史结果归类](#history) · [历史训练池](#datasets)

## 已归档权重

自 2026-12-18 起，模型名中的 **V4.1** 指原 Balanced 55k 所在的模型系列。单独引用权重时写全 **V4.1 Base** 或 **V4.1-M5**。本次统一名称，权重内容和历史评测数值保持不变。

| 模型名称 | 历史标识 | 权重来源 | SHA-256 前 12 位 |
|---|---|---|---|
| V4.1 Base | V4 Balanced 55k · `v4_base_55k` | Stage 1 → Balanced 55k 末步 | `877bdfed1bbd` |
| V4.1-M5 | V4-M5 Balanced 55k | V4.1 Base → M5 | `5ee48f0b2573` |
| V4.1-Potts R1 | V3-Potts Run 1 · `r1_potts_55k` | Stage 1 独立训练 | `ff46341ba11f` |
| V4.1-Potts R2 | V3-Potts Run 2 · `r2_potts_reuse_55k` | Stage 1 独立训练，含 Adapter Reuse | `d40e0043f610` |
| V4 Pure Base | Pure 60k | Stage 1 → Pure 60k 末步 | `481310269dc8` |
| V4 Pure-M5 | V4-M5 Pure 60k | V4 Pure Base → M5 | `e525974673d8` |
| V4 LightPin Base | LightPin 60k | Stage 1 → LightPin 60k 末步 | `14e00712be38` |
| V4 LightPin-M5 | V4-M5 LightPin 60k | V4 LightPin Base → M5 | `840855c91056` |

<a id="history"></a>

## 历史结果如何归类

优先按权重哈希识别模型。多个实验复用了 `stage2_v4_last.pt`、`v3_stage2_m5_last.pt` 和 `v4m5_*`，仅凭文件名或结果键无法区分版本。

| 档案中的上下文 | 报告中的名称 |
|---|---|
| `track_balanced55k_quotav1/stage2_v4_qv1_bal_55k` 的末步权重 | V4.1 Base |
| `track_balanced55k_quotav1/v4_m5_ckpt` 或同一实验下的 `eval_tight` 中的 `v4m5_*` | V4.1-M5，保留各自的解码方式 |
| `track_lightpin60k` 中的 `v4m5_*` | V4 LightPin-M5 |
| `eval_v4m5_pure_60k` 中的 `v4m5_*` | V4 Pure-M5 |
| 上述报告中的 `orig_v3m5_*` | 原 V3-M5 对照 |

Clean-64 中 `v4_base_55k__mode_a__locked` 对应 **V4.1 Base · A · locked**，`r2_potts_reuse_55k__mode_d__unlocked` 对应 **V4.1-Potts R2 · D · unlocked**。A、D、E 表示解码模式，locked、unlocked 表示评测条件。历史 JSON 键和路径保留原值，便于复核。

<a id="datasets"></a>

## 数据版本

V4 Pure 和 V4 LightPin 使用 [Enzyme Dataset V4 原始池](../reproduction/enzyme_v4/README.md)（39,952 条）。V4.1 Base 与两轮 V4.1-Potts 使用 [V4 quota_v1](../reproduction/enzyme_v4/QUOTA_V1.md)（38,299 条）。两轮 Potts 与 V4.1 Base 共用训练池，各自从 Stage 1 初始化。

数据集名、General-93 测试集名、Eval 协议号与软件包版本独立维护。
