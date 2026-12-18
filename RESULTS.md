# Results · 研究成果总览

[English](README.md) · [中文](README_CN.md) · [Model card / 模型卡](MODEL_CARD.md) · [Results / 成果](RESULTS.md) · [Roadmap / 路线图](ROADMAP.md)

**V3-M5 · EnzBench-Dev · 2026-12-07**

[Ten-model comparison / 十模型原表](reproduction/enzbench_dev/README.md#dev-comparison) · `v3_m5_warm_8p2` · [RoadA-WT74](#wt74)

## V3 comparison / 同批次比较

![V3-M5 minus AR, in percentage points / V3-M5 相对 AR 的百分点差值](assets/enzbench-dev-v3-m5-en.svg)

[中文结果图](assets/enzbench-dev-v3-m5-zh.svg) · [Availability / 公开范围](AVAILABILITY.md) · [Panel overlap / 样本交集](#panels)

| Metric / 指标 | Sample / 范围 | LigandMPNN AR | V3 Stage 1 | V3 Stage 2 | V3-M5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Mean pocket recovery ↑ / 平均口袋恢复率 | 81 enzymes | 56.48% | 54.63% | 56.90% | 56.90% |
| Median pocket recovery ↑ / 口袋恢复率中位数 | 81 enzymes | 58.33% | 55.50% | 56.56% | 57.14% |
| Ligand placement ↑ / 配体归位率 | 62 enzymes × 2 | 57.26% | 55.65% | 54.84% | 60.48% |
| HoloPass ↑ / 复合物通过率 | 62 enzymes × 2 | 62.10% | 59.68% | 57.26% | 60.48% |
| Total inference time ↓ / 总推理耗时 | 141 structures × 10 | 149.3 s | 38.9 s | 38.8 s | 38.9 s |

Stage 2 and V3-M5 tie on mean pocket recovery. Decoding settings vary across rows. The RTX 5090 timing ratio compares FP32 AR with BF16 V3-M5.

Stage 2 与 V3-M5 的平均口袋恢复率相同。各行解码设置有差异，RTX 5090 上的耗时比包含 FP32 与 BF16 的精度差异。

[Metric notes / 指标说明](reproduction/enzbench_dev/README.md#dev-metrics) · [Protocol / 协议](docs/EVALUATION_PROTOCOL.md) · [Panel history / 面板沿革](reproduction/enzbench_dev/README.md#dev-panel)

## Evidence by version / 分版本查阅

| Version | Evidence / 证据 | Scope / 使用边界 |
| --- | --- | --- |
| V2.3 | [Dec 4](reproduction/2026-12-04/README.md) · [Dec 5](reproduction/2026-12-05/README.md) | Historical post-training reports / 早期后训练记录 |
| V3-M5 | [Dec 6](reproduction/2026-12-06/README.md) · [Dec 7](reproduction/enzbench_dev/README.md#dev-comparison) | Different batches / 首页采用 12 月 7 日主表 |
| V4.1 Base & V4.1-M5 | [Checkpoint history](docs/MODEL_VERSIONS.md#history) | Earlier split / 旧划分归档 |
| V4.2 Base | [Dataset V4.1](reproduction/dataset_v4_1/README.md#panels) | Pending / 尚无本轮公开成绩 |

<a id="wt74"></a>

## RoadA-WT74 · WT coverage / 天然序列复折覆盖

[Discussion record / 讨论记录 · 2026-12-18](docs/M5_DISCUSSION_2026-12-18.md) · [File availability / 文件公开状态](AVAILABILITY.md#wt74-files)

| Source / 来源 | WT evaluated / 已复折 | WT scTM ≥ 0.80 | Below threshold / 未达标 |
| --- | ---: | ---: | ---: |
| Dev-81 | 81 | 62 | 19 |
| Rare-12 | 12 | 12 | 0 |
| **General-93** | **93** | **74** | **19** |

WT coverage reached 74/93 (79.57%). Six of the 12 Rare entries also met the 3 Å placement threshold. Model results are pending.

天然序列复折达标率为 79.57%。Rare-12 中有 6 条同时达到 3 Å 配体归位阈值。WT74 模型成绩待测。

<a id="panels"></a>

## Panel overlap / 样本交集

General-93 includes Dev-81 and Rare-12. Clean-64 shares 24 PDB entries with General-93. Blind-65 remains sealed.

General-93 由 Dev-81 和 Rare-12 组成，与 Clean-64 共享 24 个 PDB。Blind-65 继续封存。
