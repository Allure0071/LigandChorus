# Results · 研究成果总览

> **Research records / 研究记录** · [Docs / 文档目录](docs/README.md) · Dated evidence / 仅对应所列版本与日期

[English](README.md) · [中文](README_CN.md) · [Model card / 模型卡](MODEL_CARD.md) · [Results / 成果](RESULTS.md) · [Roadmap / 路线图](ROADMAP.md)

**V3-M5 · EnzBench-Dev · 2026-12-07**

The table summarizes the [archived ten-model comparison](reproduction/enzbench_dev/README.md#dev-comparison). V4.2 Base results are pending.

下表摘自历史十模型主表，采用 V3-M5 的 `v3_m5_warm_8p2` 行。全部为已有计算结果，本页未新增评测。

**3D results / 三维成绩**　The historical ligand placement and HoloPass rows cover **62 enzymes (124 predictions)**. Model results for [RoadA-WT74](#wt74) are pending. 历史配体归位率与 HoloPass 仍按 **62 个酶、124 次预测**报告，不能外推至 74 条。

## V3 comparison / 同批次比较

![V3-M5 minus AR, in percentage points / V3-M5 相对 AR 的百分点差值](assets/dev-comparison.svg)

[Availability / 公开范围](AVAILABILITY.md) · [Panel overlap / 样本交集](#panels)

| Metric / 指标 | Sample / 范围 | LigandMPNN AR | V3 Stage 1 | V3 Stage 2 | V3-M5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Mean pocket recovery ↑ / 平均口袋恢复率 | 81 enzymes | 56.48% | 54.63% | 56.90% | 56.90% |
| Median pocket recovery ↑ / 口袋恢复率中位数 | 81 enzymes | 58.33% | 55.50% | 56.56% | 57.14% |
| Ligand placement ↑ / 配体归位率 | 62 enzymes × 2 | 57.26% | 55.65% | 54.84% | 60.48% |
| HoloPass ↑ / 复合物通过率 | 62 enzymes × 2 | 62.10% | 59.68% | 57.26% | 60.48% |
| Total inference time ↓ / 总推理耗时 | 141 structures × 10 | 149.3 s | 38.9 s | 38.8 s | 38.9 s |

**Interpretation / 如何读表**

- **Recovery** measures agreement with reference residues. V3-M5 and Stage 2 tie on the mean. V3-M5 exceeds AR by 0.42 percentage points. 平均口袋恢复率比 AR 高 0.42 个百分点，低于 AR 的是中位数。
- **Placement** counts predictions meeting ligC ≤ 3 Å. V3-M5 gains 3.22 percentage points over AR while HoloPass drops 1.62 points. 配体定位与复合物综合通过率是两个不同判据，V3-M5 在两列恰好同为 60.48%。124 次预测来自 62 个酶。
- **Timing** compares FP32 AR with BF16 V3-M5 on an RTX 5090. The observed 3.84× ratio includes precision effects. 计时包含精度差异，不能全部归因于模型架构。
- **Attribution** is limited by differences in decoding settings. These are descriptive differences. 各行解码设置有差异，不能单凭表中差值认定 M5 的独立贡献或统计显著性。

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

RoadA-WT74 is a subset of General-93. The **74/93 (79.57%)** figure measures wild-type fold coverage. No model-generated sequence scores have been reported for the expanded panel.

RoadA-WT74 是 General-93 的子集，由原有 62 条和 Rare-12 的 12 条组成。**74/93（79.57%）** 表示天然序列整体折叠达标比例。Rare-12 全部达到折叠阈值，其中 6 条的配体质心偏差不超过 3 Å。扩展面板的模型生成序列三维成绩仍待测。

<a id="panels"></a>

## Panel overlap / 样本交集

General-93 includes Dev-81 and Rare-12. Clean-64 shares 24 PDB entries with General-93. Blind-65 remains sealed.

General-93 沿用旧 Dev 的 81 个酶，另含 Rare-12。Clean-64 与 General-93 共享 24 个 PDB，不能直接相加作为独立样本数。非酶回归单列，Blind-65 仍封存。这里的 Rare-12 与旧报告中的 12 个子集样本须按各自清单解读。
