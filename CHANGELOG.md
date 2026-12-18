# Version history · 版本沿革

[English](README.md) · [中文](README_CN.md) · [Archives / 归档](reproduction/README.md) · [GitHub Releases](https://github.com/Allure0071/LigandChorus/releases)

**Model, dataset and software versions are independent.** 模型、数据集和软件包各自编号。以下按研究节点整理，发布附件另列。

| Track / 类别 | Identifier / 版本 | Meaning / 含义 |
| --- | --- | --- |
| Model / 模型 | V4.2 Base | Retraining on dataset V4.1. Results pending. 使用 V4.1 数据集重训，结果待公布。 |
| Prior models / 既有模型 | V4.1 Base · V4.1-M5 | Predate this split. 早于本次划分，详见 [权重对照](docs/MODEL_VERSIONS.md)。 |
| Dataset / 数据 | V4.1 | Frozen on 2026-12-18. [划分与公开范围](reproduction/dataset_v4_1/README.md) |
| Software / 软件包 | 3.0.0 | Python package metadata. [软件包版本声明](pyproject.toml) |
| Showcase / 展示 | V3-M5 | [Interactive project page](https://allure0071.github.io/LigandChorus/) · [20 页展示快照](https://github.com/Allure0071/LigandChorus/tree/c64d8455d2b2319a1416224ba445e285e204254f/docs) |

## Selected milestones · 研究记录

| Record / 节点 | What changed / 关键变化 | Source / 提交 |
| --- | --- | --- |
| V4.2 Base | Clarified the model name while keeping dataset V4.1. 明确重训模型名，保留数据集名称。 | [`8c461ba`](https://github.com/Allure0071/LigandChorus/commit/8c461bac86227a54c4a3ae2b1185b04c5ce60aad) |
| 2026-12-18 · V4.1 | Published the new split. General-93 replaced Dev-141 for routine structural evaluation. 发布新划分，非酶回归独立报告。 | [`0a135bd`](https://github.com/Allure0071/LigandChorus/commit/0a135bd95264861c7ccb3391d7e3693eb37e8e5a) |
| V4.1 model family | Mapped the historical Balanced 55k names to archived checkpoints. 整理历史名称和权重对应关系。 | [`d660d16`](https://github.com/Allure0071/LigandChorus/commit/d660d1613176214e7d62002082117579a9423867) |
| 2026-12-07 · EnzBench-Dev | Unified ten-model benchmark. 首页 V3-M5 数值来自[十模型主表](reproduction/enzbench_dev/README.md#dev-comparison)。 | [`81df997`](https://github.com/Allure0071/LigandChorus/commit/81df9971048493297c56fd0cb81840fe1cdbf0bf) |
| 2026-12-06 · V3-M5 | Earlier cross-generation report. 当日[跨版本报告](reproduction/2026-12-06/README.md)采用较早的评测口径。 | [`b963a06`](https://github.com/Allure0071/LigandChorus/commit/b963a06a672b2c9fd2edcad03a34d858976fb595) |

## Releases · 版本发布

### [V3-M5 · 代码与文档快照](https://github.com/Allure0071/LigandChorus/releases/tag/v3-m5-snapshot-20261218)

`v3-m5-snapshot-20261218` · [`df13050`](https://github.com/Allure0071/LigandChorus/commit/df13050fae6652a92cb7991af4dd7dd9695911b6) · Package / 软件包 `3.0.0`

The snapshot contains source code, bilingual figures and evaluation reports. Model checkpoints are separate.

本次发布收录源代码、中英文图件及评测记录，未附模型权重。[材料清单](AVAILABILITY.md) · [成果总览](RESULTS.md)

### Earlier releases · 历史版本

- [v2.3-qmdpo-20261204](https://github.com/Allure0071/LigandChorus/releases/tag/v2.3-qmdpo-20261204) · V2.3
- [two-stage-100k-20261129](https://github.com/Allure0071/LigandChorus/releases/tag/two-stage-100k-20261129) · Two-stage 100k / 早期两阶段版本

The [v3-pre-refactor-20261207](https://github.com/Allure0071/LigandChorus/tree/v3-pre-refactor-20261207) tag marks a source snapshot. 该标签用于追溯重构前代码。早期附件对应各自的历史模型。
