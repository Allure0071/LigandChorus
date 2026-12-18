# Research materials · 研究材料公开状态

[English](README.md) · [中文](README_CN.md) · [Results / 成果](RESULTS.md) · [Archive / 归档](reproduction/README.md)

**Scope / 范围**　This inventory covers the public main branch and GitHub Releases. A report, manifest or checksum does not establish availability of the underlying files. 本表按仓库和正式发布附件分别核对。报告中的路径、文件名和校验值仅用于定位对应版本。

## Code and models / 代码与模型

| Material / 材料 | Status / 状态 | Evidence / 依据 |
| --- | --- | --- |
| Source and software metadata / 源码与软件版本 | Public / 公开 | [Source](ligandchorus/) · [Package metadata](pyproject.toml) |
| V3-M5 figures and reported results / 图件和历史结果 | Public / 公开 | [Model card](MODEL_CARD.md) · [Results](RESULTS.md) · [Showcase](https://allure0071.github.io/LigandChorus/) |
| Early release attachments / 早期发布附件 | Public / 公开 | [Two-stage 100k](https://github.com/Allure0071/LigandChorus/releases/tag/two-stage-100k-20261129) · [V2.3](https://github.com/Allure0071/LigandChorus/releases/tag/v2.3-qmdpo-20261204) |
| V3-M5 and V4.2 checkpoints / 权重 | No matching GitHub Release / 未见对应发布附件 | [Release history](CHANGELOG.md) · [Model identities](docs/MODEL_VERSIONS.md) |
| Third-party materials / 第三方材料 | Separate terms / 单独核对来源与授权 | [Vendored LigandMPNN notice](ligandchorus/_vendor/LIGANDMPNN_LICENSE) · [Package dependencies](pyproject.toml) |

## Dataset V4.1 / 数据集 V4.1

![Model chronology and dataset panels / 模型与评测面板](assets/version-panels.svg)

| Material / 材料 | Public / 公开范围 | Outside this release / 未随本次划分公开 |
| --- | --- | --- |
| Train and validation / 训练与验证 | [Manifests, indices and summaries / 清单、索引与摘要](reproduction/dataset_v4_1/README.md#splits) | Full source pools / 完整原池 |
| General-93 and Clean-64 | [Panel lists / 样本清单](reproduction/dataset_v4_1/README.md#panels) | Original structures and references / 原始结构与参考文件 |
| RoadA-WT74 ⊂ General-93 | [WT counts and SHA-256 / 复折统计与文件指纹](#wt74-files) | Combined list and Rare-12 summary / 合并名单与 Rare-12 汇总文件 |
| Non-enzyme-60 | [Manifest and archive / 清单及归档包](reproduction/dataset_v4_1/README.md#availability) | No broader pool implied / 仅覆盖该面板 |
| Blind-65 | Count and set fingerprint / 计数与集合指纹 | Membership and reference files remain sealed / 名单与参考文件封存 |

The 158 primary records include the sealed 65. The two auxiliary panels are reported separately. 主测试 158 条包含封存的 65 条，不能将 158 当成已公开或已评测样本数。General-93 和 Clean-64 有 24 个 PDB 重合。

<a id="wt74-files"></a>

## RoadA-WT74 · Archive files / 归档文件

The [2026-12-18 discussion record](docs/M5_DISCUSSION_2026-12-18.md) publishes both SHA-256 digests. The files themselves remain in project storage. 讨论记录公开了以下两份文件的 SHA-256，未附原文件。公开的 [General-93 清单](reproduction/dataset_v4_1/test/general93.tsv)列出全部 93 条来源记录，不能替代 74 条子集名单。

| File / 文件 | Scope / 内容 | Public status / 公开状态 |
| --- | --- | --- |
| `road_a_wt74.tsv` | Combined WT subset / 74 条合并名单 | Digest only / 仅指纹 |
| `protenix_mini_ism_v0.5.0_summary.json` | Rare-12 WT summary / 12 条天然序列复折汇总 | Selected statistics and digest / 部分统计与指纹 |

[WT coverage and model results / 天然序列覆盖与模型成绩](RESULTS.md#wt74)

For each release, update this table with the tag and verified asset scope. 新增正式发布时，请同步更新标签和附件覆盖范围，避免用早期附件代指新模型。
