# Roadmap · 项目路线图

[English](README.md) · [中文](README_CN.md) · [Results / 成果](RESULTS.md) · [Availability / 材料清单](AVAILABILITY.md)

**[V3-M5 · Released / 已发布](https://github.com/Allure0071/LigandChorus/releases/tag/v3-m5-snapshot-20261218)**　Code and documentation / 代码与文档　·　**V4.2 Base**　Research in progress / 当前研究

![Model history, research status and planned work / 模型沿革、研究进度与后续计划](assets/research-roadmap.svg)

[Full-size roadmap / 放大路线图](assets/research-roadmap.svg) · [Version history / 版本沿革](CHANGELOG.md) · [V3 architecture / 两阶段架构](ARCHITECTURE.md)

## Current work · 当前进度

| Track / 方向 | Status / 状态 | Record / 记录 |
| --- | --- | --- |
| V4.2 Base | Dataset V4.1 frozen on 2026-12-18. Results pending. 数据划分已冻结，成绩待公布。 | [Dataset / 划分](reproduction/dataset_v4_1/README.md#splits) · [Model names / 版本对照](docs/MODEL_VERSIONS.md) |
| RoadA-WT74 | Wild-type checks complete for General-93. 74 of 93 passed. 天然序列复折达标 74 条，模型成绩待测。 | [Coverage / 覆盖范围](RESULTS.md#wt74) · [Discussion / 讨论记录](docs/M5_DISCUSSION_2026-12-18.md) |

<details>
<summary>Dataset composition and panel overlap · 数据集组成与面板交集</summary>

![Training, validation and evaluation panels / 训练、验证与测试面板](assets/version-panels.svg)

[Full-size figure / 放大图](assets/version-panels.svg) · [Panel definitions / 面板定义](reproduction/dataset_v4_1/README.md#panels)

</details>

<details>
<summary>Earlier milestones · 历史节点</summary>

- **V2.3**　[Post-training release / 后训练版本](https://github.com/Allure0071/LigandChorus/releases/tag/v2.3-qmdpo-20261204)
- **V3-M5**　[Interactive showcase / 交互展示](https://allure0071.github.io/LigandChorus/) · [Model card / 模型卡](MODEL_CARD.md) · [Historical results / 历史评测](RESULTS.md)
- **V4.1 Base & V4.1-M5**　[Archived models / 历史模型](docs/MODEL_VERSIONS.md)

</details>

## Next steps · 后续计划

- [ ] **V4.2 report / 结果报告**　Report sample counts, overlaps and limitations for each panel. 分面板列出成绩、样本数、交集与局限。
- [ ] **Manuscript / 论文投稿**　Match each figure and table to its source report. 核对图表、原始报告与模型版本。
- [ ] **Paper release / 论文配套发布**　Confirm authorship, licensing and the files to include. 确认署名、授权和附件范围，整理校验值。
- [ ] **Project archive / 项目结项**　Link the manuscript and documentation to a fixed code revision. 归档论文、文档和对应代码版本。

[Earlier releases / 历史发布](https://github.com/Allure0071/LigandChorus/releases) · [Contributing / 协作指南](CONTRIBUTING.md)
