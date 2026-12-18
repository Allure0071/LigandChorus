# LigandChorus · Model card / 模型卡

[English](README.md) · [中文](README_CN.md) · [Model card / 模型卡](MODEL_CARD.md) · [Results / 成果](RESULTS.md) · [Roadmap / 路线图](ROADMAP.md)

**V3-M5** is the model shown on the [project page](https://allure0071.github.io/LigandChorus/). **V4.2 Base** is the current research track. Its results are pending.

交互主页展示 V3-M5。V4.2 Base 是当前研究版本，结果待公布。软件包版本 3.0.0 与模型、数据集分别编号。

## Scope / 适用范围

| Topic | English | 中文 |
| --- | --- | --- |
| Purpose | Computational research on fixed-backbone, ligand-conditioned sequence design | 固定骨架、配体条件下的序列设计研究 |
| Input | Backbone geometry and ligand coordinates | 骨架几何信息和配体坐标 |
| Output | Candidate amino acid sequences | 候选氨基酸序列 |
| Evidence | Sequence comparisons, predicted structures and timing | 序列比较、预测结构与耗时 |
| Limits | Neither a measured activity nor a safety assessment | 无法据此确认实验活性或安全性 |

## V3-M5

![V3-M5 training and inference](assets/v3-overview-en.svg)

The frozen encoder and local adapter supply features to the parallel decoder. M5 denotes a post-training stage. Its evolutionary and quantum chemistry signals affect the learned weights. The scoring models are absent from the inference path.

编码器保持冻结。适配器结合编码特征与局部配体信息，结果交给并行解码器。M5 在后训练时利用进化和量子化学信号更新权重，推理时无需调用这些评分模型。

[中文架构图](assets/v3-overview-zh.svg) · [Engineering guide / 工程说明](ARCHITECTURE.md) · [Historical report / 历史报告](reproduction/2026-12-06/README.md)

## Data and evaluation / 数据与评测

V3-M5 · [EnzBench-Dev](RESULTS.md)　/　V4.2 Base · [Dataset V4.1](reproduction/dataset_v4_1/README.md)

General-93 includes 81 former Dev entries. 新版 General-93 沿用旧 Dev 的 81 条酶样本。

[Dataset scope / 数据范围](reproduction/dataset_v4_1/README.md) · [Version mapping / 版本对照](docs/MODEL_VERSIONS.md)

## Availability and attribution / 公开范围与引用

[Material inventory / 材料公开状态表](AVAILABILITY.md)

[Source / 源码](ligandchorus/) · [Reports / 报告](reproduction/README.md) · [Releases / 发布附件](https://github.com/Allure0071/LigandChorus/releases)

- **Citation / 引用** — Record the model name, panel, report link and commit SHA. 引用时注明模型、面板、报告和提交编号，便于定位同一版本。
