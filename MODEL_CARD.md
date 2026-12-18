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

V3-M5 was evaluated on the retired EnzBench-Dev panel. The [results table](RESULTS.md) separates sequence, structure and runtime denominators. The V4.1 dataset split belongs to V4.2 Base. Older V4.1 models predate that split.

V3-M5 使用旧版 EnzBench-Dev 评测。新划分沿用了部分旧样本，跨版本比较需核对面板交集。个别指标的差异未给出显著性结论，不能直接推广到未见家族。

[Dataset scope / 数据范围](reproduction/dataset_v4_1/README.md) · [Version mapping / 版本对照](docs/MODEL_VERSIONS.md)

## Availability and attribution / 公开范围与引用

[Material inventory / 材料公开状态表](AVAILABILITY.md)

- **Code / 代码** — [Source](ligandchorus/) and [reports](reproduction/README.md) are available separately from model weights. 仓库包含代码和报告，运行所需权重与结构文件需单独核对。
- **Weights / 权重** — [Release assets](https://github.com/Allure0071/LigandChorus/releases) cover earlier milestones. 已列出的早期发布附件不能替代 V3-M5 权重。
- **Data / 数据** — Published manifests have narrower coverage than the original data. 划分清单与原始结构的公开范围不同，Blind-65 仅公开计数与集合指纹。
- **Citation / 引用** — Record the model name, panel, report link and commit SHA. 引用时注明模型、面板、报告和提交编号，便于定位同一版本。
