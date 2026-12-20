[![LigandChorus](assets/ligandchorus-header.svg)](https://allure0071.github.io/LigandChorus/)

<div align="center">

[English](README.md) · **简体中文**

**[在线论文主页](https://allure0071.github.io/LigandChorus/)** · [模型卡](MODEL_CARD.md) · [成果总览](RESULTS.md) · [路线图](ROADMAP.md) · [文档目录](docs/README.md)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3068ba) ![PyTorch 2.5.1+](https://img.shields.io/badge/PyTorch-2.5.1%2B-b74629) [![Package 3.0.0](https://img.shields.io/badge/Package-3.0.0-13795e)](pyproject.toml)

[![Publication checks](https://github.com/Allure0071/LigandChorus/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/Allure0071/LigandChorus/actions/workflows/checks.yml) · [协作指南](CONTRIBUTING.md)

</div>

**LigandChorus** 根据固定的蛋白质骨架和口袋内配体的三维位置，并行预测多个残基，生成候选氨基酸序列。

| 论文展示 | 当前研究 | 数据集 | 软件包 |
| --- | --- | --- | --- |
| [V3-M5](#v3-m5) | [V4.2 Base](#current) · 成绩待公布 | [V4.1](reproduction/dataset_v4_1/README.md) · 已冻结 | [3.0.0](pyproject.toml) |

**最新发布**　[V3-M5 代码与文档快照](https://github.com/Allure0071/LigandChorus/releases/tag/v3-m5-snapshot-20261218) · [`df13050`](https://github.com/Allure0071/LigandChorus/commit/df13050fae6652a92cb7991af4dd7dd9695911b6)

**2026-12-18**　[RoadA-WT74](RESULTS.md#wt74) 完成天然序列复折核验，模型成绩待测。

<a id="current"></a>
<a id="v42-base"></a>

## V4.2 Base

V4.2 Base 沿用 V4.1 Base 的架构与训练策略，使用 2026-12-18 冻结的[新划分](reproduction/dataset_v4_1/README.md#splits)。

- **训练共 100,122 条**，含 62,166 条通用结构和 37,956 条酶结构。
- **验证共 343 条**，其中 186 条来自已见家族，157 条来自新家族。
- **主测试共 158 条**，General-93 用于常规评测，Blind-65 继续封存。

Clean-64 和非酶回归面板单独报告。[面板范围与重叠](reproduction/dataset_v4_1/README.md#panels) · [模型与权重对照](docs/MODEL_VERSIONS.md)

<a id="v3-m5"></a>

## V3-M5

V3-M5 冻结 LigandMPNN 编码器，结合并行解码器和局部壳层适配器。M5 后训练引入进化和量子化学信号。

![V3-M5 神经网络拓扑、门控残差、推理与训练阶段](assets/v3-overview-zh.svg)

[放大中文版](assets/v3-overview-zh.svg) · [English figure](assets/v3-overview-en.svg) · [论文主页第五页原图](https://github.com/Allure0071/LigandChorus/blob/298316b64d2b88ba672fe5ce69c25e47b63761d6/docs/figures/fig_arch_topology_zh.svg) · [工程说明](ARCHITECTURE.md)

### 历史评测

**EnzBench-Dev** · `v3_m5_warm_8p2`。与 LigandMPNN AR 相比，V3-M5 的配体归位率（≤ 3 Å）高 3.22 个百分点，HoloPass 低 1.62 个百分点。

[![V3-M5 与 AR 历史指标及耗时对比](assets/enzbench-dev-v3-m5-zh.svg)](RESULTS.md)

<details>
<summary>查看数据表与统计范围</summary>

| 指标 | 统计范围 | LigandMPNN (AR) | V3-M5 |
| --- | --- | ---: | ---: |
| 推理总耗时 ↓ | 141 个结构 × 10 条序列 | 149.3 秒 | 38.9 秒 |
| 平均口袋序列恢复率 ↑ | 81 个酶 | 56.48% | 56.90% |
| 口袋恢复率中位数 ↑ | 81 个酶 | 58.33% | 57.14% |
| 配体归位率（ligC ≤ 3 Å）↑ | 62 个酶，124 个回折预测 | 57.26% | 60.48% |
| HoloPass ↑ | 62 个酶，124 个回折预测 | 62.10% | 60.48% |

</details>

[放大结果图](assets/enzbench-dev-v3-m5-zh.svg) · [英文结果图](assets/enzbench-dev-v3-m5-en.svg) · [同批次比较](RESULTS.md)

[十模型主表](reproduction/enzbench_dev/README.md#dev-comparison) · [M5 后训练报告](reproduction/2026-12-06/README.md) · [评测标准与双裁判规范（Eval v4.0）](docs/EVALUATION_PROTOCOL.md)

<a id="docs"></a>

## 文档与归档

| 主题 | 资料 |
| --- | --- |
| 材料与反馈 | [公开状态](AVAILABILITY.md) · [版本与数据集](assets/version-panels.svg) · [安全反馈](SECURITY.md) |
| 工程 | [工程架构](ARCHITECTURE.md) · [推理预设](configs/decoding_presets.json) |
| 版本来源 | [版本沿革](CHANGELOG.md) · [GitHub Releases](https://github.com/Allure0071/LigandChorus/releases) · [展示页源码](https://github.com/Allure0071/LigandChorus/tree/showcase/paper-homepage-r2/docs) |
| 历史记录 | [归档索引](reproduction/README.md) · [EnzBench-Dev](reproduction/enzbench_dev/README.md) · [旧版表格与输入格式](https://github.com/Allure0071/LigandChorus/blob/0a135bd95264861c7ccb3391d7e3693eb37e8e5a/README.md) |

[示例所需材料](AVAILABILITY.md) · 本次快照包含源码和文档，示例所需的 V3-M5 权重需另行获取。

<details>
<summary>V3-M5 示例</summary>

输入文件为 `structure.npz` 和 `v3_stage2_m5_last.pt`。

```sh
python -m pip install -e ".[dev]"
python -m ligandchorus.infer \
  --input structure.npz --weights v3_stage2_m5_last.pt \
  --preset v3_m5_warm_8p2 --samples 10 \
  --output samples.npy --fasta samples.fasta
```

</details>
