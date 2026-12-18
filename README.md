# LigandChorus

给定蛋白质骨架和配体的三维结构，LigandChorus 并行生成候选氨基酸序列，用于酶序列设计。

| 模型 | 进展 | 重点 |
| --- | --- | --- |
| **[V3-M5](#v3-m5)** | 已完成评测 | 一次编码，多轮并行解码，兼顾推理速度与口袋设计质量 |
| **[V4.2 Base](#v42-base)** | 使用 V4.1 数据集重训中 | 分开验证已见家族和新家族，检验模型的泛化能力 |

## V3-M5

V3-M5 冻结 LigandMPNN 编码器，通过并行解码器同时预测多个残基。催化壳层适配器引入活性位点附近的原子信息，M5 后训练再结合进化和量子化学信号。

在历史基准 EnzBench-Dev 上，V3-M5 使用 `v3_m5_warm_8p2` 预设，完成同一批序列设计的速度是自回归 LigandMPNN 的 **3.84 倍**。

| 指标 | LigandMPNN | V3-M5 |
| --- | ---: | ---: |
| 推理总耗时 ↓ | 149.3 秒 | **38.9 秒** |
| 平均口袋序列恢复率 ↑ | 56.48% | **56.90%** |
| 配体归位率（ligC ≤ 3 Å）↑ | 57.26% | **60.48%** |

耗时统计覆盖 141 个结构，每个结构生成 10 条序列，使用 RTX 5090。口袋恢复率取 81 个酶的均值，配体归位率来自 62 个酶的 124 个回折预测。

[架构图](assets/ligandchorus_v3_architecture.png) · [M5 后训练报告](reproduction/2026-12-06/README.md) · [历史评测数据](reproduction/enzbench_dev/README.md)

## V4.2 Base

V4.2 Base 沿用 V4.1 Base 的架构和训练策略，正在使用 2026 年 12 月 18 日冻结的 **V4.1 数据集**重新训练。 两阶段训练集共 100,122 条，包含 62,166 条通用结构记录和 37,956 条酶结构记录。

这次重训将 343 条验证样本分成两组，分别观察模型在已见家族（186 条）和新家族（157 条）上的表现。常规结构评测使用 General-93，Blind-65 继续封存。

已有的 V4.1 Base 和 V4.1-M5 权重早于这次划分。本轮重训结果待公布。

[V4.1 数据划分与下载](reproduction/dataset_v4_1/README.md) · [模型与权重对照](docs/MODEL_VERSIONS.md)

<details>
<summary>使用 V3-M5 生成序列</summary>

在仓库根目录安装依赖，另行准备结构文件 `structure.npz` 和 V3-M5 权重 `v3_stage2_m5_last.pt`。

```sh
python -m pip install -e ".[dev]"
python -m ligandchorus.infer \
  --input structure.npz --weights v3_stage2_m5_last.pt \
  --preset v3_m5_warm_8p2 --samples 10 \
  --output samples.npy --fasta samples.fasta
```

[推理预设](configs/decoding_presets.json) · [工程架构](ARCHITECTURE.md)

</details>

[完整历史表格、输入格式与复现说明](https://github.com/Allure0071/LigandChorus/blob/0a135bd95264861c7ccb3391d7e3693eb37e8e5a/README.md)
