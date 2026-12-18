# LigandChorus

给定蛋白质骨架和配体的三维结构，LigandChorus 并行生成候选氨基酸序列，用于酶序列设计。

**[在线浏览交互式论文主页 ↗](https://allure0071.github.io/LigandChorus/)** · **[V4.2 Base 进展](#current)** · **[V3-M5 历史结果](#v3-m5)** · **[文档与归档](#docs)**

| 要查什么 | 从这里开始 |
| --- | --- |
| 模型名称、历史别名与权重 | [模型版本对照](docs/MODEL_VERSIONS.md) |
| 数据集划分、公开文件和封存范围 | [V4.1 数据集](reproduction/dataset_v4_1/README.md) |
| V3-M5 的评测依据 | [EnzBench-Dev 十模型对照表](reproduction/enzbench_dev/README.md#dev-comparison) · [M5 后训练报告](reproduction/2026-12-06/README.md) |
| 交互式论文主页 | [在线浏览 V3-M5 · 20 页](https://allure0071.github.io/LigandChorus/) · [源码与图件](https://github.com/Allure0071/LigandChorus/tree/showcase/paper-homepage-r2/docs) |

<a id="current"></a>
<a id="v42-base"></a>

## V4.2 Base 进展

V4.2 Base 沿用 V4.1 Base 的架构和训练策略，使用 **V4.1 数据集**重训，结果待公布。已有的 V4.1 Base 和 V4.1-M5 权重早于 2026-12-18 冻结的数据划分。

| 划分 | 规模 | 组成与用途 |
| --- | ---: | --- |
| 训练 | 100,122 条 | 通用结构 62,166 条，酶结构 37,956 条 |
| 验证 | 343 条 | 已见家族 186 条，新家族 157 条 |
| 主测试 | 158 条 | General-93 用于常规评测，Blind-65 继续封存 |

Clean-64 和非酶回归面板单独报告。[查看各面板的关系与重叠](reproduction/dataset_v4_1/README.md#panels)

<a id="v3-m5"></a>

## V3-M5 历史结果

V3-M5 冻结 LigandMPNN 编码器，通过并行解码器同时预测多个残基。催化壳层适配器引入活性位点附近的原子信息，M5 后训练再结合进化和量子化学信号。

下表来自已退出常规评测的 EnzBench-Dev。V3-M5 使用 `v3_m5_warm_8p2`，各行的统计范围不同。

| 指标 | 统计范围 | LigandMPNN (AR) | V3-M5 |
| --- | --- | ---: | ---: |
| 推理总耗时 ↓ | 141 个结构，每个生成 10 条序列 | 149.3 秒 | 38.9 秒 |
| 平均口袋序列恢复率 ↑ | 81 个酶 | 56.48% | 56.90% |
| 配体归位率（ligC ≤ 3 Å）↑ | 62 个酶，124 个回折预测 | 57.26% | 60.48% |

在 RTX 5090 上，实测耗时比为 **3.84×**。官方 AR 使用 FP32，V3-M5 使用 BF16，精度差异也会影响耗时。上表不能作为 V4.2 Base 的结果。

<a id="docs"></a>

## 文档与归档

| 主题 | 内容 |
| --- | --- |
| 工程 | [架构图](assets/ligandchorus_v3_architecture.png) · [工程说明](ARCHITECTURE.md) · [推理预设](configs/decoding_presets.json) |
| 评测 | [历史评测协议](docs/EVALUATION_PROTOCOL.md) · [EnzBench-Dev 报告目录](reproduction/enzbench_dev/README.md) |
| 旧版资料 | [完整历史表格、输入格式与复现说明（固定快照）](https://github.com/Allure0071/LigandChorus/blob/0a135bd95264861c7ccb3391d7e3693eb37e8e5a/README.md) |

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

</details>
