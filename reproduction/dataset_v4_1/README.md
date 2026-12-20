# V4.1 数据集

[← LigandChorus 首页](../../README.md) · [文档与归档](../../README.md#docs)

[训练与验证](#splits) · [测试面板](#panels) · [发布范围与核验](#availability)

2026-12-18 冻结。两阶段训练共 **100,122 条**，验证 **343 条**。结构主测试共 **158 条**，其中 65 条封存。两套辅助面板独立报告。

本次划分用于 V4.2 Base 重训。[已有 V4.1 模型](../../docs/MODEL_VERSIONS.md)早于本次划分，历史成绩不能计作本版重训结果。

<a id="splits"></a>

## 训练和验证

| 划分 | 记录数 | 样本单位与组成 | 文件 |
|---|---:|---|---|
| General V4.1 Cap 12 | 62,166 | 46,865 个 PDB 的组装体，23,745 个 30% 序列簇 | [选样表](general/selection.tsv) · [来源清单](general/manifest.jsonl) |
| Enzyme V4.1 Train | 37,956 | 14,826 条 Tier-1 实验结构，23,130 条 Tier-2 AlphaFill | [清单](enzyme/train.tsv) · [索引](enzyme/train_indices.npy) |
| V4.1-val.1 | 343 | 新增 Tier-1，族内 186，新家族 157 | [清单](enzyme/val.jsonl) · [索引](enzyme/val_indices.npy) |

General 允许部分酶，19,517 条来自带 EC 注释的 PDB。通用池与完整酶池按 PDB 和精确链隔离，允许不同成员共享家族。通用回放不增加样本数。旧 50k 和去重版仅作历史对照。

通用选样表的 index 是冻结后的行号，来源清单的 index 是源记录编号，以 key 对齐。酶训练和验证的 source_index 都是原池 train_enzyme_v4_pre202508_quota_v1 的零基行号。两份索引互斥且覆盖全部 38,299 条。直接使用完整原池会混入验证样本。

族内与新家族按酶原池 C30 区分。族内样本在训练侧同 C30 内至少保留两个其他 C95，新家族在训练侧没有同 C30。训练与验证 C95 交集为零。验证只用于调参与选权，旧版 294 条已退役。

<a id="panels"></a>

## 测试

| 面板 | 数量 | 组成与用途 |
|---|---:|---|
| [General-93](test/general93.tsv) | 93 | Road A 来源池，Dev-81 和 Rare-12。2026-12-18 已补测 Rare-12 WT 复折（12/12 通过）；新版三维子集 **RoadA-WT74** 含历史 62 + 新 12 = 74 条，见[评测规范](../../docs/EVALUATION_PROTOCOL.md)与[复折报告](../road_a_rare12_20261218/README.md) |
| [Blind-65](test/coverage.json) | 65 | 59 个时间盲测家族和 6 个新增模态家族，封存 |
| [Clean-64](test/clean64.tsv) | 64 | 40 条 CatInpaint 和 24 条 Dev，催化几何辅助评测 |
| [Non-enzyme-60 V4.1](test/nonenzyme60.tsv) | 60 | 非酶回归，24 个目标链序列簇，12 簇各 2 条、12 簇各 3 条 |

General-93 与 Blind-65 组成主面板。Clean-64 与 General-93 共享 24 个 PDB。三个公开面板共 217 条记录、193 个不同 PDB。Dev-141 整体退役，旧非酶成绩仅用于历史对照。

[非酶数据包](test/nonenzyme60.zip)包含 60 套输入、骨架、对齐、独立参考和来源记录。输入路径相对解压根目录，参考文件含原生序列，仅供评测。10 条仅注释跨膜转运、无已知化学转化反应的记录标为 transport_only。来源见清单中的 RCSB PDB 与 UniProt 链接。

<a id="availability"></a>

## 报告覆盖核验

工具的 A 模式按完整 General-93 统计来源覆盖。历史 Road A 三维报告在此口径下是 62/93，按当时 WT 子集核对则是 62/62。`missing` 只统计未出现在报告里的来源记录，不能直接当作复折失败数或待补测数。

在仓库根目录核对已有三维报告，每份 JSON 对应一种条件，包含 `per_enzyme` 数组。工具优先读取 `raw_key`，其次读取 `key`。只检查成员和 `samples` 列表是否非空，不验证具体分数、候选数或模型身份。

```sh
python reproduction/dataset_v4_1/audit_road_reports.py A road_a_report.json
python reproduction/dataset_v4_1/audit_road_reports.py B-1 road_b1_report.json
```

可同时传入多份同一任务的报告，逐份输出 JSON。缺项、多余、重复、空样本或提供的 B-1 来源标签与清单冲突时，`coverage_ok` 为 false，进程返回 1。两条路线的报告分别统计，缺失记录单列。工具只读取公开名单与指定报告。

## 发布范围与核验

GitHub 提供划分清单、索引、验收摘要和非酶包。通用及酶原池大文件、General-93 与 Clean-64 原始结构和参考仍在项目存储。Blind-65 只发布计数和集合指纹，按小写 PDB ID 排序，每行一个，包含末尾 LF，计算 SHA-256。

| 项目存储中的相对位置 | 核对依据 |
|---|---|
| `v23_mmap_datasets/general_v41/` | [文件指纹](general/dataset.sha256) · [选样统计](general/audit.json) · [隔离结果](general/checks.json) |
| `v23_mmap_datasets/train_enzyme_v4_pre202508_quota_v1/` | [原池指纹和划分记录](enzyme/audit.json) |
| `enzyme_dataset_v3plus_20261213/manifests/test_v4_struct_158_panel.jsonl` | [面板交集与封存指纹](test/coverage.json) |
| `nonenzyme60_v41/` | [非酶验收](test/checks.json) |

通用池和非酶面板的保护序列筛查采用 MMseqs2 双向检索，一致性至少 30%，双边覆盖至少 80%，E 值不超过 0.001。零命中结论限于归档保护序列和检索阈值。非酶面板复检了 145 条实际输入链。

在仓库根目录使用 Python 3.10+ 和 NumPy 运行本地核验。

```sh
python reproduction/dataset_v4_1/verify.py
```

脚本核对 [SHA256SUMS](SHA256SUMS)、行号、划分覆盖、C95 隔离、C30 分组与公开面板交集。服务器原始数据检索和封存测试不在脚本执行范围内。本次发布未切换训练入口或评分逻辑。
