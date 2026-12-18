# V4 训练池联合配额修订 · 2026-12-14

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

**V4.1** 是使用本次修订池的模型系列。Balanced 55k 对应 **V4.1 Base**，其后训练版本为 **V4.1-M5**。历史目录、配置键与权重名称见[模型版本对照](../../docs/MODEL_VERSIONS.md)。

**新对照使用独立版本 `train_enzyme_v4_pre202508_quota_v1`。** 原 V4 与旧实验保持对应，既有训练配置和默认路径未切换。两池的行号不同，跨版本比较按 key 关联。依赖行号的缓存和掩码必须与训练池同版。

## 落盘位置

以下路径相对 .60 的 `${ARCHIVE_ROOT}/`。

| 用途 | 位置 |
|---|---|
| 修订版 | `v23_mmap_datasets/train_enzyme_v4_pre202508_quota_v1/` |
| 原始训练池 | `v23_mmap_datasets/train_enzyme_v4_pre202508/` |
| 构建输入快照 | `backups/v4_quota_20261214/source/` |
| 原始文件与快照校验清单 | `backups/v4_quota_20261214/{original,snapshot}.sha256` |

新版根目录中的 `train_enzyme_v4_metadata.jsonl` 与 `meta.jsonl` 逐行对应。新版 `c30_id`、`c95_id` 和各自的 `unified_*` 使用同一套联合聚类代表，原字段保存在 `source_c30_id`、`source_c95_id`。代表 ID 来自原始聚类，代表样本可能不在最终训练池。供体是来源引用，移出训练池不改变原供体记录。

## 结果与适用范围

| 项目 | V4 | quota_v1 |
|---|---:|---:|
| 总记录 | 39,952 | 38,299 |
| V3 继承 / V4 新增 | 29,473 / 10,479 | 27,865 / 10,434 |
| Tier 1 / Tier 2 | 15,733 / 24,219 | 15,169 / 23,130 |
| C30 家族数 / 最大规模 / 超限 | 12,021 / 35 / 334 | 12,021 / 10 / 0 |
| 全局 C95 簇数 / 最大规模 / 超限 | 35,850 / 5 / 83 | 34,626 / 2 / 0 |
| 掩码覆盖记录 / 标记位置 | 15,463 / 39,144 | 14,611 / 36,921 |

C30 与 C95 的计数来自原始联合聚类表，未重新聚类。旧记录使用 `OLD_` 加 key，新记录使用详细清单 id。按 C30 分开计算 C95 会遗漏跨家族的冲突。原池 311 个超限 C30 家族仅含旧记录，另外 23 个都有 V4 补位样本。不能仅通过删除补位批次解决旧记录累积的超额。

[修复脚本](scripts/repair_v4_quotas.py) 把两套聚类作为二分图两侧，每条记录为一条边，C30 容量 10，C95 容量 2。最小费用循环流按顺序优先保留总量、C30 覆盖、旧槽位、C95 覆盖、Tier 1。其余平局按 EC7、原模态顺序、补位来源、质量标记、分辨率及 key 确定排名。独立最大流确认当前两套配额下最多可保留 38,299 条。没有引入其他池样本。C95 覆盖减少了 1,224 簇，修复目标为约束家族冗余，不能据此判断新模型性能。

新版 `audit/index.tsv` 包含全部原记录和从零开始的新旧行号。新行号留空表示移出。移出的 1,653 条中，按回填时会触及的已满配额分类，只有 C30 的 1,563 条，只有 C95 的 77 条，两者都有的 13 条。`audit/quotas.tsv` 列出每个簇前后规模，包括最终没有保留记录的簇。

## 采样与验收

仓库的 [Stage 2 参考脚本](../v3_two_stage/scripts/train_v3_stage2_enzyme.py#L655-L673) 用模态和 EC 系数有放回抽样，2A 另用 sample_weight 乘损失，2B 只抽 Tier 1。按这段代码计算，在酶池内部，2A 最大单家族抽中概率从 0.135071% 降到 0.053670%，2B 从 0.198826% 降到 0.129940%。这些是参考分布，同学实际使用的 v4data 入口未取得。保留行的 sample_weight 完全不变。配额约束记录数，不保证训练时各族等频。

[独立读回脚本](scripts/verify_v4_quotas.py) 使用 MmapPool，按 key 比对全部 306,392 个二进制切片、元数据、原顺序与掩码索引。核对 Tier 1 发布日期、23,347 次供体引用及保护名单，截止日 2025-07-31。原版池及评测清单哈希核对通过。新版为原池的逐字节子集，沿用[原始终审](results/dataset_v4_final_audit.json)的跨集隔离证据，未重新运行 MMseqs2。未训练或切换消费端。

归档包括[配额与分布](results/quota_v1/repair.json)、[读回报告](results/quota_v1/readback.json)、[数据头](results/quota_v1/header.json)及[掩码统计](results/quota_v1/summary.json)。

## 复核方式

使用个人 rlpt 隔离环境和本次归档的脚本。NetworkX 3.6.1 用于求解，NumPy 用于打包。以下命令只预览和读取，构建新副本时才向修复脚本传入 `--output` 和一个尚不存在的目录。原始 Stage 5 打包器仍按历史版本生成原版。

```bash
cd ${ARCHIVE_ROOT}
PY=${ARCHIVE_ROOT}/envs/rlpt/bin/python
S=backups/v4_quota_20261214
sha256sum --quiet -c "$S/original.sha256"
(cd "$S/source" && sha256sum --quiet -c ../snapshot.sha256)
"$PY" -IB "$S/repair_v4_quotas.py" "$S/source"
"$PY" -IB -c 'import sys,runpy; sys.path.insert(0,"${ARCHIVE_ROOT}/projects/LigandChorus"); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' "$S/verify_v4_quotas.py" "$PWD" v23_mmap_datasets/train_enzyme_v4_pre202508_quota_v1
```
