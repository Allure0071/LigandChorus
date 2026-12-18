# 常规结构预训练 → 酶序列适配

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

**正式结果。** 酶组口袋恢复率中位数，方案一从 50.00% 提高到 61.94%，E18 从 50.58% 提高到 62.25%。这些成绩来自全局第 101,000 步，即 100,000 步常规预训练之后再做 1,000 步酶适配。完整训练运行到 125,000 步。第 100,000 步的两个模型各有独立权重文件；该阶段没有单独对正式测试集评分。

[实验报告](REPORT.md) · [报告 PDF](REPORT.pdf) · [140 结构逐项结果](results/scores.json) · [与各自单阶段基线的差值](results/matched_two_stage_results.json) · [训练日志](results/train.jsonl)

## 模型文件

在 [GitHub Release：two-stage-100k-20261129](https://github.com/Allure0071/LigandChorus/releases/tag/two-stage-100k-20261129) 下载原始 PyTorch 文件。文件名中的 `quota` 表示方案一五轮配额，`legacy` 表示 E18 原采样器。两者均使用固定骨架和配体上下文。所有文件的大小和 SHA-256 见 [检查点清单](checkpoints.json)。

| 用途 | 方案一 | E18 |
|---|---|---|
| 通用阶段末步，100,000 步 | `quota_stage1_last.pt` | `legacy_stage1_last.pt` |
| 140 结构正式测试权重，全局 101,000 步 | `quota_best.pt` | `legacy_best.pt` |
| 酶适配末步，全局 125,000 步 | `quota_stage2_last.pt` | `legacy_stage2_last.pt` |

以上六个文件均为完整模型 state dict，可以用 `ligandchorus.model.build_model(device)` 构建后严格加载。另附 `stage1_transfer.pt` 与 `resume.pt`，分别保存全局第 100,000／125,000 步的两份解码头、优化器及随机数状态，供训练入口恢复。两阶段参数量和网络结构一致。

本实验使用两份独立初始化的解码头、两套独立优化器，在相同结构抽样顺序下比较方案一（五阶段掩码）与 E18（连续掩码）。两者共享冻结的官方 LigandMPNN 结构编码表示。源坐标分片只读，第一阶段清单记录原路径、行号或分片索引。

| | 常规预训练 | 酶适配 |
|---|---:|---:|
| 组装体数 | 50,000 | 5,044 |
| 每个模型独立优化步数 | 100,000 | 25,000 |
| 每步独立组装体数 | 4 | 4 |
| 监督位置 | 所有具有天然标签的有效掩码位置 | 指定目标酶链的有效掩码位置 |
| 选权与调温 | 使用末步权重直接进入下一阶段 | 每 1,000 步按 128 个验证簇的口袋恢复率中位数选权，之后独立校准区域温度 |

第一阶段预期平均抽到每个组装体 8 次；第二阶段约 19.8 次。随机均匀抽样下，实际次数随记录而变。两阶段沿用 AdamW、学习率 0.0001、权重衰减 0.01、梯度裁剪 1.0 和 FP32。切换阶段时继承权重、优化器动量和随机数状态。每 1,000 步原子保存可续训检查点，阶段一末步额外保存两份权重及完整交接检查点。

仓库附有[冻结的 50,000 条训练记录指针](split/stage1_manifest.jsonl)及[独立筛查核验](split/independent_verification.json)。重新训练需要在实验服务器上访问[结构分片、酶数据及评测资产](../2026-11-27/assets.json)。训练代码来自原始运行提交 `c0cc989`；主分支版本将五轮掩码损失和冻结编码器的推理模式放在实验入口内，保持原 E18 复现版本的核心文件哈希。

```bash
SPLIT=reproduction/two_stage/split
# OUT 指向自己的新输出目录
python -B -u reproduction/two_stage/train.py --split "$SPLIT" --out "$OUT"
python -B -u reproduction/plan1_formal/run.py calibrate --out "$OUT"
python -B -u reproduction/plan1_formal/run.py score --out "$OUT"
```

只重放正式评分时，在空的个人输出目录中放入 `quota_best.pt`、`legacy_best.pt` 和 [temperature_lock.json](results/temperature_lock.json)，调用最后一条命令即可。实际输入清单构建与启动脚本保存在 [archive](archive/) 中，保留了原实验的服务器路径。

复核归档结果可在仓库根目录运行 `python reproduction/two_stage/verify.py`；若已下载 Release 附件，加上 `--weights 下载目录` 可逐文件核对 SHA-256。

正式训练中断后使用 `--resume` 从最近的提交边界继续。正式测试仍使用酶组 80 个结构、通用组 60 个结构；所有校准参数和两个最佳检查点固定后才调用评分入口。输出中的 `quota` 对应经过两阶段训练的方案一，`legacy` 对应经过两阶段训练的 E18。配对比较对照分别是此前只用酶数据训练的方案一配额版本和同学新版 E18。
