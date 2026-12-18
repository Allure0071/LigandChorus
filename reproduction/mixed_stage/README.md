# 单阶段 80/20 混合训练（方案 A）与 140 结构正式复测

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

**核心结果。** 在与两阶段基线完全一致的数据池（50,000 通用 + 5,044 酶）、总步数（125,000 步）和样本暴露总量（400,000 通用 + 100,000 酶）下，单阶段 80/20 混合训练彻底消除了两阶段酶适配后半程的过拟合掉点（验证集从两阶段末步 41% 稳步保持在 52%–54%）。在 140 结构冻结复测面板上，**单阶段混合 E18（`legacy_calibrated`）全面胜出**：

- **酶组（80 结构）**：口袋恢复率中位数达到 **62.99%**（较两阶段 E18 **+0.74 pp**，配对均值 **+1.03 pp**；距官方 LigandMPNN 68.47% 缩小至 **5.48 pp**），整链恢复率 **51.57%**（较两阶段 +0.31 pp）；
- **通用非酶组（60 结构）**：口袋恢复率 **57.22%**（较两阶段 E18 **+1.62 pp**），整链恢复率 **48.87%**（距官方 LigandMPNN 49.41% 仅差 **0.54 pp**）；
- **解码器正面对比**：单阶段混合下 E18 较方案一酶口袋高 **+2.99 pp**（62.99% vs 60.00%）、非酶口袋高 **+1.01 pp**、非酶整链高 **+1.48 pp**，且 GPU 采样速度快 **4.5 倍**（`7.62 ms` vs `34.03 ms` / 结构）。

[完整实验报告](REPORT.md) · [140 结构逐项成绩](results/scores.json) · [配对差值汇总](results/paired_comparison.json) · [温度锁定与校准](results/temperature_lock.json) · [验证曲线](results/validation_curve.json) · [服务器资产清单](assets.json)

---

## 正式成绩速览（140 结构冻结面板，组中位数）

| 测试组 | 模型 | 选权 / 温度 | 整链恢复率 | 口袋恢复率 | 整链多样性 | 口袋多样性 |
|---|---|---|---:|---:|---:|---:|
| 酶 (80) | **混合 · E18 (`legacy_calibrated`)** | 120k / `0.18/0.24` | **51.57%** | **62.99%** | 22.31% | 14.95% |
| 酶 (80) | 混合 · 方案一 (`quota_calibrated`) | 125k / `0.18/0.29` | **51.57%** | 60.00% | 21.66% | 14.41% |
| 酶 (80) | *归档两阶段 · E18* | *101k / `0.18/0.29`* | *51.26%* | *62.25%* | *21.33%* | *13.84%* |
| 酶 (80) | *归档两阶段 · 方案一* | *101k / `0.12/0.36`* | *49.50%* | *61.94%* | *22.90%* | *13.00%* |
| 酶 (80) | *官方 LigandMPNN (`T=0.10`)* | *官方权重* | ***55.14%*** | ***68.47%*** | *20.40%* | *13.98%* |
| 通用非酶 (60) | **混合 · E18 (`legacy_calibrated`)** | 120k / `0.18/0.24` | **48.87%** | **57.22%** | 24.96% | 12.75% |
| 通用非酶 (60) | 混合 · 方案一 (`quota_calibrated`) | 125k / `0.18/0.29` | 47.39% | 56.21% | 23.95% | 14.86% |
| 通用非酶 (60) | *归档两阶段 · E18* | *101k / `0.18/0.29`* | *47.80%* | *55.60%* | *23.70%* | *15.51%* |
| 通用非酶 (60) | *归档两阶段 · 方案一* | *101k / `0.12/0.36`* | *46.54%* | *57.22%* | *25.62%* | *14.66%* |
| 通用非酶 (60) | *官方 LigandMPNN (`T=0.10`)* | *官方权重* | ***49.41%*** | ***61.88%*** | *24.21%* | *16.74%* |

---

## 服务器资产与复现入口

大体积权重文件（14 份 `.pt` 检查点，每份 13.6 MB）及底层坐标分片保存在实验服务器上，完整路径与 SHA-256 见 [assets.json](assets.json)：

- **冻结方案 A 数据集目录**：`${WORK_ROOT}/ligandchorus_planA_dataset_20261129`（构造脚本与校验报告已归档于 [dataset/](dataset/)）
- **底层坐标分片（只读）**：`${WORK_ROOT}/ligandmpnn_formal_abc/data`
- **正式训练产物与权重目录**：`${WORK_ROOT}/ligandchorus_mixed_20261129/formal`
- **原始运行代码基点**：基于 `origin/cloud@4bc27d4` 的本地分支提交 `ac52401b`（`${WORK_ROOT}/ligandchorus_mixed_20261129/repo`）；启动脚本归档于 [archive/run_formal.sh](archive/run_formal.sh)。

### 离线结果校验（无需 GPU）
```bash
python reproduction/mixed_stage/verify.py
# 若在服务器上，可加上 --weights 逐文件核验全部 14 份 .pt 权重 SHA-256：
python reproduction/mixed_stage/verify.py --weights ${WORK_ROOT}/ligandchorus_mixed_20261129/formal
```

### 完整复现命令（RTX 4090 D，PyTorch 2.5.1+cu121，FP32）
```bash
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATASET=${WORK_ROOT}/ligandchorus_planA_dataset_20261129
# OUT 指向个人新输出目录
python -B -u reproduction/mixed_stage/train.py --dataset "$DATASET" --out "$OUT" \
  --steps 125000 --validate-every 5000 --checkpoint-every 1000 --milestones 25000,50000,75000,100000,125000
python -B -u reproduction/mixed_stage/eval.py calibrate --dataset "$DATASET" --out "$OUT"
python -B -u reproduction/mixed_stage/eval.py score --dataset "$DATASET" --out "$OUT"
```
