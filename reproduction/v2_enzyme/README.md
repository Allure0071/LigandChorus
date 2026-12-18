# LigandChorus V2 / V2.1 / V2.2 Enzyme-Aware Architecture

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

本目录包含 **LigandChorus V2 / V2.1 / V2.2** 的训练脚本、校准与评测工具、冒烟测试以及各轮完整实验诊断报告。

- 核心模型实现：[ligandchorus/v2_model.py](../../ligandchorus/v2_model.py)
- **V2-Pilot (40k) 结果复盘与 V2.1 改造详解**：[PILOT_DIAGNOSIS.md](PILOT_DIAGNOSIS.md) · [pilot_40k_results/](pilot_40k_results/)
- **V2.1-Pilot (40k, Enzyme Dataset V2) 实测结果、深度诊断与 V2.2 修复方案**：[V2_1_PILOT_DIAGNOSIS.md](V2_1_PILOT_DIAGNOSIS.md) · [v2_1_pilot40k_results/](v2_1_pilot40k_results/)
- **V2.2-Pilot (40k, 干净残差底座) 实测突破与 125k 立项报告**：[V2_2_PILOT_DIAGNOSIS.md](V2_2_PILOT_DIAGNOSIS.md) · [v2_2_pilot40k_results/](v2_2_pilot40k_results/)
- **V2.2-Formal (125k, 正式锁定基座) 完整训练、精细校准与 140 基准报告**：[V2_2_FORMAL_125K_REPORT.md](V2_2_FORMAL_125K_REPORT.md) · [v2_2_formal125k_results/](v2_2_formal125k_results/)
- **V2.3-Formal (200k, 60:40, Enzyme Dataset V3 + Clean Plan A mmap) 完整训练、校准与 140 基准报告**：[V2_3_FORMAL_200K_REPORT.md](V2_3_FORMAL_200K_REPORT.md) · [V2_3_TRAINING_PROTOCOL.md](V2_3_TRAINING_PROTOCOL.md) · [v2_3_formal200k_results/](v2_3_formal200k_results/) · [train_v23.py](train_v23.py) · [eval_v23.py](eval_v23.py)

## 快速运行命令（服务器 GPU 0）

### 1. V2.1 + Enzyme Dataset V2（7,741 严格时间前清洗酶集）冒烟与断点验证
```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -B -u reproduction/v2_enzyme/test_v2_smoke.py
```

### 2. V2.1 正式混合训练（50k Plan A 通用 + 7,741 时间前 V2 酶集，80/20 配比）
```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -B -u reproduction/v2_enzyme/train.py \
  --dataset ${WORK_ROOT}/ligandchorus_planA_dataset_20261129 \
  --enzyme-dataset-v2 ${LEGACY_ROOT}/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --v2-max-release-date 2025-07-31 \
  --out ${WORK_ROOT}/ligandchorus_v2_20261130/v2_1_formal \
  --steps 125000 \
  --validate-every 5000 \
  --milestones 40000,75000,100000,125000
```

### 3. 128 酶验证集温度校准与 140 冻结测试集评测
```bash
python -B -u reproduction/v2_enzyme/eval.py calibrate --out ${WORK_ROOT}/ligandchorus_v2_20261130/v2_1_formal
python -B -u reproduction/v2_enzyme/eval.py score     --out ${WORK_ROOT}/ligandchorus_v2_20261130/v2_1_formal
```

### 4. 定稿后一次性盲测 59 家族时间外推酶集（严格在模型锁定后执行）
```bash
python -B -u reproduction/v2_enzyme/eval.py score-temporal --out ${WORK_ROOT}/ligandchorus_v2_20261130/v2_1_formal
```
