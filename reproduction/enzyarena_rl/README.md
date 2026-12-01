# EnzyArena 实证驱动的酶活性 GRPO 强化学习模块

本目录在 `cloud` 分支实现了面向 **LigandChorus（兼容 V1 冻结编码器与 V2.1 虚拟 Cβ 边更新解码器）** 的多信号酶活性强化学习模块，以 **EnzyArena**（Zeng et al., bioRxiv `10.64898/2026.03.29.715152` / *JCIM* 2026）439 个同实验条件基准的实证结论为依据，替代 CatIF-RL 的纯监督动力学奖励。

- **V2.1 GRPO 阶段实验报告与问题复盘（Pilot-1 / Run 1 / Run 2 + 同多样性公平对照）**：[REPORT_V2_1_GRPO.md](REPORT_V2_1_GRPO.md)
- **128 未见验证酶四轮实测汇总 JSON**：[results/v2_1_grpo_val128_summary.json](results/v2_1_grpo_val128_summary.json)

---

## 一、为什么替换 CatIF-RL 的纯动力学奖励（439 数据集实测对照）

直接基于 [zishuozeng/EnzyArena](https://github.com/zishuozeng/EnzyArena) 原始评测表（25 个独立文献突变集 + 293 个 BRENDA + 121 个 SABIO-RK），运行 `benchmark_enzyarena.py` 实测各组合策略（统一按**“分越高 = 催化活性越高”**物理同向对齐；完整 JSON 见 [results/enzyarena_consensus_benchmark.json](results/enzyarena_consensus_benchmark.json)）：

| 奖励/排序策略 | 独立 25 突变集<br>Fisher-z（正集数 / Top20% 精确率） | BRENDA 293<br>Fisher-z（Top20%） | SABIO-RK 121<br>Fisher-z（Top20%） |
|---|---|---|---|
| CatIF-RL 动力学集成 (`UniKP + CataPro + DLKcat`) | `+0.1878` (`15/25`, `0.474`) | `+0.1329` (`0.529`) | `+0.2579` (`0.572`) |
| 零样本双核 (`ESM-1v + SaProt`) | `+0.4416` (`16/25`, `0.546`) | `+0.2876` (`0.601`) | `+0.3099` (`0.667`) |
| 零样本全 5 共识 (`ESM-1v + VESPA + GEMME + SaProt + ProSST`) | `+0.4407` (`18/25`, **`0.630`**) | `+0.2920` (`0.626`) | `+0.3502` (`0.654`) |
| **本方案核心 (`ESM-1v + SaProt` + 铰链 `ThermoMPNN`)** | **`+0.4465`** (`16/25`, `0.546`) | **`+0.2884`** (`0.601`) | **`+0.3102`** (`0.661`) |
| **本方案全量 (`ESM-1v + SaProt + GEMME` + 铰链 `ThermoMPNN`)** | **`+0.4451`** (`18/25`, `0.510`) | **`+0.2961`** (**`0.638`**) | **`+0.3455`** (**`0.692`**) |

关键实证结论：
1. CatIF-RL 的动力学三件套在独立突变集上 `Top-20%` 精确率仅 `0.474`（弱于随机 `0.50`）；
2. **多零样本共识 + 铰链稳定性门控（Hinge `ThermoMPNN`）** 在全部三个拆分上均一致提升 Fisher-z（独立 25 集 `+0.4465` 约为 CatIF-RL 的 **2.38 倍**）；
3. 结合 LigandChorus 的 **3D 骨架 + 底物配体条件生成能力** 与 **v2 酶集（8,487 独立 PDB，含 2,583 条 M-CSA 催化位点）**，形成“配体几何底座 + 零样本功能共识 + 催化位点留存 + 稳定性底线门控”四信号闭环。

---

## 二、模块架构

- [`ligandchorus/rl_rewards.py`](../../ligandchorus/rl_rewards.py)
  - `ConsensusRankAggregator`：组内百分位秩共识聚合，消除不同模型尺度差异；
  - `StabilityGate`：铰链式稳定性底线门控（达标即截断为 `1.0`，避免无界刷稳定性导致活性-稳定性权衡失衡）；
  - `CatalyticSiteReward`：M-CSA 催化残基留存率 + 活性口袋/金属配位残基（`H/C/D/E`）保留打分；
  - `structure_conditional_logp`：基于冻结参考 LigandChorus 模型的配体条件结构似然打分；
  - `ESMZeroShotScorer`：惰性加载的 `ESM-1v / ESM-2 / SaProt` WT-marginal 零样本打分适配器；
  - `CompositeEnzymeReward`：输出总奖励与逐项拆解字典（`RewardBundle`），支持训练奖励与独立验收指标解耦。
- [`ligandchorus/grpo.py`](../../ligandchorus/grpo.py)
  - 面向并行掩码解码器的 **GRPO（Group Relative Policy Optimization）**；
  - 采用严格非负的 **Schulman k3 KL 估计**（$\exp(\log\pi_{\text{ref}} - \log\pi_\theta) - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1 \ge 0$），修复 CatIF-RL 的 clipped MSE KL 近似缺陷；
  - 支持对 M-CSA 催化位点施加更高 KL 保护（`catalytic_kl_mult`）、可选锁定催化基序（`lock_catalytic_positions`）与监督锚定损失（`sft_anchor_weight`）；
  - 统一适配 V1（`StructAwareFlowModel`）与 V2（`LigandChorusV2`）编码/解码接口。
- [`reproduction/enzyarena_rl/benchmark_enzyarena.py`](benchmark_enzyarena.py)：复现 20 模型与共识奖励组合在 EnzyArena 上的 Fisher-z / Top-20% 精确率评估。
- [`reproduction/enzyarena_rl/train_grpo.py`](train_grpo.py)：直接对接 `reproduction/enzyme_dataset_v2/loader.py`（8,487 酶训练集）的端到端 GRPO 训练与 `--smoke` 验证入口。
- [`reproduction/enzyarena_rl/tests/test_grpo_and_rewards.py`](tests/test_grpo_and_rewards.py)：奖励组件、k3 KL 数学不变量与真实 `LigandChorus` 前反向梯度流单元测试。

---

## 三、运行与测试命令

### 1. 单元测试（本地或服务器均可在数秒内完成）
```bash
python -m unittest discover -s reproduction/enzyarena_rl/tests -v
```

### 2. 复现 EnzyArena 439 数据集共识基准
```bash
python reproduction/enzyarena_rl/benchmark_enzyarena.py \
  --papers-csv /path/to/Benchmarking_multiple_models_from_papers.csv \
  --brenda-csv /path/to/Benchmarking_multiple_models_from_brenda.csv \
  --sabio-csv /path/to/Benchmarking_multiple_models_from_sabio-rk.csv \
  --output reproduction/enzyarena_rl/results/enzyarena_consensus_benchmark.json
```

### 3. Mode-A 预计算 WT-marginal 查表缓存（零显存占用）
```bash
python reproduction/enzyarena_rl/precompute_wt_marginals.py \
  --dataset-v2 /data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --max-release-date 2025-07-31 \
  --models esm1v,saprot \
  --out-dir /data_raid/lyzhao/rl_cache/wt_marginals \
  --fp16
```

### 4. 在 Enzyme Dataset V2 上运行 GRPO 冒烟检验 / 正式微调（自动识别 V1 / V2.1 权重）
```bash
# 4 步快速冒烟检验（自动识别 V2.1 架构并启用 3+1 骨架优先采样）
python reproduction/enzyarena_rl/train_grpo.py \
  --dataset-v2 /data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --max-release-date 2025-07-31 \
  --init-weights /data_raid/yxhuang/ligandchorus_v2_20261130/v2_1_pilot40k/v2_best.pt \
  --out /data_raid/lyzhao/enzyarena_grpo_v2_smoke \
  --device cpu --smoke

# 接入 Mode-A 预计算缓存进行正式 V2.1 GRPO 微调（单卡零显存冲突）
python reproduction/enzyarena_rl/train_grpo.py \
  --dataset-v2 /data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --max-release-date 2025-07-31 \
  --init-weights /data_raid/yxhuang/ligandchorus_v2_20261130/v2_1_pilot40k/v2_best.pt \
  --wt-marginal-cache /data_raid/lyzhao/rl_cache/wt_marginals \
  --out /data_raid/lyzhao/enzyarena_grpo_v2_run1 \
  --steps 2000 --group-size 8 --kl-beta 0.04 --sft-anchor 0.1
```
