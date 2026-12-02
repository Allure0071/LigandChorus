# EnzyArena 实证驱动的酶活性 GRPO 强化学习模块

本目录在 `cloud` 分支实现了面向 **LigandChorus（兼容 V1 冻结编码器、V2.1 与即将合入的 V2.2 干净残差解码器）** 的多信号酶活性强化学习模块，以 **EnzyArena**（Zeng et al., bioRxiv `10.64898/2026.03.29.715152` / *JCIM* 2026）439 个同实验条件基准为依据，替代 CatIF-RL 的纯监督动力学奖励。

---

## 一、目录结构与编号索引

> Python 可执行脚本保留标准无数字前缀模块名，确保 `reproduction.enzyarena_rl.*` 导入链与复现命令完全稳定；流程与文档按编号统一索引。

```text
reproduction/enzyarena_rl/
├── README.md                                        # [00] 模块总入口与五步运行流程
├── docs/                                            # [D] 编号文档目录
│   ├── 01_V2_1_GRPO_实验报告与问题复盘.md            # [D01] V2.1-40k 四轮实测与 RL v1.2 突破
│   ├── 02_V2_2衔接与ModeB正式强化学习方案.md         # [D02] V2.2-125k 衔接清单与 Mode-B 方案
│   └── 03_V2_2_125k_GRPO_StageA与ModeB实测报告.md   # [D03] V2.2-125k Stage-A + Stage-B Mode-B 实测
├── benchmark_enzyarena.py                           # [Stage 01] 复现 EnzyArena 439 集共识基准
├── precompute_wt_marginals.py                       # [Stage 02] 预计算 Mode-A [L, 20] 三评委缓存
├── train_grpo.py                                    # [Stage 03] 混合残基+序列级 GRPO 训练入口
├── eval_rl_vs_base.py                               # [Stage 04] 128 未见酶双口径配对评测
├── results/                                         # [R] 结构化评测结果台账
│   ├── README.md                                    #      编号台账 (R01-R04)
│   ├── enzyarena_consensus_benchmark.json           # [R01] EnzyArena 439 集基准数据
│   ├── v2_1_grpo_val128_summary.json                # [R02] V2.1 四轮 128 酶评测汇总 (含 RL v1.2)
│   └── v2_2_125k_grpo_val128_summary.json           # [R03] V2.2-125k Stage-A & Mode-B 评测汇总
└── tests/                                           # [T] 数学不变量与梯度流单元测试
    └── test_grpo_and_rewards.py                     # [T01] 11 项核心单测 (本地/服务器 <4s)
```

核心库文件位于仓库主包：
- [`ligandchorus/rl_rewards.py`](../../ligandchorus/rl_rewards.py)：`ConsensusRankAggregator`、`StabilityGate`、`CatalyticSiteReward`、`structure_conditional_logp`、`ESMZeroShotScorer`、`WTMarginalCache`、`CompositeEnzymeReward`。
- [`ligandchorus/grpo.py`](../../ligandchorus/grpo.py)：`GRPOConfig`、`prepare_policy_for_grpo`、`draw_group_candidates`、混合残基+序列优势 `grpo_loss_for_group` 与严格非负 Schulman `k3 KL`。

---

## 二、核心实证结论摘要

### 1. EnzyArena 439 数据集共识基准（`R01`）
基于 [zishuozeng/EnzyArena](https://github.com/zishuozeng/EnzyArena) 原始评测表统一按**分越高 = 催化活性越高**对齐：

| 奖励/排序策略 | 独立 25 突变集 Fisher-z（正集数 / Top20%） | BRENDA 293 Fisher-z（Top20%） | SABIO-RK 121 Fisher-z（Top20%） |
|---|---:|---:|---:|
| CatIF-RL 动力学集成 (`UniKP + CataPro + DLKcat`) | `+0.1878` (`15/25`, `0.474`) | `+0.1329` (`0.529`) | `+0.2579` (`0.572`) |
| 零样本双核 (`ESM-1v + SaProt`) | `+0.4416` (`16/25`, `0.546`) | `+0.2876` (`0.601`) | `+0.3099` (`0.667`) |
| **本方案核心 (`ESM-1v + SaProt` + 铰链 `ThermoMPNN`)** | **`+0.4465`** (`16/25`, `0.546`) | **`+0.2884`** (`0.601`) | **`+0.3102`** (`0.661`) |
| **本方案全量 (`ESM-1v + SaProt + GEMME` + 铰链 `ThermoMPNN`)** | **`+0.4451`** (`18/25`, `0.510`) | **`+0.2961`** (`0.638`) | **`+0.3455`** (`0.692`) |

### 2. V2.1-40k 底座上的 RL v1.2 实测突破（`D01` / `R02`）
在 128 个完全未见验证酶上，**RL v1.2**（`zs=0.88 / stab=0.12`, `stab_cap=0.20`, `token_adv=0.80`, `floor=-0.10`, `kl_beta=0.08`）实现固定温度与严格同多样性（`±0.24 pp`）双口径三评委全胜：
- **同温 (`0.22 / 0.29`)**：`ESM-1v +0.0515/res`（`75.0%` 胜率）、`SaProt +0.0465/res`（`78.9%` 胜率）、`ThermoMPNN +0.0115 kcal/mol/res`（`91.4%` 胜率，通过率 `+10.8 pp` 至 `72.8%`）、整链恢复率 `51.05%`。
- **严格同多样性 (`0.26 / 0.36`, 偏差 `±0.24 pp`)**：`ESM-1v +0.0237/res`（`64.8%`）、`SaProt +0.0182/res`（`64.1%`）、`ThermoMPNN +0.0074 kcal/mol/res`（`82.0%`，通过率 `+6.8 pp` 至 `68.8%`）。

下一步对接同学 **V2.2-125k 正式底座** 并升级 **Mode-B 非线性整序打分 + 独立三维重折叠验收**，完整实施细则见 [`docs/02_V2_2衔接与ModeB正式强化学习方案.md`](docs/02_V2_2衔接与ModeB正式强化学习方案.md)。

---

## 三、标准五步运行流程

### `[Stage 00]` 单元测试（本地或服务器 <4 秒）
```bash
python -m unittest discover -s reproduction/enzyarena_rl/tests -v
```

### `[Stage 01]` 复现 EnzyArena 439 集共识基准
```bash
python reproduction/enzyarena_rl/benchmark_enzyarena.py \
  --papers-csv /path/to/Benchmarking_multiple_models_from_papers.csv \
  --brenda-csv /path/to/Benchmarking_multiple_models_from_brenda.csv \
  --sabio-csv /path/to/Benchmarking_multiple_models_from_sabio-rk.csv \
  --output reproduction/enzyarena_rl/results/enzyarena_consensus_benchmark.json
```

### `[Stage 02]` 预计算 7,741 酶 Mode-A 查表缓存（GPU 1 约 22 分钟，训练期 0 显存）
```bash
python reproduction/enzyarena_rl/precompute_wt_marginals.py \
  --dataset-v2 /data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --max-release-date 2025-07-31 \
  --models esm1v,saprot,thermompnn \
  --out-dir /data_raid/lyzhao/rl_cache/wt_marginals \
  --fp16
```

### `[Stage 03]` 混合残基+序列级 GRPO 训练（RL v1.2 推荐配方）
```bash
python reproduction/enzyarena_rl/train_grpo.py \
  --dataset-v2 /data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --max-release-date 2025-07-31 \
  --init-weights /path/to/supervised_base.pt \
  --wt-marginal-cache /data_raid/lyzhao/rl_cache/wt_marginals \
  --out /data_raid/lyzhao/enzyarena_grpo_run \
  --steps 1600 --group-size 12 --grad-accum 8 \
  --token-adv-weight 0.80 --zs-token-weight 0.88 --stab-token-weight 0.12 --stab-token-cap 0.20 \
  --stability-floor -0.10 --stability-scale 0.08 \
  --kl-beta 0.08 --lr 1.5e-5 --cosine-lr --sft-anchor 0.0 --seed 2027
```

### `[Stage 04]` 128 未见酶双口径（同温 + 严格同多样性）配对评测
```bash
python reproduction/enzyarena_rl/eval_rl_vs_base.py \
  --base-weights /path/to/supervised_base.pt \
  --rl-weights /data_raid/lyzhao/enzyarena_grpo_run/grpo_last.pt \
  --wt-marginal-cache /data_raid/lyzhao/rl_cache/wt_marginals \
  --inside-temp 0.22 --outside-temp 0.29 \
  --out /data_raid/lyzhao/enzyarena_grpo_run/val128_fixed_vs_base.json
```
