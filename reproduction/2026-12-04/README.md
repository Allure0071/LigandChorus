# 2026-12-04 补充评测与 V2.3 后训练完整归档

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

本目录包含 `2026-12-04` 完成的五项评测与 `V2.3` 后训练对照的完整复现脚本、原始 xTB 打分与偏好对数据、逐项报告 JSON 及检查点校验清单：
1. `test140` RTX 5090 同卡测速
2. `val_v3`（294 例）锁定配置序列恢复
3. `val128` 的 109 酶 ESMFold 三维回折子集
4. `V2.3` 后训练对照（`Winner-SFT`、`QM-DPO context16`、`QM-DPO context25` 修正版及分布诊断）
5. `V2.3-200k` 推理调度诊断（`Exp 0 / Exp 0b`：`8+2` 骨架优先档位与 `val_v3` 100k+ 平台排查，详见 [DECODING_SCHEDULE_ANALYSIS.md](DECODING_SCHEDULE_ANALYSIS.md)）

[顶层汇总 JSON](results.json) 中的恢复率和通过率使用 `0–1` 比例，耗时单位为毫秒；完整后训练模型权重发布于 GitHub Release [`v2.3-qmdpo-20261204`](https://github.com/Allure0071/LigandChorus/releases/tag/v2.3-qmdpo-20261204)，哈希校验见 [checkpoints.json](checkpoints.json)。

## 目录结构

- `scripts/`：完整评测、量子打分与后训练脚本
  - [bench_5090_fair_and_valv3.py](scripts/bench_5090_fair_and_valv3.py)：RTX 5090 同卡 `test140` 测速与 `val_v3` 五模态序列恢复评测
  - [run_esmfold_109_v23_ar_e18.py](scripts/run_esmfold_109_v23_ar_e18.py)：`val128` 109 酶 ESMFold 回折评测并与 `V2.2` 系列同口径合并
  - [run_q1_noise_benchmark.py](scripts/run_q1_noise_benchmark.py)：固定天然口袋簇切分、切口 `-NH3+ → -NH2` 中性化、侧链打包与 `GFN2-xTB // GFN-FF (ALPB)` 四点能底层模块
  - [sample_and_pack_v23_qmdpo_250.py](scripts/sample_and_pack_v23_qmdpo_250.py)：从 `train_enzyme_v3` 零泄漏筛选 226 个独立 `c30` 有机小分子酶并用 `V2.3-200k` 采样侧链打包
  - [score_v23_qmdpo_250_xtb.py](scripts/score_v23_qmdpo_250_xtb.py)：48 核 CPU 并行 `GFN2-xTB // GFN-FF` 相互作用能与几何质控打分
  - [train_eval_v23_posttrain_verified.py](scripts/train_eval_v23_posttrain_verified.py)：从 `V2.3-200k` 等步数训练 `Winner-SFT` 与 `QM-DPO`（`context16`）并在 `EnzBench-Dev` 上评测
  - [run_context25.py](scripts/run_context25.py)：将编码缓存配体上下文原子数修正为 `25` 后重训 `QM-DPO` 并做配对 bootstrap 统计检验
  - [eval_readonly.py](scripts/eval_readonly.py)：`val_v3` 与 `EnzBench-Dev` 晚期 12 家族分模态诊断脚本
  - [exp0_decoding_schedule_diag.py](scripts/exp0_decoding_schedule_diag.py)：固定 `V2.3-200k` 扫描 `val_v3` 七组推理调度并做 `8+2 (0.28/0.43)` 109 酶 ESMFold 对照
  - [exp0b_8p2_warm_verify.py](scripts/exp0b_8p2_warm_verify.py)：严格对齐多样性的 `8+2 (0.31/0.46, sb=-0.15)` 全套核验（`test140` 5090 测速 + `EnzBench-Dev` + 109 酶 ESMFold）
- `data/`：选样审计、原始量子打分与清洗偏好对
  - [selection_audit.json](data/selection_audit.json)：226 酶选样与 708 禁用 PDB / 375 禁用 `c30` 簇零重叠核验
  - [xtb_scores.jsonl](data/xtb_scores.jsonl)：全部 1,086 个打包构象的 `GFN2-xTB // GFN-FF` 原始能量与质控记录
  - [v23_qmdpo_cleaned_pairs.jsonl](data/v23_qmdpo_cleaned_pairs.jsonl)：筛选得到的 567 对偏好样本（覆盖 132 个酶）
- `results/`：逐项完整评测输出与训练协议
  - [fair_5090_and_valv3_report.json](results/fair_5090_and_valv3_report.json)：同卡测速与 `val_v3` 分模态/分 EC 完整报表
  - [esmfold_109_v23_ar_e18_summary.json](results/esmfold_109_v23_ar_e18_summary.json) · [esmfold_109_v23_ar_e18.per_case.jsonl](results/esmfold_109_v23_ar_e18.per_case.jsonl)：五模型（`V2.2`、`V2.3`、官方 AR、`Arm B`、`Q3 QM-DPO`）109 酶回折汇总与逐例记录
  - [v23_posttrain_enzbench_report.json](results/v23_posttrain_enzbench_report.json) · [v23_winner_sft_protocol.json](results/v23_winner_sft_protocol.json) · [v23_qm_dpo_protocol.json](results/v23_qm_dpo_protocol.json)
  - [context25_comparison.json](results/context25_comparison.json) · [qm_dpo_context25_protocol.json](results/qm_dpo_context25_protocol.json) · [diagnostic_summary.json](results/diagnostic_summary.json)
  - [exp0_val_v3_schedules.json](results/exp0_val_v3_schedules.json) · [exp0b_8p2_warm_full_report.json](results/exp0b_8p2_warm_full_report.json) · [esmfold_109_8p2_sbm15.per_case.jsonl](results/esmfold_109_8p2_sbm15.per_case.jsonl) · [esmfold_109_8p2_warm.per_case.jsonl](results/esmfold_109_8p2_warm.per_case.jsonl)：`8+2` 精密档全套实测明细
- [DECODING_SCHEDULE_ANALYSIS.md](DECODING_SCHEDULE_ANALYSIS.md)：`V2.3-200k` 双档位综合总表与 `val_v3` 100k+ 平台排查分析

## RTX 5090 同卡测速

`test140` 共 140 个结构，每结构生成 10 条序列。加速比按官方 LigandMPNN 的平均耗时除以对应模型的平均耗时计算。

| 模型 | 平均耗时 / 结构 | 中位耗时 / 结构 | 平均加速比 |
| --- | ---: | ---: | ---: |
| 官方 LigandMPNN | 663.56 ms | 575.09 ms | 1.00× |
| V2.3-200k | 40.85 ms | 35.43 ms | 16.24× |
| V2.2-125k | 40.86 ms | 35.49 ms | 16.24× |
| E18 同架构冒烟检查权重 | 16.33 ms | 15.03 ms | 40.64× |

E18 的历史准确率使用正式训练权重，同卡测速使用同架构的一步冒烟检查权重。两项数据对应不同权重。[E18 正式归档](../2026-11-27/README.md)

## val_v3 序列恢复

294 个验证结构，使用各模型已锁定的推理设置。以下均为结构级均值。

| 模型 | 口袋恢复率 | 全链恢复率 |
| --- | ---: | ---: |
| V2.3-200k | 59.03% | 56.52% |
| V2.2-125k | 58.97% | 55.54% |
| 官方 LigandMPNN | 60.07% | 55.23% |

## val128 的 109 酶回折子集

从 Plan A 的 128 个验证结构中保留目标链长度不超过 550 个氨基酸的 109 例。每模型每例回折 2 条序列，共 218 次回折。完整五模型对比见 [esmfold_109_v23_ar_e18_summary.json](results/esmfold_109_v23_ar_e18_summary.json)。

| 指标 | V2.2-125k | V2.3-200k | V2.2 + Q3 QM-DPO | 官方 LigandMPNN |
| --- | ---: | ---: | ---: | ---: |
| scTM 均值 | 0.9459 | 0.9453 | 0.9470 | 0.9498 |
| 全链 scRMSD 均值 | 2.304 Å | 2.422 Å | 2.232 Å | 2.227 Å |
| 口袋局部 RMSD 均值 / 中位数 | 1.093 / 0.701 Å | 1.124 / 0.639 Å | 1.022 / 0.700 Å | 1.129 / 0.679 Å |
| scTM ≥ 0.80 | 97.25% | 96.33% | 98.17% | 97.71% |
| 全链 scRMSD ≤ 2 Å | 69.27% | 66.51% | 70.18% | 72.48% |
| 口袋局部 RMSD ≤ 2 Å | 79.36% | 79.36% | 83.03% | 81.65% |
| 严格联合通过率 | 63.30% | 62.39% | 64.68% | 68.35% |

## V2.3 后训练对照

xTB 共记录 1,086 个任务，其中 1,036 条通过几何与能量反升质控。后训练共使用 567 对偏好样本（来自 132 个酶，均执行 284 次优化器更新），在 [EnzBench-Dev](../enzbench_dev/README.md) 上使用锁定推理设置评测：

| 模型 | 81 酶家族口袋中位 / 均值 | 81 酶家族全链均值 | 较晚发布的 12 个酶家族口袋均值 | 60 非酶口袋 7 家族宏均值 |
| --- | ---: | ---: | ---: | ---: |
| V2.3 基底 | 54.55% / 53.23% | 52.59% | 54.15% | 57.72% |
| V2.3 + Winner-SFT (`ctx=16`) | 52.50% / 53.03% | 52.96% | 53.58% | 55.20% |
| V2.3 + QM-DPO (`ctx=16`) | 53.48% / 53.18% | 52.69% | 50.04% | 56.72% |
| V2.3 + QM-DPO (`ctx=25` 修正) | 53.33% / 53.44% | 52.69% | 50.91% | 56.91% |

非酶宏均值取 7 个家族各自的结构级口袋恢复率中位数，再等权平均。将编码缓存配体原子上限修正为 `25` 后，81 酶整体口袋恢复均值升至 `53.44%`（高于基底 `+0.21 pp`，在 `≤ 2022-12-16` 的 69 酶上为 `+0.81 pp`），但在 12 个较晚发布家族上仍下降 `3.24 pp`（配对 bootstrap 95% CI `[-4.88, -1.86] pp`），非酶宏均值下降 `0.81 pp`。此处评估的是序列恢复率，后训练候选在留出数据上的物理打分与独立回折仍待进一步验证。`EnzBench-Blind` 的 65 个家族继续封存。
