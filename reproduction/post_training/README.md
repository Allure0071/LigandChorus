# LigandChorus 后训练评测归档

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

本页汇总截至 2026-12-04 已公开的 GRPO 和 QM-DPO 对照。各组数字按各自的基底、评测集和指标解读。

| 后训练 | 基底与评测集 | 已公开的记录 |
| --- | --- | --- |
| GRPO | V2.2-125k，`val128` | Stage-A 和 Stage-B 的匹配多样性对照，以及独立结构回折结果。R1/R2 审计和 D05 回放修复在专题分支。[实验结果索引](../enzyarena_rl/results/README.md) · [D05 修复提交](https://github.com/Allure0071/LigandChorus/tree/51ab0df44c4f5e38138e9015c56f4f6543b89629) |
| QM-DPO | V2.2-125k，Q3 的 `test140` 对照 | V2.2 基底、GRPO Stage-B、Winner-SFT、QM-DPO 的对照，连同 Q0–Q3 审计和 R3/R4 回折汇总。[V2.2 审计归档](https://github.com/Allure0071/LigandChorus/tree/dad09d84b5199b03840cddfca6d0fca18777508c/reports/round_v22_to_qmdpo_20261203) |
| QM-DPO | V2.3-200k，`EnzBench-Dev` | V2.3 基底、Winner-SFT 和 QM-DPO（`ctx=16` 与 `ctx=25` 修正版）的训练脚本、xTB 原始打分、567 对偏好样本、评测结果与权重发布。[12 月 4 日完整归档](../2026-12-04/README.md#v23-后训练对照) · [训练脚本](../2026-12-04/scripts/) · [偏好对数据](../2026-12-04/data/) · [权重与校验](../2026-12-04/checkpoints.json) |
| EvoRL + OrbQM-DPO + 7 架构融合 | V2.3-200k，`EnzBench-Dev` + `val_v3` + `109`-enz ESMFold + True-Holo `Boltz-2` | 新一代 4 裁判在线 Mode-B 进化 RL、全五模态 `OrbMol + ALPB` 量子 DPO（850 对 / 796 Pareto 门控对）与 7 种融合架构（`M1–M7`）的完整脚本、Eval v2.0 配对 Bootstrap 95% CI 与校验清单，主力推荐 **`M5 (Pareto-Spatial Co-Train)`**。[12 月 5 日完整报告](../2026-12-05/README.md) · [训练与评测脚本](../2026-12-05/scripts/) · [偏好对数据](../2026-12-05/data/) · [权重清单](../2026-12-05/checkpoints.json) |
| **`V3-Stage2-M5 (On-Policy / Off-Policy)`** | V3 Stage 2 (50k)，`EnzBench-Dev` + `val_v3` + `109`-enz ESMFold + True-Holo `Boltz-2` | 基于完整 `V3 Stage 2 (50k)` 现采 788 条 on-policy 五模态 `OrbMol + ALPB` Pareto 偏好对 + 600 酶 4-Judge Online Mode-B 进化 RL；109 酶 Apo ESMFold 显著提升（`scTM 0.9489*`、`scRMSD 2.202 Å*` 胜官方 AR、`Strict 65.60%` 并行第一）、5 大跨目标全正、`val_v3 61.56%`、`NonEnz-60 57.35%` 胜 AR。[12 月 6 日完整报告](../2026-12-06/README.md) · [训练与评测脚本](../2026-12-06/scripts/) · [On-Policy 偏好对](../2026-12-06/data/) · [权重清单](../2026-12-06/checkpoints.json) |

## GRPO 的 KL 审计口径

`kl_k3` 是基于单步掩码条件预测和已采样位置的估计值。在概率比未触及截断时，若采样分布与用于估计的策略分布一致，且条件状态与温度相同，按策略概率取期望可得到该条件分布的 KL。多轮生成轨迹的 KL 需要单独衡量。

## 主要结果

- **V2.2 GRPO** 在匹配序列多样性的 `val128` 对照里，Stage-A 和 Stage-B 的计算稳定性通过率分别比基底高约 8.0 和 5.0 个百分点。[实测报告](../enzyarena_rl/docs/03_V2_2_125k_GRPO_StageA与ModeB实测报告.md)
- **V2.2 QM-DPO** 在 Q3 的 80 酶子集上，口袋恢复率中位数从 65.75% 升到 68.04%，家族宏均值从 63.34% 降到 62.97%。[Q3 对照结果](https://github.com/Allure0071/LigandChorus/blob/dad09d84b5199b03840cddfca6d0fca18777508c/reports/round_v22_to_qmdpo_20261203/raw_json/Q3/q3_4arm_controlled_report.json)
- **V2.3 QM-DPO** 在 `EnzBench-Dev` 的 81 个酶家族上，相对 V2.3 基底，全链恢复率均值从 52.59% 升到 52.69%，口袋恢复率均值从 53.23% 降到 53.18%。较晚发布的 12 个酶家族的口袋恢复率均值从 54.15% 降到 50.04%。[阶段评测](../2026-12-04/README.md#v23-后训练对照)

以上是计算评测。酶活性需要实验验证，`EnzBench-Blind` 的 65 个时间留出家族在这次归档中仍处于封存状态。
