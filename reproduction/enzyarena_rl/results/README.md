# `enzyarena_rl/results/` 编号结果台账

本目录仅保存轻量级结构化 JSON 评测汇总（不提交大模型权重与缓存 `.npz`）。

| 编号 | 文件名 | 状态 | 说明 |
| --- | --- | --- | --- |
| `R01` | [enzyarena_consensus_benchmark.json](enzyarena_consensus_benchmark.json) | 已完成 | EnzyArena 439 个同条件基准（25 篇文献 + 293 BRENDA + 121 SABIO-RK）上 20 模型与多零样本共识 + 铰链稳定性门控的 Fisher-z / Top-20% 实证对比 |
| `R02` | [v2_1_grpo_val128_summary.json](v2_1_grpo_val128_summary.json) | 已完成 | V2.1-40k 底座上的四轮 GRPO（Pilot-1 / Run 1 / Run 2 / **Run 3 RL v1.2**）在 128 未见验证酶上的同温与严格同多样性配对评测汇总 |
| `R03` | [v2_2_125k_grpo_val128_summary.json](v2_2_125k_grpo_val128_summary.json) | 阶段入库（待补最后 2 项评测） | V2.2-125k 正式底座上的 Stage-A（全量 + 严格同多样性 `±0.21 pp`）与 Stage-B Mode-B（Step-400）128 酶双口径实测汇总；待宿主 GPU 驱动重置后补齐 Stage-B Step-800 与同多样性评测 |
| `R04` | `v2_2_125k_modeb_blind_summary.json` | 密封待考 | 140 冻结测试集与 59 家族 post-2025-08 时间外推新酶盲测集一次性终验汇总（验证集锁定前严禁生成） |
