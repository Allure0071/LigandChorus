# V4.2-M5.1 Post-Training (P0/P1-Hardened)

[← LigandChorus 首页](../../README.md) · [文档与归档](../../docs/README.md)

本目录实现 `V4.2 Base` 的首轮干净后训练管线 **M5.1**，基于冻结的 **V4.1 Dataset** 严格隔离划分与双分支经典 M5 配方，并修复本地代码审查与实机预检中识别的 P0/P1 缺陷。

## 实机资格漏斗与构建统计（Enzyme V4.1 Train Tier-1）

全部 `14,826` 条 Tier-1 训练记录（`5,411` 个 C30 簇）均通过 `MmapPool` 完整读取（修复了 `5,552` 条 `T1_` 缺失独立 `.npz` 的断口）：

- **严格 Evo 资格上限**（`res <= 2.5 Å`、`80 <= L <= 450`、完整掩码、有限坐标、标准 20 AA、`<= 2025-07-31`）：**`2,064` 个独立 C30 簇**（`1,362` `T1_` + `702` `NEWT1_`，`2,064 % 8 = 0`；模态分布：`organic_small_mol` 1,223、`catalytic_metal` 243、`multi_ligand` 242、`short_peptide` 197、`covalent` 159）。
- **严格 Pack/QM 资格上限**（叠加模态配体原子数、已知元素、金属存在、`6 <= pkt_7.5A <= 22`）：**`1,076` 个独立 C30 簇**（`777` `T1_` + `299` `NEWT1_`，作为 `2,064` 进化池的严格子集）。
- **历史缓存复用**：`507` 个已验证有限值的 4 裁判缓存条目直接复用（覆盖 `2,064` 中的 `24.6%`），其余条目完成双卡分片预计算（`2,064/2,064` 通过校验）。
- **QM 偏好对构建**：`1,076` → `999` 酶成功打包（`4,839` 口袋任务，`0.28/0.38` 8+2）→ `--workers 36`（72 线程）`GFN2-ALPB + OrbMol`：`4,531` `relax_ok`、`4,777` `alpb_ok`、`4,257` `qc_pass`（`87.97%`）→ **`3,244` 条严格 Pareto 对 / `726` 个独立 PDB & C30**（保留率 `93.11%`，中位 `dG_gain = 16.21 kcal/mol`）。

## 正式运行与评测归档（2026-12-20）

- 汇总报告：[`results/eval_summary.md`](results/eval_summary.md) · 结构化数据：[`results/eval_summary.json`](results/eval_summary.json)。
- 选定权重：`main_2064/best.pt`（`step_0800.pt`，SHA-256 `ada519dddeb5c7c5a9c80f3ab7e4477751dc41c91d7638000b43addaf97d4689`，校准温度 `0.26 / 0.30`，`probe_kl = 0.000710`）。
- 关键结果（vs `V4.2 Base` 同校准温度，20,000 次配对 Bootstrap）：`RoadA-WT74` 严格通过 `50.68% → 54.73%`（`81/148`，5 项 3D 指标 95% CI 显著改善）；`General-93` 口袋 `57.26%`（`−0.15 pp`）；`Non-enzyme-60` 24 簇口袋 **`51.22%`**（`+0.35 pp`）；`Clean-64` Locked `clash_free` `71.48% → 76.95%`（`+5.47 pp`），Unlocked `Equal5` `50.62% → 51.25%`（`+0.63 pp`）。`Blind-65` 全程封存。

## 关键修复

- **强制白名单与零泄漏校验**：全部 Evo/QM 记录来自 `train_indices.npy`（37,956 条），与 `V4.1-val.1` 零 key/C95 重叠、与 `novel_family` 零 C30 重叠、与四大公开面板零 PDB 重叠；`Blind-65` 全程封存不读。
- **禁止静默降级**：强制加载在线四裁判（`ProSST-2048` + `ESM3-1.4B`）；缺缓存或字段直接报错终止。
- **严格口袋 DPO**：`pocket_only=true` 下若有效口袋差异为空则直接返回 `None`，严禁退回全链差异。
- **统一 Pareto 与构对门槛**：缺失 `dG_gain`、`winner_dG`、`pocket_dth_sum`、`pocket_dvg` 或非有限值一律拒绝；统一采用 `4.0 <= dG_gain <= 120.0`、`winner_dG <= -5.0`、`pocket_dth_sum >= -1.5`、`pocket_dvg >= -0.25`，要求 `relax_ok=True`。
- **等权无放回抽样**：Evo 采用 `EpochDeck` 全池无放回洗牌；QM 采用 `ClusterPairDeck` 按 PDB/C30 等权无放回洗牌并在组内轮换偏好对。
- **算法登记与漂移监测**：显式标注当前 GRPO 为单步组相对策略梯度近似（`old_logprobs` 未传，前向 ratio=1）；在每次验证点评估独立固定掩码 20 类分布 `KL(ref || policy)` 探针。
- **完整日志与可恢复检查点**：独立留存推理权重（`step_XXXX.pt` / `best.pt` / `last.pt`）与完整恢复状态（`resume_state.pt`），输出 `protocol.json`、`train_history.jsonl`、`validation_history.csv`、`checkpoint_index.json` 与 `sampling_trace.jsonl`。

## 文件说明

- [`../../configs/v4_2_m5_1.json`](../../configs/v4_2_m5_1.json)：冻结配置与验证护栏。
- [`m5_1_core.py`](m5_1_core.py)：严格 Pareto、严格口袋 DPO、无放回分层抽样器、调度校验、选权护栏。
- [`data_prep.py`](data_prep.py)：基于 `MmapPool` 构建 `evo_pool` / `qm_pool`、双卡分片预计算 4 裁判缓存并校验。
- [`build_qm_pairs.py`](build_qm_pairs.py)：基于 `V4.2 Base` 的 On-Policy 采样打包、`GFN2-ALPB + OrbMol` 打分与 Pareto 构对（支持 `--workers 36`、严格按当前任务指纹续算）。
- [`train_m5_1.py`](train_m5_1.py)：M5.1 联合训练、固定探针 KL、完整 `V4.1-val.1` 验证与断点续训。
