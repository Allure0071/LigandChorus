# Base 模型正式评测（V4.1 冻结面板）

日期：2026-12-19。输出归档标识 `base_eval_v41_20261219/`。只读项目存储与基线权重，不读取 Blind-65。

## 口径

- **内部 6 个基模**：V4.2 Base、V4.1 Base、V4 Pure Base、V4 LightPin Base、V3.1 Base、V3 Base。先用 `calibrate_base_models.py` 在 `V4.1-val.1` 343 条上以 3+1 BF16、10 条/结构校准（历史目标口袋 15.10%、全链 20.00%），再各用自己的预设跑正式面板。
- **四个外部对照**：Official LigandMPNN、Official ProteinMPNN、LASErMPNN、ADFLIP。不调温；沿用历史原生设置（T=0.10，LASEr 0.1A split，ADFLIP fixed dt=0.125），只生成原生 Unlocked 条件，不从测试标签取固定残基。
- General-93 与 Non-enzyme-60 V4.1：10 条生成/结构；Non-enzyme-60 主口径是 24 个目标链序列簇的族等权平均，并同时保存 60 条原样本均值。
- RoadA-WT74：每条酶 K=2 生成 × 每条 Protenix 5 条轨迹；Protenix-Mini-ISM v0.5.0，seed 101、zeroMSA/zero-template、bf16、torch kernels。每条酶对每个候选取 ranking_score 最高的轨迹后再在候选中平均。子集为历史可折 Dev-81 的 62 条 + Rare-12 的 12 条；WT74 是 WT 可折子集，不是全部生成序列都通过。
- 双裁判扩展（Eval v4.0，见 [../../docs/EVALUATION_PROTOCOL.md](../../docs/EVALUATION_PROTOCOL.md)）：`eval_road_a_simplefold2.py` 与 `eval_clean64_simplefold2.py` 接入 `SimpleFold2-850M`（`--msa-mode single --offload-plm --num-samples 1`）作为第二异构 3D 裁判，支持 WT 覆盖审计、同序列复折（RoadA `K=2`、Clean-64 `K=4`）及两裁判独立 20,000 次配对 Bootstrap 对比。完整 12 模型双裁判结果归档见 [results/dual_referee_v4_0/README.md](results/dual_referee_v4_0/README.md)。
- Clean-64 Eval v3.2：64 独立族（Dev24 + CatInpaint40），内部基模跑 Locked/Unlocked；外部对照只有原生 Unlocked。每族 4 条生成 × 每候选 5 条 Protenix 轨迹。Equal5 为 64 个族通过率的未加权平均；质量核查 aligned=63 / mismatch=1 / incomplete=0。

## 入口与顺序

1. `calibrate_base_models.py`：内部基模各自调温，输出 `calibration/{model}.json` 与 `presets.json`。
2. `eval_base_sequences.py`：General-93 与 Non-enzyme-60 序列指标。
3. `eval_base_road_a.py`：RoadA-WT74；`--prepare-only` 只检查 74 个认证 WT 输入和原生坐标长度。
4. `eval_base_clean64.py`：Clean-64。只读复用队友的 `eval_batch_clean64.py`；为遵守个人目录/过程边界，Protenix 由本项目直接子进程启动（不改队友代码），chunk=64，避免占满 CPU 内存。
5. 外部对照：`eval_official_baselines_v41.py`（Official LigandMPNN / ProteinMPNN）、外部适配副本 `eval_external_baselines_v41.py`（LASErMPNN / ADFLIP）、`eval_external_clean64.py`（把外部 Clean-64 原生 Unlocked 序列映射到同一族/轨迹后处理）。
6. `summarize_base_eval.py`：汇总内部与外部到 `results/eval_summary.json`、`eval_summary.md`。

`run_other_bases_queue.sh` 是内部历史基模 CPU/GPU 串行队列的留档；外部四条队列在远端输出目录的 `external_baselines/run_*.sh`。全部只占物理 GPU 2（唯一观察到空闲的 5090）；未操作他人工序或文件。

## 产物

- `results/eval_summary.json`、`results/eval_summary.md`：最终 10 行汇总（6 内部 + 4 外部），含逐组指标/校准搜索记录。
- 远端 `calibration/*.json`（含每次候选的 per-row 指标）、`sequences_general93/`、`sequences_nonenzyme60/`、`road_a_wt74/`、`clean64/scored_64/`、`external_baselines/`、`external_clean64/scored_64/`。
- `docs/V4_2_EXPERIMENT.md` 的记录表与代码/权重 SHA。

## 关键结果（详见 results/eval_summary.md）

V4.2 Base 正式结果：General-93 口袋/全链 57.41% / 55.41%；Non-enzyme-60 族均值 50.87%（全样本 51.03%）；RoadA-WT74 scTM 0.9256 / scRMSD 1.974 / ligC 7.252 / physStrict 50.68%；Clean-64 Locked/Unlocked Equal5 49.69% / 50.62%。同口径 V4.1 Base 为 General-93 57.67/55.28、Non-enzyme-60 49.60、WT74 scTM 0.9252、Clean-64 50.55/49.61。V4.2 仅在 Non-enzyme-60 族均值上明显高于 V4.1 Base，其余面板多数差异在约1pp内，RoadA scTM基本持平；不应据此宣称全面优于历史基模。

外部原生对照：Official LigandMPNN Clean-64 Unlocked Equal5 53.67%（最高）；Official ProteinMPNN 37.73%；LASErMPNN 47.50%；ADFLIP 46.02%。更多维度见汇总表。

## 注意

- 外部对照是原生 Unlocked，缺 Locked 行，不与内部 Locked 混比。
- 外部模型不共享内部温度校准；与内部基模并排时标为外部对照，不作调温后性能因果比较。
- RoadA ligC 对含多链/孤立离子的配体质心较敏感；主判据同时报告 scTM、pocket-global 与 physStrict。Rare-12 配体质子化、糖连接以可用输入为准。
- Blind-65 始终封存；旧的 V4.1-M5 旧面板数字与本轮新面板不可直接混用。
