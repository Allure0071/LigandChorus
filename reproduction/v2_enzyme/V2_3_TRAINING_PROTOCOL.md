# LigandChorus V2.3（200k · 60:40 · Enzyme Dataset V3 + Clean Plan A）训练设置与技术档案

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

- **立项与启动日期**：`2026-12-03`
- **训练脚本**：[`reproduction/v2_enzyme/train_v23.py`](train_v23.py)
- **模型实现**：[`ligandchorus/v2_model.py`](../../ligandchorus/v2_model.py)（**架构零改动**，与 V2.2-Formal 完全一致；冻结编码器 `0` 可训练参数 + 干净残差并行解码器 `1,165,844` 可训练参数）
- **主力机输出目录**：`${ARCHIVE_ROOT}/ligandchorus_v2_3_formal200k/`
- **主力机 `mmap` 数据目录**：`${ARCHIVE_ROOT}/v23_mmap_datasets/`（总占盘仅 `2.31 GB`）

---

## 一、核心升级点（严格控制变量：V2.2 → V2.3）

| 维度 | V2.2-Formal（基线） | **V2.3-Formal（本次锁定）** | 变更依据 |
| :--- | :--- | :--- | :--- |
| **模型架构** | 冻结官方 LigandMPNN + 4 层 Clean-Residual 解码器（`1,165,844` 参数） | **完全一致（一字未改）** | 严格控制变量评估 V3 数据与训练配比净增益 |
| **解码器初始化** | 从头随机初始化 | **从头随机初始化** | 避免继承旧 V2 单模态偏置，与 V2.2 同口径对比 |
| **通用训练池** | Plan A `50,000` | **Plan A 清洗版 `48,485`**（三模式 MMseqs2 剔除 `1,515` 条命中 `test_v3_struct + val_v3` 的同源条目，损失仅 `3.03%`） | 确保 Plan A 对 `test_v3_struct (146)` 与 `val_v3 (294)` 零泄漏 |
| **酶训练池** | Enzyme Dataset V2 时间前 `7,741`（单有机+单金属） | **Enzyme Dataset V3 全量 `31,634`**（Tier-1 `12,423` + Tier-2 `19,211`；EC 1–7 × 五大模态；已回填 `881` 条复用 V2 多链精确 `target_chain_labels`，新增 `+103,808` 监督残基） | `4.09×` 扩容并覆盖 EC 7、多配体、共价、短肽 |
| **数据加载方式** | 全量预展开 `feature_dict` 驻留内存（`80k` 约需 `~48 GiB`） | **紧凑扁平二进制 `np.memmap` + 向量化即时构特征**（`2.31 GB` 落盘，静态缓存压至 `6.0 GB`） | 适配 归档服务器 `62 GiB` 总内存红线，实测启动 RSS 仅 `~1.0–2.2 GB` |
| **总步数与配比** | `125,000` 步，`80:20`（`16:4` 槽） | **`200,000` 步，`60:40`（`12:8` 槽）**，两池均保持无放回均匀采样 | 通用 `480k` 次（`9.90` 轮）+ 酶 `320k` 次（`10.12` 轮），两池曝光完全均衡 |
| **样本分层权重** | 全部 `1.0` | **通用 `1.0` / Tier-1 `1.0` / Tier-2 `0.8`**（`(loss * sample_weight / batch_size).backward()`） | 抑制移植骨架噪声同时保留旁系底物多样性 |
| **Tier-2 配体抖动** | 无（全实验晶体） | **Tier-2 坐标 `Y` 实时高斯微扰 `σ = 0.15 Å`**（Tier-2 绕过静态缓存，每步新鲜微扰；Tier-1 与通用严格零抖动） | 防止模型过拟合 AlphaFill 移植配体的固定坐标 |
| **优化器与调度** | `AdamW(1.5e-4, wd=0.01)`，warmup `500` → Cosine `1.5e-5` | `AdamW(1.5e-4, wd=0.01)`，warmup **`1,000`** → Cosine `1.5e-5`（`grad_clip=1.0`, FP32） | 按总步数同比拉长预热与余弦衰减 |
| **验证与最终测试** | 监控 `val128`；主测 `test140` | 每 `5,000` 步并行监控 **`val_v3`（294 全模态，存 `v2_best.pt`）** 与 **`val128`（存 `v2_best_val128.pt`）**；**主测 `test140`（80 酶 8 家族 + 60 非酶 7 家族）**，`T1-Anchor 59` 家族继续密封 | 既对齐 V2.2 历史主榜，又保留 V3 全模态选权轨迹 |

---

## 二、`Plan A 50k` 同源清洗明细（三模式 MMseqs2 观测序列审计）

对 `Plan A 50,000` 解码全部 `104,845` 条观测蛋白链，按 `--cov-mode 0/1/2 -c 0.8 -e 1e-3` 审计：

- `T1-Holdout-V3`（`81` 家族 / `172` 链，`≥30%`）：命中 `681` 条；
- `T1-Modal-Post202508`（`6` 家族 / `13` 链，`≥30%`）：命中 `169` 条（多聚体伴侣链）；
- `T1-Anchor`（`59` 密封家族 / `59` 链，`≥30%`）：命中 `1` 条；
- `val_v3_novel_fam`（`94` 新家族 / `192` 链，`≥30%`）：命中 `900` 条；
- `val_v3_in_family`（`200` 族内旁系 / `386` 链，`≥95%`）：命中 `112` 条。
- **合并去重清洗总计**：剔除 **`1,515` 条（`3.03%`）** → 保留 **`48,485` 条**干净通用结构（原 Plan A 目录只读未改动）。

---

## 三、扁平二进制 `mmap` 数据规格与比特级校验

存放于 `${ARCHIVE_ROOT}/v23_mmap_datasets/`，每池包含 7 个紧凑连续 `.bin` 文件（`X.bin` `float32 [L,4,3]`、`S.bin` `int8 [L]`、`residue_mask.bin` `uint8 [L]`、`chain_labels.bin` `int16 [L]`、`loss_mask.bin` `uint8 [L]`、`Y.bin` `float32 [A,3]`、`Y_t.bin` `uint8 [A]`）+ `offsets.npy` (`int64 [N+1,2]`) + `meta.jsonl` + `header.json`（含全文件 SHA-256）：

- **`planA_general_clean_48485`**：`48,485` 条，`25,949,521` 残基，`6,090,178` 配体原子，占盘 **`1,455.3 MB`**（`31/31` 抽检 100% 比特一致）。
- **`train_enzyme_v3_31634`**：`31,634` 条，`15,983,619` 残基，`736,593` 配体原子，占盘 **`857.2 MB`**（`32/32` 抽检 100% 比特一致；已回填 `881` 条复用 V2 多链精确 `target_chain_labels`）。
- **`val_v3_resolved.jsonl`**：`294` 条 `val_v3` 验证面板（已回填全部 `89` 条复用 V2 结构的 `target_chain_labels` 与 `pocket_positions_global`）。
- **向量化构特征核验**：`vectorized_feature_dict` 对原 `ligandchorus.features.structure_to_feature_dict` 在两池共 `20/20` 条结构上逐张量 100% 比特一致；Tier-1 零抖动、Tier-2 `σ=0.15 Å` 实测标准差 `0.1538 Å`。

---

## 四、RTX 5090 冒烟核验与正式启动配置

- **5 步冒烟核验（RTX 5090 `GPU 2`，含最长残基与最大配体边界样本）**：
  - 精确 `60:40` 周期配额：`general=12, enzyme_t1=3, enzyme_t2=5`；
  - 峰值进程内存 RSS = **`2.16 GB`**，峰值显存 = **`1.65 GB`**；
  - `encoder_bitwise_unchanged = true`，双验证面板（`val_v3` + `val128`）全通。
- **正式运行脚本**：`${ARCHIVE_ROOT}/ligandchorus_v2_3_formal200k/run_v23_200k.sh`（全自动串行：`train_v23.py --resume` → `eval_v23.py calibrate` → `eval_v23.py score`）
  - **已启动进程**：归档服务器 `GPU 0`（独占空闲 RTX 5090, `CUDA_DEVICE_ORDER=PCI_BUS_ID`），`PID = 802159`（已于 step `6,000` 从拥挤的 `GPU 2` 无损迁移至 `GPU 0`，温度由 `82°C` 降至 `46°C`），日志 `${ARCHIVE_ROOT}/ligandchorus_v2_3_formal200k/train_stdout.log`；
  - **实测启动状态**：`ready` 阶段加载全部 `48,485` 通用 + `31,634` V3 酶 + `294` `val_v3` + `128` `val128` 仅占 **`1.33 GB` RSS**；Step 5,000 首次验证 `val_v3` 中位口袋恢复率 **`50.00%`**（Oracle LOO `50.00%`）、`val128` **`47.89%`**；静态 LRU 缓存上限锁死 `6.0 GB`（稳态 RSS `~10.5–11.4 GB`，归档服务器 剩余可用内存 `~32 GiB`）；
  - 每 `2,000` 步原子写 `resume.pt` 支持断点无损续训；
  - 保存 `v2_step50000.pt`、`v2_step100000.pt`、`v2_step150000.pt`、`v2_step200000.pt`、`v2_best.pt`（`val_v3`）、`v2_best_val128.pt`（`val128`）与 `v2_last.pt`；
  - 完训后自动衔接 [`eval_v23.py`](eval_v23.py) 执行 `val128` 精细温度校准（`base_6x6 → expanded → fine_tier + 3-seed`）与 **`test140`（80 酶 8 家族 + 60 非酶 7 家族）** 正式打榜。
