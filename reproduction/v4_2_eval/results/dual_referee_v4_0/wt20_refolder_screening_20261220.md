# 三维复折新选手 20 酶零 MSA 全原子（True-Holo）海选报告

> **测试日期**：2026-12-20 | **硬件**：RTX 5090（32 GiB） | **基准集**：与 2026-12-07 完全相同的 20 个五模态分层野生型（WT）酶（每模态 4 个：`catalytic_metal` / `covalent` / `multi_ligand` / `organic_small_mol` / `short_peptide`；`Blind-65` 保持封存未触碰）
> **配套结构化数据**：[wt20_refolder_screening_20261220.json](wt20_refolder_screening_20261220.json)

---

## 1. 核心结论

1. **`SimpleFold2-850M` 是本次海选最大赢家，直接具备作为“第二独立 3D 复折裁判”的资格**：在严格零 MSA、零模板、全原子（True-Holo）条件下，`20/20` 全解析无缺配体原子，取得全场最高 **`median scTM = 0.9852`**、最高 **`pktG <= 2.0 Å = 16/20`**、最高 **`PhysHoloPass = 10/20`**，并在其他所有模型全军覆没（`0/4`）的 **`multi_ligand`** 模态上拿到 **`4/4` `pktG <= 2.0 Å`、`2/4` `PhysHoloPass`、`mean scTM = 0.9814`**。其架构为**纯 Flow-Matching Transformer（无 Pairformer / 无三角注意力）**，语言模型为 **`ESMC-6B + Profluent E1-600M`**，与 `V4.2-M5.1` RL 训练裁判（`ESM-2 3B` + `ESM3-sm-open-v1 1.4B`）完全不同源。
2. **`ESMFold2-Experimental-Fast-Cutoff2025` 可作高速低显存备选（速度领先 2.6×）**：`20/20` 全解析无缺配体原子，均酶仅 **`9.73s`**、峰值显存仅 **`16.45 GiB`**，取得 `mean scTM = 0.8899`、`median scTM = 0.9714`、`TM >= 0.80 = 15/20`、`PhysHoloPass = 6/20`、`HoloPass(ipTM>=0.70) = 8/20`；短肽模态 `mean scTM = 0.9132`，但在长链共价酶（`8acw` `L=407`、`8ezh` `L=416`）上掉分。
3. **两套新晋 0% pLM 架构均确认零 MSA 坍塌（`0/20`）**：即使采用 `2025-06-30` 数据截止版本，**`OpenFold3 / OpenBind-0`**（`mean scTM = 0.2933`, `0/20`）与 **`Protenix-Base 20250630 v1.0.0`**（`mean scTM = 0.2660`, `0/20`）仍无法在单序列条件下折叠 WT 酶；加上 12 月 7 日的 `Chai-1 (zero-ESM)`（`0/20`）与 `Protenix-Base v1.0.0`（`0/20`），已由 **5 次独立运行**确认“零 MSA + 零 pLM 坍塌”是纯 Pairformer 架构的固有瓶颈，不能靠更新训练截止日期解决。
4. **推荐裁判组合（用于后续 `V4.2 Base` vs `V4.2-M5.1` 双模型复折复核）**：保留 **`Protenix-Mini-ISM`**（高速常规主裁，`s=1` `6.26 s/酶` / `s=5` `6.45 s/酶`）并引入 **`SimpleFold2-850M`** 作为第二独立全原子裁判（异构架构 + 异构 pLM，与 `Protenix-Mini-ISM s=1` 在 `TM>=0.80` 上 17/17 完全一致，在 `PhysHoloPass` 上并集达 `11/20` 且补齐 `multi_ligand` 短板）。若预算受限需要低显存快速筛查，可补充 `ESMFold2-Experimental-Fast-Cutoff2025`（`9.73 s/酶`, `16.45 GiB`）。

---

## 2. 10 方案 20 酶零 MSA 全原子总榜

统一口径：`PhysHoloPass` = `scTM >= 0.80` 且 `pkt_global_RMSD <= 2.0 Å` 且 `lig_centroid_err <= 3.0 Å`；`HoloPass (ipTM>=0.7)` = `scTM >= 0.80` 且 `pkt_local_RMSD <= 2.0 Å` 且 `ipTM >= 0.70`。本次 4 组新选手全部 `n_ok=20/20`、`n_missing_ligand_atoms=0`。

| 模型 | 批次 | pLM / 与 M5.1 RL 裁判重叠 | `mean scTM` | `median scTM` | `TM >= 0.80` | `pktG <= 2.0 Å` | `ligC <= 3.0 Å` | **`PhysHoloPass`** | `HoloPass (ipTM>=0.7)` | 均酶耗时 | 峰值显存 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SimpleFold2-850M`** | 本次 | `ESMC-6B + E1-600M`（低，无 ESM-2 / ESM3） | `0.9154` | **`0.9852`** | `17/20` | **`16/20`** | **`10/20`** | **`10/20`** | `0/20`\* | `25.66s` (`513.29s`) | `28.10 GiB` |
| `ESMFold2-Experimental-Fast-Cutoff2025` | 本次 | `ESMC-6B`（低，无 ESM-2 / ESM3） | `0.8899` | `0.9714` | `15/20` | `13/20` | `7/20` | `6/20` | `8/20` | **`9.73s`** (`194.6s`) | **`16.45 GiB`** |
| `OpenFold3 / OpenBind-0` | 本次 | 无（0% pLM） | `0.2933` | `0.2353` | `0/20` | `0/20` | `0/20` | `0/20` | `0/20` | `12.56s` (`251.23s`) | — |
| `Protenix-Base 20250630 v1.0.0` | 本次 | 无（0% pLM） | `0.2660` | `0.1872` | `0/20` | `0/20` | `0/20` | `0/20` | `0/20` | `17.40s` (`348.0s`) | — |
| *`Protenix-Mini-ISM (s=5 top-1)`* | Dec 7 | `ISM 3B`（低–中，结构微调版 ESM-2 3B） | **`0.9217`** | `0.9723` | **`18/20`** | `14/20` | `9/20`† | `8/20` | **`10/20`** | `6.45s` (`129.0s`) | — |
| *`Protenix-Mini-ISM (s=1)`* | Dec 7 | `ISM 3B`（低–中，结构微调版 ESM-2 3B） | `0.9143` | `0.9773` | `17/20` | `14/20` | **`10/20`** | `9/20` | `9/20` | **`6.26s`** | — |
| *`Chai-1 (+ESM-2 3B, s=1)`* | Dec 7 | 冻结 `ESM-2 3B`（高，与 VespaG v2 同源） | `0.9189` | `0.9779` | `17/20` | `13/20` | `9/20` | `8/20` | `5/20` | `21.58s` | — |
| *`Boltz-2 (rec=3, diff=1)`* | Dec 7 | 无（0% pLM） | `0.4883` | `0.3372` | `5/20` | `4/20` | `1/20` | `1/20` | `4/20` | `~6.3s`‡ | — |
| *`Protenix-Base v1.0.0`* | Dec 7 | 无（0% pLM） | `0.2956` | `0.2329` | `0/20` | `0/20` | `0/20` | `0/20` | `0/20` | `17.71s` | — |
| *`Chai-1 (zero-ESM)`* | Dec 7 | 无（0% pLM） | `0.2732` | `0.2185` | `0/20` | `0/20` | `0/20` | `0/20` | `0/20` | `13.01s` | — |

\* `SimpleFold2-850M` 本次未启用置信度头（`--confidence` 需额外权重），故 `HoloPass (ipTM>=0.7)` 记为 `0/20`；正式评价应以纯物理几何指标 **`PhysHoloPass`** 为主。
† `Protenix-Mini-ISM (s=5)` 的 `oracle5` 下 `ligC <= 3.0 Å` 为 `10/20`；上表为 `ranking_score` top-1。
‡ `Boltz-2` 的 WT20 子集未单独记录总耗时，`~6.3s` 引自 Dec 7 全量 81 酶实测均值（`509.0s / 81`）。

---

## 3. 五模态分层表现

单元格格式：**`TM>=0.80 / pktG<=2.0Å / ligC<=3.0Å / PhysHoloPass`**（`mean scTM`），每模态 `n=4`。

| 模态 | `SimpleFold2-850M` | `ESMFold2-Exp-Fast` | `Protenix-Mini-ISM (s=1)` | `Chai-1 (+ESM-2 3B)` | `Boltz-2` | `OpenFold3 / OpenBind-0` | `Protenix-Base 20250630` |
|---|---|---|---|---|---|---|---|
| `catalytic_metal` | `3 / 2 / 2 / 2` (`0.8891`) | `3 / 2 / 2 / 2` (`0.8553`) | `3 / 2 / 2 / 2` (`0.8067`) | `3 / 2 / 2 / 2` (`0.8666`) | `1 / 0 / 0 / 0` (`0.5657`) | `0 / 0 / 0 / 0` (`0.4675`) | `0 / 0 / 0 / 0` (`0.4052`) |
| `covalent` | `3 / 3 / 1 / 1` (`0.9162`) | `2 / 2 / 0 / 0` (`0.7877`) | `3 / 3 / 1 / 1` (`0.9371`) | **`3 / 3 / 2 / 2`** (`0.9383`) | `1 / 1 / 0 / 0` (`0.5239`) | `0 / 0 / 0 / 0` (`0.2457`) | `0 / 0 / 0 / 0` (`0.2295`) |
| **`multi_ligand`** | **`4 / 4 / 2 / 2` (`0.9814`)** | `3 / 2 / 1 / 0` (`0.9163`) | `4 / 2 / 1 / 0` (`0.9131`) | `4 / 1 / 1 / 0` (`0.8934`) | `1 / 1 / 0 / 0` (`0.4704`) | `0 / 0 / 0 / 0` (`0.2356`) | `0 / 0 / 0 / 0` (`0.1856`) |
| `organic_small_mol` | **`4 / 4 / 4 / 4` (`0.9899`)** | `4 / 4 / 3 / 3` (`0.9768`) | **`4 / 4 / 4 / 4`** (`0.9793`) | `4 / 4 / 3 / 3` (`0.9878`) | `1 / 1 / 0 / 0` (`0.4648`) | `0 / 0 / 0 / 0` (`0.3611`) | `0 / 0 / 0 / 0` (`0.3139`) |
| `short_peptide` | `3 / 3 / 1 / 1` (`0.8003`) | `3 / 3 / 1 / 1` (`0.9132`) | **`3 / 3 / 2 / 2`** (`0.9351`) | `3 / 3 / 1 / 1` (`0.9085`) | `1 / 1 / 1 / 1` (`0.4165`) | `0 / 0 / 0 / 0` (`0.1565`) | `0 / 0 / 0 / 0` (`0.1958`) |

关键个体差异：
- **`SimpleFold2-850M` 独有 `PhysHoloPass` 突破**：`3wwc`（`multi_ligand`, `L=335`, `scTM=0.9872`, `pktG=0.600 Å`, `ligC=2.154 Å`）与 `4m7t`（`multi_ligand`, `L=246`, `scTM=0.9747`, `pktG=1.693 Å`, `ligC=0.613 Å`）；短板是 `3e0m`（`short_peptide`, `L=312`, `scTM=0.2471`）。
- **`ESMFold2-Experimental-Fast-Cutoff2025`**：短肽折叠稳定（`3/4`, `mean scTM = 0.9132`），共价长酶 `8acw`（`L=407`, `scTM=0.5401`）与 `8ezh`（`L=416`, `scTM=0.6216`）主链未折稳。

---

## 4. 互补性与独立性审计

### 4.1 逐酶互补矩阵（20 酶）

| 配对 | `TM>=0.80` 交集 / 并集 | 仅 A 达标 | 仅 B 达标 | `PhysHoloPass` 交集 / 并集 | 仅 A 达标 | 仅 B 达标 |
|---|---:|---|---|---:|---|---|
| `SimpleFold2-850M` vs `Protenix-Mini-ISM (s=1)` | `17 / 17` | — | — | **`8 / 11`** | `3wwc`, `4m7t` | `3gze` |
| `SimpleFold2-850M` vs `Protenix-Mini-ISM (s=5)` | `17 / 18` | — | `3e0m` | `7 / 11` | `3wwc`, `4m7t`, `5cxl` | `3gze` |
| `SimpleFold2-850M` vs `Chai-1 (+ESM-2 3B)` | `17 / 17` | — | — | **`7 / 11`** | `2xom`, `3wwc`, `4m7t` | `7byt` |
| `ESMFold2-Exp-Fast` vs `Protenix-Mini-ISM (s=1)` | `15 / 17` | — | `3wwc`, `8ezh` | `6 / 9` | — | `2xom`, `3gze`, `8ezh` |
| `SimpleFold2-850M` vs `ESMFold2-Exp-Fast` | `15 / 17` | `3wwc`, `8ezh` | — | `6 / 10` | `2xom`, `3wwc`, `4m7t`, `8ezh` | — |

### 4.2 与 `V4.2-M5.1` 强化学习裁判的独立性

`V4.2-M5.1` 训练期包含两位 ESM 家族裁判：`VespaG v2`（冻结 **`ESM-2 3B`**，进化奖励权重 `0.35` + QM Pareto `pocket_dvg >= -0.25`）与 `ESM3-open`（**`ESM3-sm-open-v1 1.4B`**，进化奖励权重 `0.15`）。四组新选手的独立性核对如下：

- **`SimpleFold2-850M`（最优平衡）**：融合 `ESMC-6B` 与 `Profluent E1-600M`，解码器为纯 Flow-Matching Transformer，**完全不含 `ESM-2 3B`、`ESM3` 或 Pairformer**，兼具高 Holo 几何精度与强异构性。
- **`ESMFold2-Experimental-Fast-Cutoff2025`（可用高速备选）**：仅使用 `ESMC-6B` + 24L Experimental Trunk，不含 `ESM-2 3B` 或 `ESM3`。
- **`OpenFold3 / OpenBind-0` & `Protenix-Base 20250630`**：0% pLM 完全独立，但零 MSA 下覆盖率 `0/20`，不适合作为常规设计复折裁判。
- *对比旧方案*：`Chai-1 (+ESM-2 3B)` 与 `VespaG v2` **直接共享冻结 `ESM-2 3B`**，作为 M5.1 复折裁判的独立性弱于 `SimpleFold2-850M`。

---

## 5. 权重可达性与工程记录

- **`protenix-v2.pt`**：官方权重端点对公共下载返回 `HTTP 403 Forbidden`（闭源受限权重），故本轮评测了公开最新升级版 **`protenix_base_20250630_v1.0.0`**（`368M`，`2025-06-30` 截止）。
- **`ESMFold2.1-Fast-Cutoff2025`（26.14 GB 内嵌版）**：镜像站 `hf-xet` 在拉取约 `4.53 GB` 后被自适应限速至 `20–23 KB/s`（`concurrency=1`，预计 >10 天）。改用官方未内嵌单序列版 **`biohub/ESMFold2-Experimental-Fast-Cutoff2025`**（`0.72 GB`，`disable_msa_features=true`，`Cutoff2025`）+ `biohub/ESMFold2/ccd.pkl`（`398 MiB`），经 4 路并发非 xet HTTP 下载并通过 SHA-256 校验，复用本地已有的 `bf16 ESMC-6B` 稳定运行。
- **推理资源实测（RTX 5090 32 GiB）**：
  - `SimpleFold2-850M`（`--msa-mode single --offload-plm --num-samples 1`）：总耗时 `513.29s`（`25.66 s/酶`），峰值显存 **`28.10 GiB`**（无 OOM）。
  - `ESMFold2-Experimental-Fast-Cutoff2025`（`bf16`）：加载 `4.3s`，总推理 `194.6s`（`9.73 s/酶`），峰值显存 **`16.45 GiB`**（无 OOM）。
  - `OpenFold3 / OpenBind-0`：总推理 `251.23s`（`12.56 s/酶`），零 MSA dummy-MSA 提示逐酶核验通过。
  - `Protenix-Base 20250630 v1.0.0`：`CLI` 总耗时 `348.0s`（`17.40 s/酶`）。

---

## 6. 下一步建议

1. **升级双异构 True-Holo 复折裁判**：在后续 `V4.2 Base` vs `V4.2-M5.1`（及 `baseline_800`）三维复折对照中，采用 **`Protenix-Mini-ISM`** + **`SimpleFold2-850M`** 双裁判组合（`Pairformer + ISM 3B` vs `Flow-Matching Transformer + ESMC-6B/E1-600M`），统一以 **`PhysHoloPass`**、`pkt_global_RMSD`、`lig_centroid_err` 与 `scTM` 作为核心对比指标；若时间允许，可补充 `ESMFold2-Experimental-Fast-Cutoff2025` 验证 `ipTM` 方向一致性。
2. **先做小样本“抗 Goodhart”抽查（可选）**：若要正式替代 `Chai-1 (+ESM-2 3B)`，可在 Dec 7 的 `val_v3` 112 条设计序列与 10 酶 `PocketBroken` 负对照上快速跑一遍 `SimpleFold2-850M`（约 1 小时内），确认其口袋敏感度与 `Protenix-Mini-ISM` 一致且无异常偏好。
3. **`Blind-65` 继续保持封存**，待双裁判口径与对比协议最终锁定后再统一解封终审。
