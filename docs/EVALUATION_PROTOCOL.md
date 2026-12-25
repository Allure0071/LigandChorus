# LigandChorus 评测标准与双裁判验证规范（Eval v4.0）

**Current / 当前规范** · [Docs / 文档目录](README.md) · [数据集划分](../reproduction/dataset_v4_1/README.md) · [模型版本对照](MODEL_VERSIONS.md)

[← LigandChorus 首页](../README.md) · [中文首页](../README_CN.md) · [V4.2 评测入口](../reproduction/v4_2_eval/README.md)

本文件为 **LigandChorus 唯一现行权威评测标准（Eval v4.0，2026-12-21 锁定）**。现行口径统一基于冻结的 **V4.1 Dataset** 面板，并将 3D 全息（True-Holo）复折从单裁判升级为 **`Protenix-Mini-ISM v0.5.0` + `SimpleFold2-850M` 异构双裁判**。所有历史阶段分数（`Dev-141`、`val128`、`val_v3`、`test140`、`ESMFold` Apo）仅作归档溯源，不得与 Eval v4.0 混表比较。

---

## 一、硬性门禁（Gate-0 & 公平性）

任何权重或解码预设进入正式对比表前，必须满足以下硬约束：

1. **编码器比特级冻结**：`verify_encoder_frozen(model, reference)` 返回 `True`（`model.ligandmpnn` 全张量 `torch.equal` 官方 `ctx=25` LigandMPNN 编码器）。
2. **零泄漏与时间边界**：全部训练与后训练样本来自 `V4.1` 训练索引（`max_release_date <= 2025-07-31`），与验证/公开测试面板零 key/C95 重叠、与 `novel_family` 零 C30 重叠、与公开测试面板零 PDB 重叠。
3. **盲测集严格密封**：**`Blind-65`**（59 个 `>= 2025-08` 时间盲测家族 + 6 个新增模态家族）在全部开发、调温、选权与后训练中禁止读取，仅在全方案定稿后一次性启封。
4. **同口径温度校准与外部对照标注**：内部模型须先在 **`V4.1-val.1`（343 条）** 上以 `3+1` BF16、10 条/结构校准 `(T_in, T_out)`（目标口袋多样性 `15.10%`、全链多样性 `20.00%`）。外部对照（Official LigandMPNN / ProteinMPNN / LASErMPNN / ADFLIP）保持原生参数且仅报 Unlocked，不与内部 Locked 混比，也不作调温后因果比较。
5. **同精度计时**：速度对比必须在同一张 GPU、同一精度（默认 BF16）下测量。历史上 FP32 与 BF16 跨精度比值不得作为同精度架构加速比引用。

---

## 二、现行冻结测试面板（V4.1 Dataset）

完整清单与核验指纹见 [reproduction/dataset_v4_1/README.md](../reproduction/dataset_v4_1/README.md#panels)。

| 面板 | 规模 | 组成与评测用途 | 分母与注意事项 |
|---|---:|---|---|
| **`V4.1-val.1`** | 343 | 新增 Tier-1（族内 186 + 新家族 157） | 仅用于温度校准、后训练验证与选权 |
| **`General-93`** | 93 | Road A 来源池（`Dev-81` + `Rare-12`） | 序列恢复率与多样性主面板（10 条/结构） |
| **`RoadA-WT74`** | 74 | `Protenix-Mini-ISM` WT 可折子集（`Dev-81` 中 62 + `Rare-12` 中 12） | 每酶 `K=2` 生成；须保留原始分母并说明是 WT 可折子集，非全部 93 条 |
| **`WT_SF2` / `WT_both`** | 79 / 74 | `SimpleFold2-850M` WT 可折集合（`WT_SF2` 占 `General-93` 84.9%）与交集（`WT_both = WT74 ∩ WT_SF2`，`ptx_only = []`）；`Clean-64` 下 `WT_SF2 = 63/64`（仅 `cat_3ke6` 未折出） | 双裁判配对对比同时汇报 `common_all` 与 `wt_both`（注明 `n_both / n_all`） |
| **`Clean-64`** | 64 | Eval v3.2 独立族（`CatInpaint 40` + `Dev 24`） | Locked/Unlocked 双跑；`Equal5` 为主，与 `General-93` 共享 **24 个 PDB**；标注 1 例错配 `dev_4m7t`（另报对齐 63 族） |
| **`Non-enzyme-60 V4.1`** | 60 | 非酶回归（24 个目标链序列簇） | **主口径为 24 簇宏平均**，同时留存 60 条原样本均值 |
| **`Blind-65`** | 65 | 59 个时间盲测家族 + 6 个新增模态家族 | **永久封存**，未到终审严禁读取 |

**已退役旧面板 / 旧工具**：`Dev-141`（整体退役）、`val128`、`val_v3`、`test140`、Apo-only `ESMFold`。历史数据留存于 [reproduction/LEGACY_BENCHMARK_ARCHIVE.md](../reproduction/LEGACY_BENCHMARK_ARCHIVE.md) 与 [reproduction/enzbench_dev/README.md](../reproduction/enzbench_dev/README.md)。

---

## 三、3D 全息复折双裁判规范（Eval v4.0 核心）

单序列逆折叠评估强制**零 MSA、零模板、True-Holo（蛋白 + 真实配体/金属/短肽）**。为消除与 `M5.1` 强化学习裁判（`VespaG v2` 冻结 `ESM-2 3B`、`ESM3-sm-open-v1 1.4B`）的同源表示耦合，Eval v4.0 启用**结构架构与语言模型双异构**的双裁判组合：

### 3.1 裁判席位与去留（2026-12-20 20 酶五模态零 MSA 海选锁定）

| 折叠器 | Eval v4.0 定位 | 核心架构与 pLM | 与 M5.1 RL 裁判重叠 | 20 酶 WT 零 MSA 实测（`n=20`，无缺配体） | 标准推理配置 |
|---|---|---|---|---|---|
| **`Protenix-Mini-ISM v0.5.0`** | **第一主裁判（高速常规）** | Pairformer + 5 步 ODE 全原子扩散；`ISM 3B` | 低–中（同起源于 ESM-2 3B，经结构微调） | `s=1`: `scTM=0.9143`, `med=0.9773`, `Phys=9/20`, `6.26s`<br>`s=5`: `scTM=0.9217`, `med=0.9723`, `Phys=8/20`, `6.45s` | `-s 101 -e 5 -d bf16 --use_msa false --use_template false --trimul_kernel torch --triatt_kernel torch --use_default_params true` |
| **`SimpleFold2-850M`** | **第二主裁判（异构交叉核验）** | 纯 Flow-Matching Transformer（无 Pairformer / 三角注意力）；`ESMC-6B + E1-600M` | **低（无 ESM-2 3B、无 ESM3）** | **`med=0.9852`**, **`pktG<=2Å=16/20`**, **`Phys=10/20`**, `multi_ligand` 唯一通过 **`2/4`**, `25.66s`, `28.10 GiB` | `--msa-mode single --offload-plm --num-samples 1 --seeds 42`（`HF_HUB_OFFLINE=1`） |
| `ESMFold2-Experimental-Fast-Cutoff2025` | 可选高速备选 | 24L Experimental Trunk + 扩散；`ESMC-6B` | 低（无 ESM-2 3B、无 ESM3） | `scTM=0.8899`, `med=0.9714`, `Phys=6/20`, `9.73s`, `16.45 GiB` | 仅低显存快速筛查或辅助复核 `ipTM` 时启用 |
| `Boltz-2`（0% pLM） | 终审 0%-ESM 防身位 | Pairformer + 扩散；无 pLM | **0%** | WT20: `TM>=0.80=5/20`, `Phys=1/20`（Dev-81: `12/81`） | 日常不跑；仅用于 RFD3 *de novo* 终审或定版 0%-ESM 锚点 |
| `Chai-1 (+ESM-2 3B)` | 常规划掉（仅审稿人备用） | Pairformer + 100 步扩散；冻结 `ESM-2 3B` | **高（共享冻结 ESM-2 3B）** | `scTM=0.9189`, `Phys=8/20`, `21.58s`（金属 `ipTM` 严重偏低） | 日常与常规终审均不跑 |
| `OpenFold3 / OpenBind-0` | 已淘汰 | Pairformer + 扩散；0% pLM | 0% | `scTM=0.2933`, `0/20`, `12.56s` | 零 MSA 下折叠坍塌 |
| `Protenix-Base v1.0.0 / 20250630` | 已淘汰 | Pairformer + 扩散；0% pLM | 0% | `v1`: `0.2956` (`0/20`); `20250630`: `0.2660` (`0/20`) | 零 MSA 下折叠坍塌（`protenix-v2.pt` 闭源 403） |
| `Chai-1 (zero-ESM)` / Apo `ESMFold` | 已淘汰 / 退役 | 无 pLM / 无配体 Apo | — | `Chai-1 no-ESM`: `0/20` | 不可用 |

> *注：`SimpleFold2-850M` 与 `Protenix-Mini-ISM (s=1)` 在 WT20 的 `scTM >= 0.80` 上 `17/17` 完全一致，在 `PhysHoloPass` 上并集达 **`11/20`**（`SimpleFold2` 独有解决 `multi_ligand` 的 `3wwc`、`4m7t`）。*

### 3.2 统一几何口径与防偏差判定规则

1. **主物理门控（`PhysHoloPass`）**：
   - `pass_tm08`: `scTM >= 0.80`
   - `pass_pktg2`: `pass_tm08` 且 `pkt_global_RMSD <= 2.0 Å`
   - `pass_lig3`: `pass_tm08` 且 `lig_centroid_err <= 3.0 Å`（缺配体原子时强制判负，`n_missing_ligand_atoms` 单独汇报）
   - **`pass_phys_strict`（即 `PhysHoloPass`）**：同时满足 `pass_pktg2` 与 `pass_lig3`。
2. **禁止跨裁判混合置信度**：`ipTM`、`pLDDT`、`ranking_score` 仅用于各自模型内部解释或 `Protenix` 同候选轨迹选择，严禁将不同预测器的置信度合成为一个总分。`SimpleFold2-850M` 默认不启用置信度头，以纯物理几何指标对齐。
3. **同序列配对与统计检验**：双裁判必须评测**完全相同的生成序列文件**（`sequences_general93/<model>.json`，每酶 `K=2`）。对版本差值 `B - A` 分别在两个裁判下独立执行 **`20,000` 次配对 Bootstrap（种子 `20261219`）** 汇报均值差值、95% CI 与胜/平/负。
4. **双裁判结论四档判定**（以 `pass_phys_strict`、`pkt_global`、`scTM` 为核心）：
   - `consistent_improve`：两裁判 95% CI 均不跨零且同向更优 → 结论稳健；
   - `consistent_regress`：两裁判 95% CI 均不跨零且同向退化 → 明确回退；
   - `referee_disagreement`：任一裁判显著而另一裁判反向 → 标记评价器依赖性，不得单边宣称胜出；
   - `single_referee_only` / `neutral`：仅单裁判显著或均跨零 → 如实限定结论适用范围。
5. **覆盖与失败分列**：运行失败、长度不匹配、缺配体原子与几何未通过必须分开计数，禁止静默丢弃失败样本。

---

## 四、三级评审流程（Tier-A / Tier-B / Tier-C）

| 级别 | 适用时机 | 必测项目 |
|---|---|---|
| **Tier-A：日常快筛** | 修改架构、损失、数据配比或后训练超参 | Gate-0 冻结校验 + `pytest -q` → `V4.1-val.1`（343）温度校准与护栏 → `General-93` + `Non-enzyme-60 V4.1`（24 簇宏平均）序列指标与 BF16 耗时 |
| **Tier-B：大版本晋级（双裁判）** | 通过 Tier-A，拟晋级或宣称超越基底/前代 | 全部 Tier-A + **`RoadA-WT74`（`Protenix-Mini-ISM -e 5`）** + **`SimpleFold2-850M` 异构双裁判配对复核**（同时报 `common_all` 与 `wt_both`）+ **`Clean-64` Eval v3.2**（Locked/Unlocked `Equal5` + 对齐 63 族 + `clash_free`） |
| **Tier-C：论文/结题终审** | 全部代码、权重与超参永久冻结后 | 一次性启封 **`Blind-65`**，并排跑齐决赛模型与外部基线（`Official LigandMPNN` / `ProteinMPNN` / `LASErMPNN` / `ADFLIP`）的全套序列、催化位点与双裁判 True-Holo；在 RFD3 *de novo* 闭环或定版模型上补充一次 **`Boltz-2`（0% pLM）** 终审锚点 |

**Road B 兼容规则**：催化位点锁定重设计（`Clean-64` 与 [ROAD_B_CATALYTIC_INPAINTING_PLAN.md](ROAD_B_CATALYTIC_INPAINTING_PLAN.md)）复用同一 `Protenix-Mini-ISM`、`SimpleFold2-850M` 与 `0%-ESM Boltz-2` 几何口径；RFD3 *de novo* 子轨停用依赖天然全链序列的恢复率指标，改由 MD（`NAC%`）与量子势垒（`OrbMol / g-xTB`）评估催化周转。

---

## 五、标准脚本入口与核验清单

| 步骤 | 脚本 | 说明 |
|---|---|---|
| 1. 温度校准 | [`reproduction/v4_2_eval/calibrate_base_models.py`](../reproduction/v4_2_eval/calibrate_base_models.py) | `V4.1-val.1`（343）3+1 BF16 校准并写 `presets.json` |
| 2. 序列面板 | [`reproduction/v4_2_eval/eval_base_sequences.py`](../reproduction/v4_2_eval/eval_base_sequences.py) | `General-93` 与 `Non-enzyme-60 V4.1` |
| 3. 裁判 1（Protenix） | [`reproduction/v4_2_eval/eval_base_road_a.py`](../reproduction/v4_2_eval/eval_base_road_a.py) | `RoadA-WT74`（`-e 5`, `seed 101`, zero-MSA） |
| 4. 裁判 2（SimpleFold2） | [`reproduction/v4_2_eval/eval_road_a_simplefold2.py`](../reproduction/v4_2_eval/eval_road_a_simplefold2.py) | 支持 `--mode wt`（审计 WT 覆盖）、`--mode eval`（K=2 复折）、`--mode compare`（双裁判 20k Bootstrap 配对判定） |
| 4b. Clean-64 双裁判 | [`reproduction/v4_2_eval/eval_clean64_simplefold2.py`](../reproduction/v4_2_eval/eval_clean64_simplefold2.py) | `Clean-64` Eval v3.2 同序列 `SimpleFold2-850M` 复折与双裁判对比（`--mode wt/eval/compare`） |
| 5. 催化重设计 | [`reproduction/v4_2_eval/eval_base_clean64.py`](../reproduction/v4_2_eval/eval_base_clean64.py) | `Clean-64` Eval v3.2（Locked / Unlocked） |
| 6. 总表汇总 | [`reproduction/v4_2_eval/summarize_base_eval.py`](../reproduction/v4_2_eval/summarize_base_eval.py) | 自动汇总全部面板并在存在 `road_a_simplefold2` 时附加双裁判列；12 模型双裁判归档见 [`results/dual_referee_v4_0/README.md`](../reproduction/v4_2_eval/results/dual_referee_v4_0/README.md) |
| 7. 覆盖与仓库核验 | [`reproduction/dataset_v4_1/audit_road_reports.py`](../reproduction/dataset_v4_1/audit_road_reports.py) · [`reproduction/dataset_v4_1/verify.py`](../reproduction/dataset_v4_1/verify.py) | 核对报告分母覆盖、划分指纹、隔离与链接完整性 |

---

## 六、评测体系版本沿革

| 版本 | 日期 | 主要面板 | 3D 折叠裁判 | 与现行口径差异 |
|---|---|---|---|---|
| **v1–v2** | 2026-11 ~ 12-04 | `val128` / `val_v3` / `test140` | Apo `ESMFold` / 零 MSA `Boltz-2` | 无配体或低覆盖，已退役 |
| **v3.0–v3.1** | 2026-12-07 ~ 12-08 | `Dev-141`（`EnzBench-Dev` 81+60） | 单裁判 `Protenix-Mini-ISM`（62 WT 可折） | 新增重原子 `ligRMSD` / `clash_score` / M-CSA |
| **v3.2** | 2026-12-18 | `General-93` / `RoadA-WT74` / `Clean-64` / `Non-enzyme-60 V4.1` | 单裁判 `Protenix-Mini-ISM` | `Dev-141` 退役，引入 `Rare-12` 与 24 簇非酶宏平均 |
| **v4.0（现行）** | **2026-12-21** | 同 v3.2（新增 `WT_SF2` 与 `WT_both` 交集口径） | **双异构裁判：`Protenix-Mini-ISM` + `SimpleFold2-850M`** | 消除单一 ESM-2 衍生裁判盲区，统一四档双裁判判定规则与脚本入口 |
