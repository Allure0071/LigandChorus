# LigandChorus 评审标准与双轨验证规范（Eval v3.0 · 收紧锁定版）

**Archive / 历史归档** · [Docs / 文档目录](README.md)

[← LigandChorus 首页](../README.md) · [文档与归档](../README.md#docs)

[现行面板](../reproduction/dataset_v4_1/README.md#panels) · [历史基准](../reproduction/enzbench_dev/README.md#dev-comparison)

> **V4.1 评测更新**　Dev-141（EnzBench-Dev）已退出常规评测。其 81 条酶样本纳入 General-93，非酶回归单独报告。旧面板、脚本、历史分数和隔离记录保留供复核。

## V4.1 报告覆盖范围

| 任务 | 报告核验清单 | 分组 | V4.1-M5 归档核对 |
|---|---|---|---|
| Road A | [General-93 来源池](../reproduction/dataset_v4_1/test/general93.tsv) | Dev-81、Rare-12 | 历史三份三维报告各覆盖旧 WT 子集的 62/62；新版 WT 子集为 **RoadA-WT74**（62+12），见[Rare-12 WT 复折报告](../reproduction/road_a_rare12_20261218/README.md) |
| Road B-1 | [Clean-64](../reproduction/dataset_v4_1/test/clean64.tsv) | CatInpaint 40、Dev 24 | 12 月 18 日四份补测报告各覆盖 64/64，分组相符 |

General-93 与 Clean-64 共用 24 个 PDB，两个完整面板合计 133 个不同 PDB。该交集只适用于完整面板。Dev-141 退出常规评测，非酶回归单列，Blind-65 继续封存。旧的 62 例和 70 例结果保留原标签。

### Road A 三维报告的分母

2026-12-18 已用同一 Protenix-Mini-ISM v0.5.0 默认参数、相同零 MSA True-Holo 流程与 `scTM ≥ 0.80` 标准补测 Rare-12：**12/12 通过**（scTM 0.8224–0.9885，均值 0.9443、中位 0.9585）。新版三维子集命名为 **RoadA-WT74**，由历史 Dev-81 的 62 条 + Rare-12 的 12 条组成，共 **74 条**；其余 19 条 Dev-81 仍留在 General-93 来源池但不在 WT 三维子集。完整结果与限制见 [Rare-12 WT 复折报告](../reproduction/road_a_rare12_20261218/README.md)及 [WT74 清单](../reproduction/road_a_rare12_20261218/results/road_a_wt74.tsv)。

[报告核验工具](../reproduction/dataset_v4_1/README.md#报告覆盖核验)只检查已归档结果的样本覆盖。生成和评分脚本仍沿用各自的历史输入，核验不改变它们的运行配置。

> **历史计时口径**　下文同精度要求是评测规范。2026-12-07 的[历史主表](../RESULTS.md)使用同一张 RTX 5090，AR 为 FP32，V3-M5 为 BF16。3.84× 是当时配置下的耗时比，不能作为同精度架构加速比引用。

评测表按[模型版本对照](MODEL_VERSIONS.md)标注权重。原 `v4_base_55k__mode_a__locked` 显示为 **V4.1 Base · A · locked**。模型、解码模式、锁定条件和评测版本分别记录。

本文件定义 **LigandChorus v3.0.0** 及后续迭代的双轨验证规范：**Road A（真实酶/蛋白数据集基准）**的正式评审标准、3D 折叠裁判去留规则与酶催化物理映射，以及 **Road B（催化位点锁定重设计 / Catalytic-Site Scaffolding & RFD3 土壤氨基酸脱氨酶闭环，详案见 [ROAD_B_CATALYTIC_INPAINTING_PLAN.md](ROAD_B_CATALYTIC_INPAINTING_PLAN.md)）** 的兼容协议。历史阶段数据（`val128` 109 例 `ESMFold`、`val_v3` 14 酶无 MSA `Boltz-2` 与旧 25 酶 5 裁判、`test140`）统一归档于 [reproduction/LEGACY_BENCHMARK_ARCHIVE.md](../reproduction/LEGACY_BENCHMARK_ARCHIVE.md)。

---

## 一、核心原则与硬性门禁（Gate-0 & Fairness Gate）

任何模型权重与解码预设进入正式对比表前，必须满足以下一票否决项：

1. **编码器比特级冻结**：`verify_encoder_frozen(model, reference)` 返回 `True`（`model.ligandmpnn` 全张量 `torch.equal` 官方 `ctx=25` LigandMPNN 编码器）。
2. **零泄露与时间边界**：全部训练/后训练池强制 `max_release_date <= 2025-07-31`，并与验证/测试集经双向 MMseqs2（`30% / 80%`）零簇重叠。
3. **盲测集严格密封**：`EnzBench-Blind`（65 个 `≥2025-08` 独立酶家族）在全部迭代、调温、选权与后训练中禁止读取，仅在全方案定稿后一次性启封。
4. **多样性公平对齐**：新权重须先在独立验证集 `val128` 上锁定 `(T_in, T_out)`，使口袋与全链两两多样性与官方 LigandMPNN (`T=0.10`) 对齐（偏差 `≤ 1.0 pp` 或双超 AR）；所有主表须同步列示口袋/全链多样性，并在同一精度配置（默认 BF16）下同时汇报精度与同卡耗时。

---

## 二、3D 全息折叠裁判收紧规则（Eval v3.0 最终锁定）

在 `EnzBench-Dev` 全量 81 个真实天然晶体酶（WT，零 MSA True-Holo）上的横向实测已明确区分两类架构：无 pLM 的纯 Pairformer（`Boltz-2` `12/81 = 14.8%`、`Chai-1 no-ESM` `0/20`、`Protenix-Base v1.0.0` `0/20`）在单序列零 MSA 下普遍折叠坍塌；内置结构微调 pLM 的 `Protenix-Mini-ISM v0.5.0` 覆盖率达 **`62/81`（76.5%）**、单结构仅 **`3.3–6.4 s`**，并通过口袋破坏负对照（`WT 9/10` → `PocketBroken 1/10` → `GlobalMut50 0/10`）与 112 条同序列抗 Goodhart 交叉核验。

据此将四个候选折叠器收紧为两档：**唯一主裁判** vs **终审防身位**（其余直接淘汰/划掉）：

| 折叠器 | 正式定位 | 去留规则与适用条件 |
| :--- | :--- | :--- |
| **`Protenix-Mini-ISM v0.5.0 (-e 5)`** | **唯一主力 3D 裁判（Tier-A / Tier-B / Tier-C）** | **日常迭代、超参选择与全部大版本晋级的唯一 3D Holo 裁判**。固定在 `EnzBench-Dev` 62 个 WT 可折酶上按 `K=2`、5 步 ODE × 5 轨迹盲选 Top-1 `ranking_score` 评测，核心看 `scTM`、`scRMSD`、`pkt_global`、`ligC ≤ 3.0 Å`、**`pass_phys_strict`（`scTM≥0.80 & pktG≤2.0 Å & ligC≤3.0 Å`）** 与 `ipTM / HoloPass`。 |
| **`Boltz-2`（0% ESM，禁用亲和力头）** | **终审 0%-ESM 防身位（仅特定终审调用）** | **天然酶主榜彻底淘汰，日常迭代不跑**。仅在 **RFD3 *de novo* 终审**（规整 *de novo* 骨架上无 MSA 折叠率回升，提供 100% 零 ESM 血统终审背书）或**含 `VespaG` 训练的最终定版大版本**需要“0% ESM 血统仍成立”的终审背书时调用一次。 |
| **`Chai-1 (+ESM-2 3B)`** | **已从常规标准划掉（仅审稿人备用）** | 速度慢 6 倍（`19.8 s/酶`）、金属单原子 `ipTM` 失真、且用未微调原版 `ESM-2 3B`。日常与常规终审均不跑；仅在论文终稿若审稿人明确索要“第二套非蒸馏全尺寸 100 步扩散模型互证”时启用（若终稿已具备 `Protenix-Mini-ISM` 天然酶 + `Boltz-2` RFD3 *de novo* 双架构，则无需调用）。 |
| **`ESMFold`（Apo-only）** | **彻底退役** | 无配体 Apo + 2022 旧架构 + 原版 `ESM-2 3B`，不再进入任何新轮次评审。 |

---

## 三、分级门禁规范（Tier-A / Tier-B / Tier-C）

全部四轴主榜已 100% 统一收拢至独立测试集 **`EnzBench-Dev`**（`81` 独立酶家族 + `60` 非酶 = `141` 例）：

| 评审级别 | 适用时机 | 单卡 RTX 5090 耗时 | 必测项目与脚本 |
| :--- | :--- | :---: | :--- |
| **Tier-A：日常开发快筛** | 每次修改架构、损失、数据配比或后训练超参 | **~5–8 分钟** | 1. **Gate-0**：`verify_encoder_frozen` + `pytest -v`（22/22）<br>2. **Fairness**：`val128` 温度锁定 `(T_in, T_out)`<br>3. **Axis 1 & 催化位点 & 吞吐**：`val_v3`（294 酶含 `oracle_loo`）+ `scripts/eval_enzbench_dev_3d.py --stage seq`（141 例恢复率/多样性/BF16 耗时、`post-LMPNN 12`、`NonEnz-60` 7 族宏均值、最内层催化壳 `inner_45`、金属配位 `metal_hcde`） |
| **Tier-B：大版本晋级全检** | 通过 Tier-A，拟替代当前 SOTA | **~15–25 分钟** | 全部 Tier-A +<br>4. **唯一主 3D Holo 裁判**：`scripts/eval_enzbench_dev_3d.py --stage protenix,summary`（`EnzBench-Dev` 62 酶 `Protenix-Mini-ISM -e 5` + 10,000 次 Paired Bootstrap 95% CI）<br>5. **Axis 2（跨目标泛化与量子物理）**：`scripts/eval_enzbench_dev_5judge.py`（`EnzBench-Dev` 五模态分层 25 酶：`VespaG v2` / `ProSST-2048 3D` / `ESM3-open 3D` / `ThermoMPNN-2025` / `OrbMol+ALPB`） |
| **Tier-C：论文/结题一次性终审** | 全方案定稿、所有代码与超参冻结后 | 一次性执行 | 1. 启封 **`EnzBench-Blind`（65 个 `≥2025-08` 零记忆家族）**：跑齐决赛预设 + `Official LigandMPNN` + `LASErMPNN` + `ADFLIP` 的全套序列、催化位点、5 裁判与 **`Protenix-Mini-ISM (-e 5)`**；<br>2. **0%-ESM 防身位**：在 **Road B RFD3 *de novo* 闭环** 或 **含 `VespaG` 最终定版模型** 上调用一次 **`Boltz-2`**（可选配 `g-xTB v2.0.1` 量子抽检）。 |

---

## 四、Eval v3.0 如何评判“酶”能力（5 道物理关卡映射）

| 酶催化物理关卡 | Eval v3.0 对应指标 | 实测覆盖边界 |
| :--- | :--- | :--- |
| **1. 正确折叠与热稳定性**（$\Delta G_{\text{fold}} \ll 0$） | `Protenix-Mini-ISM` 全链 `scTM / scRMSD / pLDDT`、`ThermoMPNN-2025`、`NonEnz-60` | 已通过 `GlobalMut50` 负对照验证，可靠筛除不可折叠序列 |
| **2. 口袋预组织与底物结合**（$K_M$ / $\Delta G_{\text{bind}}$） | `pkt_global`、`pkt_local`、`ligC ≤ 3.0 Å`、`ipTM`、`pass_phys_strict`、`OrbMol + GFN2-ALPB` 五模态水相结合能 | 已通过 `PocketBroken` 负对照验证；Eval v3.1 将补充重原子 `ligand_RMSD` 与 `clash_score` |
| **3. 催化核心身份与配位**（决定 $k_{\text{cat}}$ 归零风险） | 金属配位 `H/C/D/E`（`≤ 5.0 Å`）精准/化学保持率、最内层催化壳 `≤ 4.5 Å`（`inner_45`）、五大催化模态分拆 | 金属酶实现零 DL 偏差直测；非金属催化三联体待补 M-CSA 湿实验位点注释 |
| **4. 进化适应度与隐式催化微环境** | `VespaG v2` + `ProSST-2048 3D` + `ESM3-open 3D`、零记忆 `post-LMPNN 12` 酶恢复率 | 天然家族上的强代理，并受“多样性 ≥ AR”锁约束 |
| **5. 过渡态稳定与催化周转**（$\Delta G^\ddagger = G_{\text{TS}} - G_{\text{ES}}$） | 当前天然晶体主榜仅测基态配体结合 | 通过下方 **Road B（催化位点锁定重设计 + RFD3 脱氨酶 + GROMACS MD `NAC%` + `OrbMol/g-xTB` 反应势垒）** 补齐催化原子亚埃预组织、动态近攻击构象与反应能垒检验 |

---

## 五、双轨扩展规划：Road B（催化位点锁定重设计 & RFD3 脱氨酶闭环）

与 **Road A（真实天然酶与蛋白基准）** 平行，**Road B** 聚焦 **Catalytic-Site Scaffolding / Inpainting（催化位点锁定重设计）**，直接检验离散掩码扩散相对自回归（AR）的架构优势并接入 **RFdiffusion3（RFD3）**，完整方案见 [ROAD_B_CATALYTIC_INPAINTING_PLAN.md](ROAD_B_CATALYTIC_INPAINTING_PLAN.md)：

- **Road B-1（真实酶催化位点锁定对照）**：在 `EnzBench-Dev` 上仅固定催化核心（金属 `H/C/D/E` 与 M-CSA 催化核，占全链 `1–3%`），平行重设计二壳层、口袋与骨架，对比 `V3-M5` vs `Official AR` vs `ProteinMPNN` vs 外部基线的锚点净增益 $\Delta_{\text{inpaint}}$、二壳层恢复与 `motif_allatom_RMSD`；
- **Road B-2（RFD3 土壤氨基酸脱氨酶端到端闭环）**：以 RFD3 统一生成/重塑脱氨酶骨架，多模型固定催化核心平行设计，执行 **L1（`Protenix-Mini-ISM` + `0%-ESM Boltz-2`）→ L2（GROMACS 显式水 MD：底物滞留 + `NAC%` / $\Delta G_{\text{NAC}}^\circ$）→ L3（NAC 簇 `OrbMol / g-xTB` 反应能垒 $\Delta E^\ddagger$）** 三级纯计算物理评测，排除不可外推的监督式 $k_{\text{cat}}$ 回归模型；
- **与 Road A 的兼容规则**：100% 复用 `Protenix-Mini-ISM`、`0%-ESM Boltz-2`、`OrbMol + GFN2-ALPB`、`ProSST/ESM3`、多样性、RTX 5090 吞吐与 Paired Bootstrap；在 RFD3 *de novo* 子轨停用依赖天然全链序列 $S_{\text{nat}}$ 的全链恢复率、`VespaG v2` 与相对 WT 的 `ThermoMPNN sum(-ddG)`。

---

## 六、Eval v3.1 工程清单完成状态（2026-12-08 更新）

1. [x] 在 `scripts/eval_road_a_v31_audit.py` 中补齐口袋对齐重原子 **`ligand_RMSD`** 与蛋白–配体 **`clash_score`**（`< 2.0 Å`）及四重严格全息通过率。
2. [x] 修正 `multi_ligand` 原生配体共价连通分量分实体解析与 `short_peptide` 整链实体聚合，汇报每实体均值/最大偏移与全实体同时 `≤ 3.0 Å` 通过率。
3. [x] 为 Stage A 序列与催化指标（`enz81`、`post12`、`nonenz60`、`inner_45`、`metal_hcde`、`mcsa`）补齐 10,000 次 Paired Bootstrap 95% CI。
4. [x] 补齐 **EMBL-EBI M-CSA + UniProt `ACT_SITE` 非金属催化关键残基**保留率（`23` 酶 / `21` 非金属酶）；**`g-xTB v2.0.1 (CPCM-X)`** 独立量子抽检保留为 Tier-C 终审选配项。
5. [x] 补齐外部基线（`ProteinMPNN` / `LASErMPNN` / `ADFLIP`）在 `EnzBench-Dev` 的同口径打榜，并重构 `eval_enzbench_dev_3d.py` 直接读取 `BUILTIN_PRESETS` / `configs/decoding_presets.json`。
