# LigandChorus 评审标准与双轨验证规范（Eval v3.0 · 收紧锁定版）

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

## 七、Road B-1 覆盖与选轨复核（2026-12-14）

新生成的单条件报告在 `summary.quality` 中记录覆盖情况。两份 70 家族汇总脚本在顶层 `quality` 中按所有条件共同分组。历史 Top-1 仍保留在原字段。引用严格通过率时同时报告各组家族数和 `quality.strata` 的三种百分比。

- `aligned` 要求各轨迹的实体数和逐实体元素计数与参考一致。化学身份及接触合理性需另行判断。
- `mismatch` 汇总任一条件存在计数差异的家族。`all_observed` 合并这两组。
- `incomplete` 表示家族、设计、轨迹或排序记录不完整。`unknown` 表示历史结果缺少逐轨迹数据。两组单列，均不计入三种百分比。
- `top1_pct` 按首选计分，`equal_pct` 对轨迹等权，`majority_pct` 要求超过半数轨迹通过。先对同一家族的设计取平均，再对家族等权。

对 12 月 13 日匿名导出目录运行 `python scripts/replay_road_b1_quality.py WORK` 可输出 JSON。目录需包含 `p0table` 和 `stat_tables`。复算沿用导出表中的配对覆盖字段，并按池内来源核对偏好对数。两个池的匿名编号分别生成，不能跨池直接关联。

### 复算与缓存

从仓库根目录执行以下命令，可用标准库复算 12 月 13 日锁核结果和来源重叠统计。

```shell
python scripts/replay_road_b1_quality.py reproduction/enzbench_catinpaint/quality_20261214
```

快照保留了 11,200 条设计轨迹、230 条 WT 轨迹和每条偏好对的匿名池内来源。偏好对表中同一来源出现多行表示多条记录。联合匿名表 `paired_sources.csv` 按原始来源键关联，空值表示该池未评分，零表示评分后无保留对。两池共同评分 232 个来源，共同保留 148 个，其中多配体分别为 9 个和 3 个。

原始 70 家族里有 48 个计数对齐。22 个待审家族包含 12 个副本数差异、6 个成分冲突、2 个短肽和 2 个重复原子块。新记录通过 `ligand_instances` 保留副本信息。旧输入的副本修正只用于核对数量。历史成绩来自旧预测。WT 的同位点记录只表示预测重复出现，43 个 M5 金属接触标记均保留原判。六个全败家族保留在主表分母中。

新面板目录由 `LC_CAT_PANEL` 指定，WT 输出可由 `LC_CAT_WT_OUTPUT` 独立指定。输入变化时应使用独立目录。已存档的 WT 输入和逐条件 `contexts.json` 用于检测缓存冲突。仅有 Top-1 的旧缓存无法恢复五条轨迹，应使用逐轨迹归档复算。

### 晶体参考核查

可选的 `reference_review.csv` 和 `crystal_contacts.csv` 需要成对提供。复算按家族、方案、设计序号及原首选轨迹核对 343 条标记。两张表只提供核查证据，历史判分保存在原始字段中。

10 个待核家族的 358 个参考重原子都能按元素和坐标在存档晶体组装体中唯一匹配。6 个成分差异、2 个不同实体实例、1 个修饰差异和 1 个末端原子差异仍归入原始输入不一致组。每组抽查 AR、Stage 2、M5 各 4 个设计的第 0 轨，预测成分和原子计数在组内一致。

接触证据按每条设计中被标记的原子对汇总。核查使用参考选取范围内的同元素金属、相同残基及原子名。多副本映射、部分占有或残基身份不同等冲突归入不确定项。晶体连接注释使用 [PDBx/mmCIF 的连接类型](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_struct_conn.conn_type_id.html)。

| 证据 | 含义 | M5 条数 |
|---|---|---:|
| fully_supported | 全部相关原子对具有金属配位注释，且晶体中也符合原短接触阈值 | 1 |
| mixed | 仅部分原子对同时满足两项条件 | 1 |
| link_only | 配位注释存在，晶体距离未落入短接触范围 | 17 |
| no_matching_link | 已比对，未找到对应配位注释，晶体距离也未落入短接触范围 | 11 |
| uncertain | 缺少唯一可靠映射或证据有歧义 | 13 |

配位注释描述晶体参考中的关系，不能单独判定预测几何是否合理。以上计数单位为设计，不能与配体计数异常家族数相加。

## 两版后训练的锁核交互复核

运行 `python scripts/replay_lock_interaction.py reproduction/enzbench_catinpaint/quality_20261214`，需要 NumPy。锁核取自 trajectory.csv，未锁核取自 unlocked_votes.csv（按相同模型名记录每条设计五次中通过数和原 Top-1 判定）。每个家族各条件有四条设计。按家族配对抽样 20,000 次，随机种子 20261214。区间是探索性百分位 95% 区间，未校正多重比较。

下表单位为百分点。收益为同版本 M5 减去其 Stage 2。版本差为 V3.1 收益减 V3 收益，交互为锁核版本差减未锁核版本差。多数通过要求五条轨迹中至少三条通过。

| 家族 | 口径 | V3 锁核收益 | V3.1 锁核收益 | 锁核版本差 | 未锁核版本差 | 交互及区间 |
|---|---|---:|---:|---:|---:|---:|
| 全部 70 | Top-1 | +6.43 | −2.86 | −9.29 | −0.36 | −8.93 [−19.64, +1.79] |
| 全部 70 | 五轨迹平均 | +4.14 | −1.71 | −5.86 | +2.00 | −7.86 [−13.57, −2.14] |
| 全部 70 | 多数通过 | +2.86 | −0.71 | −3.57 | +1.07 | −4.64 [−13.93, +4.29] |
| 清单对齐 48 | Top-1 | +5.21 | −3.13 | −8.33 | +5.73 | −14.06 [−26.56, −2.08] |
| 清单对齐 48 | 五轨迹平均 | +1.77 | −1.56 | −3.33 | +2.60 | −5.94 [−11.98, +0.21] |
| 清单对齐 48 | 多数通过 | 0.00 | +0.52 | +0.52 | +2.60 | −2.08 [−10.42, +5.73] |

各列独立舍入。全部 70 家族仍含 22 个历史输入不一致的家族，48 家族是敏感性子集。历史输入没有重新回折，不能据此判定底座或锁核导致退化。两版后训练的偏好对也不相同。以上复核不改变主指标或原判分。

contact_audit.csv 对应八方案中 146 条存疑设计，逐对记录复核类别。按残基身份变化、副本分歧、部分占有、所有副本均未触发、多对注释不同的顺序归类。M5 的 13 条中，6 条在全部候选副本中均未出现同样短接触，3 条随副本改变，2 条部分占有，2 条残基身份不同。参考中未复现短接触不能直接证明预测失败。

## 天然酶复核与配体清单重叠

主归档有 230 条 WT 轨迹，Cat 40 家族各 5 条，Dev 30 家族各 1 条。27 个家族在已观察 WT 中无通过记录，其中 6 个家族的八方案锁核设计也全部失败（每家族 160 条轨迹）。这里的 6 指交集。不能将其余 21 个家族误报为 WT 通过，也不能将一次未通过解释为不可折叠。

| 家族 | 主归档 WT 通过 | 另存五轨通过 | 设计清单 | 主归档未通过项 |
|---|---:|---:|---|---|
| C34 | 0/5 | 无 | 对齐 | 5 条 L，其中 1 条同时 C |
| D06 | 0/1 | 无 | 成分差异 | L |
| D13 | 0/1 | 无 | 末端原子差异 | L |
| D17 | 0/1 | 0/5 | 实例差异 | L |
| D19 | 0/1 | 无 | 成分差异 | LC |
| D29 | 0/1 | 0/5 | 对齐 | MLC |

M 表示基序骨架偏差未达标，L 表示配体位置偏差未达标，C 表示碰撞检查未通过。D29 在补充五条中均未通过 M。上述四个清单异常家族已计入十个参考争议家族。保留历史分母，不依据 WT 或设计结果删样。

补充数据来自同一历史 WT 审计目录下的 protenix_mini_ism_20_s5。核对 20 与 81 两份输入清单的完整条目后，取和 Dev30 重叠的全部 8 家族，按原判分复算。D18、D21、D28、D30 主归档各 0/1，补充分别 4/5、1/5、1/5、4/5。D02、D14 主归档各 1/1，补充分别 5/5、2/5。此子集不能代表全部 Dev30。两批不作独立重复合并。

运行原复算命令查看 wt_family_review。wt_supplement.csv 每列对应一条轨迹，空字段表示通过，无补充记录的家族在报告中以 null 表示。匿名表仅供复核统计，未包含原始结构文件。

## 归档清单与偏好来源校正

在仓库根目录执行 `python scripts/reconcile_archive.py reproduction/enzbench_catinpaint/quality_20261214 --out audit_tables`。输出目录必须是新目录。脚本不修改原输入、模型或历史判分。

- inventory.csv 并列保留归档、来源、参考和核对后的数量。12 个来源副本数与参考一致的家族仅修正清单数量，需另有新预测才可更新成绩。10 个成分、修饰、末端或实例争议的家族留空。相同数量不能证明成分一致。
- aligned.csv 仅收录 WT 与设计的覆盖检查均通过、且来源数量一致的 48 个家族，用于敏感性分析。主表仍为 70 家族。
- paired_scored.csv 对 246 个来源取两版共同评分的 232 个。14 个单侧缺测不作零处理。按来源计一次，保留两版均为零的 34 个来源。校验联合表与各池按类别统计的每来源偏好对数量分布。匿名记录无法单独证明跨池身份对应。
- retention.csv 报告各类来源至少保留一对的比例。两版均保留 148 个，仅 V3 保留 21 个，仅 V3.1 保留 29 个。共同评分的多配体来源仅 9 个，分别保留 3 个与 6 个。保留率描述数据覆盖，不代表模型性能。共同来源不等于相同偏好对。

这两项校正用于归档分析。没有将历史预测移到新输入名下，也没有修改训练采样或增加偏好来源。

## 缓存与来源完整性

读取历史结果时，WT 已有文件必须能在完整快照或待处理快照中找到对应条目。设计结果须有一致的家族上下文或覆盖每个样本的输入快照。缺失记录或输入冲突会中止复用，原文件保留。上下文检查覆盖非受体实体，不验证整个运行环境。历史目录若缺少来源材料，不能据此认定已有预测有效。

匿名映射 stat_tables/source_links.csv 由服务器两池的原始来源键生成。分别按各池已评分键去重排序，从 1 开始编号，再按并集排序生成联合编号。空字段表示该池未评分。归档回放和清单校正都逐项验证池内编号、类别、保留数和完整覆盖。映射不含序列。相同类别和数量的匿名条目无法仅凭这些字段独立鉴别，仍需保留原始来源记录。映射不改变偏好对或抽样分布。

---

## 八、Eval v3.2 清洁面板、双口径与金属敏感性预注册规范（2026-12-14）

在重新产生任何新预测或新训练权重之前，事前锁定以下四项规则（不修改历史归档分数，**`EnzBench-Blind` 继续严格封存**）：

1. **选轨与主决策口径升级**：Road B-1 正式对比表以 **`equal5`（五轨迹等权通过率）作为模型选型主口径**，并列报告 **`Top-1`**（兼容历史基线）与 **`majority`（`≥ 3/5` 多数通过）**，同步附 20,000 次家族配对 Bootstrap 95% 区间。任何“模型胜出”主张须满足 `equal5` 与 `Top-1` 方向一致。
2. **金属短接触双层敏感性**：主指标 `pass_catalytic_strict` 严格保留原有 `noncov_clashes == 0`（`< 2.0 Å`）判分，不事后批量改判历史标记；同时在 `scripts/road_b1_quality.py`（`compute_clashes_detailed`）与 `scripts/eval_road_b1_inpainting.py` 中新增次级敏感性字段 `metal_coord_near`、`metal_aware_clashes` 与 `pass_catalytic_strict_metal_aware`，仅将金属与蛋白供体原子（`N/O/S`）落在 `[1.75, 2.00) Å` 的典型配位键区与非金属碰撞、金属–碳碰撞（`< 2.0 Å`）及严重金属重叠（`< 1.75 Å`）分离汇报。
3. **清洁面板 `v2` 与统一 5 轨 WT 基准**：Dev 面板通过独立无破坏脚本 `scripts/build_dev_protenix_inputs_v2.py` 与裁定配置 `reproduction/enzbench_catinpaint/dev_10_adjudication_v2.json` 在新目录生成 `protenix_inputs_v2.json`（含 `D20/4zvf`、`D21/5cxl` 副本校正与 10 争议家族显式处置，严禁覆盖旧目录）；Dev 30 家族与修正后的 Cat 家族统一补齐 `Protenix-Mini-ISM (-e 5)` 5 轨 WT 基准。
4. **全链路缓存来源防护**：`check_cached_context` 与 `save_context_keys` 同步覆盖 Road A（`scripts/eval_enzbench_dev_3d.py`）与 V4 评测脚本（`scripts/eval_v4data_m5_full.py`），禁止输入实体变更后静默复用历史缓存。
