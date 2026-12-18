# Road B 实验方案：催化位点锁定重设计（Catalytic-Site Scaffolding / Inpainting）与 RFD3 脱氨酶物理验证闭环

> **Proposal / 方案讨论** · [Docs / 文档目录](README.md) · For discussion / 实施情况以正式记录为准

本方案与 **Road A（真实酶与蛋白数据集通用基准，见 [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md)）** 共同构成 **LigandChorus v3.0+** 的双轨验证体系：

- **Road A（真实骨架基准）**：在 `EnzBench-Dev`（`141` 结构）与封存的 `EnzBench-Blind`（`65` 家族）上执行自由逆折叠对比，量化通用配体感知、金属催化保持、全息三维回折与推理吞吐。
- **Road B（催化位点锁定重设计 · 任务驱动验证）**：锁定关键催化残基，重设计二壳层支撑网络、底物口袋与外围骨架，直接贴合真实湿实验酶工程流程，重点检验**离散掩码扩散（Inpainting）相对自回归（AR）**的结构优势，并在 **RFdiffusion3（RFD3）土壤氨基酸脱氨酶**任务上走通 **3D 全息折叠 → GROMACS 显式水分子动力学（NAC%）→ 量子反应势垒（OrbMol / g-xTB）** 的三级纯计算物理评测闭环。

---

## 一、第一性原理：为什么催化位点锁定重设计是离散掩码扩散的天然主场

在真实酶工程与 *de novo* 酶设计中，科研人员极少完全放弃催化机理从零盲猜全序列，标准工作流是**保留经机理/晶体/理论酶（Theozyme）确定的核心催化基序（通常仅 `2–6` 个残基，占全链 `1–3%`），要求逆折叠模型围绕固定锚点与配体/辅因子重设计剩余 `97–99%` 的二壳层氢键网络、底物识别口袋与稳定骨架**。

从源码实现对照两类架构在固定锚点条件生成中的真实机制差异：

### 1. 官方自回归模型（`LigandMPNN` AR）的真实行为与瓶颈
在 [`ligandchorus/_vendor/model_utils.py`](../ligandchorus/_vendor/model_utils.py) 中，官方 LigandMPNN 通过 `decoding_order = argsort((chain_mask + 0.0001) * |randn|)` 将固定位点（`chain_mask == 0`）排在解码队列最前端，因此 AR 在后续步骤中**能看到**固定催化残基的身份。但进入占全链 `97–99%` 的待设计区后，AR 存在三项结构性限制：

1. **随机单向排列与不可逆暴露偏差**：待设计位点按单次随机排列逐个生成。活性位点二壳层中相互依赖的残基对（例如稳定催化组氨酸的酸碱配对残基 $j$ 与构建氧阴离子洞的残基 $k$）若 $j$ 先于 $k$ 被解码，$j$ 无法看见 $k$ 的侧链化学选择，且一旦采样落定便无法回改。
2. **固定锚点表征单向冻结**：在因果掩码 `mask_bw` 下，固定催化位点的解码器隐藏状态在队列前端计算完毕后即不再接收待设计邻域的反馈更新，无法在活性中心与二壳层之间形成多轮双向协商。
3. **缺少全局置信度调度与重掩码纠错**：AR 无法按几何约束确定性高低分轮次由内向外/由稳向难协同展开，也无法在终轮识别出与固定催化核冲突的低置信口袋位点并进行重掩码修正。

### 2. 离散掩码扩散（`LigandChorus V3-M5`）的原生 Inpainting 机制
`LigandChorus V3-M5` 在 Stage 1/2/M5 均采用随机部分掩码扩散目标（`50% U(0,1) + 50% U(0.30, 0.95)`）与自条件重掩码微调训练，天然具备任意子集条件补全（Inpainting）能力，**无需重训即可零样本支持催化位点锁定**：

1. **初始态锚点注入**：令有效残基集合为 $M$，锁定催化核心集合为 $F \subset M$，待设计集合为 $D = M \setminus F$。初始序列态设为：
   $$S^{(0)}_i = \begin{cases} S^{\text{cat}}_i, & i \in F \\ \texttt{<MASK>}, & i \in D \end{cases}$$
   时间步时钟按全链实际已知比例计算：$c^{(r)} = |\{i \in M : S^{(r)}_i \neq \texttt{<MASK>}\}| / |M|$，与 MDLM 训练期条件分布严格对齐。
2. **双向图解码 + 边更新全局协商**：固定锚点的序列嵌入 `seq_embedding(S_cat)` 在 `t = 0` 即进入全部 6 层双向图解码器与 5 层 `EdgeUpdateLayer`，并与 `CatalyticShellAdapter` 的 48 原子配体/辅因子化学特征耦合，使二壳层、口袋壁和外围骨架在每一轮解码中同时接收来自固定催化核与配体的双向约束。
3. **锚点驱动的多轮展开与重掩码精修**：在 `8+2` / `3+1` 调度下，置信度最高的二壳层支撑残基优先落定并锁定几何骨架，随后外围与高自由度口袋位点在完整上下文中填充；最后 `refine_rounds` 轮仅在待设计集合 $D$ 内重掩码最低置信位点并重采样，固定集合 $F$ 全程绝对只读。

---

## 二、公平对比的工程前置契约（Phase 0 必做项）

正式启动 Road B 评测前，必须在代码层对齐以下两项工程契约，消除任何实现偏差：

1. **补齐 `LigandChorus` 原生固定位点接口**：当前 [`LigandChorusV3Base.sample_v2`](../ligandchorus/models/v3.py) 将初始态全设为 `mask_token`，需以向后兼容方式新增 `fixed_tokens`（或 `init_sequence`）参数：
   - 仅当 `design` 存在 `False` 且提供了 `fixed_tokens` 时，将 `fixed_mask = mask.bool() & ~design` 位置初始化为 `fixed_tokens`；
   - `clock` 改为统计全链 `mask` 内全部非 `mask_token` 占比；
   - `pending` 与 `to_remask` 严格限定在 `design` 内，确保固定催化位点零篡改；
   - 同步在 [`ligandchorus/infer.py`](../ligandchorus/infer.py) 新增 `--fixed-positions` CLI 参数并补充确定性单元测试（验证固定位点 100% 保守且无固定位点时输出与 v3.0.0 比特级一致）。
2. **固定残基侧链原子上下文（`Y`）严格同口径**：官方 `LigandMPNN` 支持 `ligand_mpnn_use_side_chain_context=True`（可将固定残基的侧链重原子拼入配体上下文 `Y`）。Road B 对比实验必须明确并统一上下文口径：
   - **主对照（纯骨架 + 配体/辅因子 + 固定位点氨基酸身份）**：所有模型的原子上下文 `Y` 均只包含配体/辅因子原子，不包含固定残基侧链坐标（最贴合 RFD3 仅固定主链/关键原子的设计场景，且直接兼容 `LigandChorus` 冻结编码器）；
   - 若在某子任务中启用固定催化残基侧链原子上下文，须同步写入所有模型的同一 `Y` 张量，禁止模型间信息不对称。

---

## 三、Road B 双子轨架构：Road B-1（真实酶对照）与 Road B-2（RFD3 脱氨酶闭环）

Road B 拆为两个递进子轨：**Road B-1** 零外部依赖立即可跑，用统计学显著的大样本证明架构优势；**Road B-2** 接入 **RFD3** 与 **GROMACS 分子动力学**，交付具体土壤氨基酸脱氨酶设计闭环。

```mermaid
flowchart LR
    subgraph B1["Road B-1：真实酶催化位点锁定基准（立即执行）"]
        D1["EnzBench-Dev 带催化锚点子集\n（金属 H/C/D/E + M-CSA 催化核）"]
        M1["多模型固定锚点平行重设计\nV3-M5 vs Official AR vs ProteinMPNN vs 新基线"]
        E1["二壳层恢复 + motif_allatom_RMSD\n+ Protenix-Mini-ISM + OrbMol"]
        D1 --> M1 --> E1
    end

    subgraph B2["Road B-2：RFD3 土壤氨基酸脱氨酶闭环（应用主战）"]
        RFD["RFD3 统一骨架生成\nB-2a 口袋重塑 / B-2b Theozyme 支架化"]
        M2["同骨架 + 同固定催化核心平行设计\n（多样性对齐）"]
        L1["L1 初筛：Protenix-Mini-ISM (-e 5)\n+ Top 候补 0%-ESM Boltz-2"]
        L2["L2 动力学：GROMACS 显式水 MD\n3×50–100 ns（底物滞留 + NAC%）"]
        L3["L3 反应势垒：NAC 簇抽帧\nOrbMol / g-xTB 活化能垒 ΔE‡"]
        RFD --> M2 --> L1 --> L2 --> L3
    end
```

---

## 四、Road B-1 实验设计：真实酶催化位点锁定重设计基准

### 1. 测试集与催化锚点构建
- **数据来源**：从 `EnzBench-Dev`（`81` 独立酶家族，继续严格封存 `EnzBench-Blind`）筛选具备明确实验/晶体催化锚点的子集，覆盖两类锚点：
  1. **金属催化配位核**：直接配位催化金属离子（`≤ 3.0 Å`）的 `H/C/D/E` 配位残基（通常 `2–4` 个/酶）；
  2. **M-CSA 非金属催化核心**：从 Mechanism and Catalytic Site Atlas (M-CSA) 映射到 `EnzBench-Dev` 的亲核体、广义酸碱与氧阴离子洞残基（通常 `2–6` 个/酶）。
- **锁定比例**：仅固定催化核心 $F$（占全链 `1–3%`），全部二壳层（距催化核或配体 `≤ 6.5 Å` 且不在 $F$ 中）与远端骨架均设为待设计区 $D$。

### 2. 对照组与同口径控制
所有模型在完全相同的骨架、固定掩码 $F$、配体上下文 $Y$ 和 `K=10` 采样预算下，按 `val128` 锁定的多样性对齐温度平行运行：
1. **`LigandChorus V3-M5`**（`v3_m5_warm_8p2`、`v3_m5_co_8p2`、`v3_m5_strict_3p1`）
2. **官方 `LigandMPNN (AR)`**（`T=0.10`）
3. **`ProteinMPNN`（无配体消融对照）**：仅见骨架 + 固定催化核心、屏蔽配体原子，量化配体上下文的净增益
4. **外部基线**：同学在服务器上补测的其他逆折叠基线（如 `LASErMPNN` / `ADFLIP` / `PiFold` 等支持固定位点的模型）
5. **内部消融对照（自由设计 vs 锁定催化核）**：对比同一模型在 `F = ∅` 与 `F ≠ ∅` 下的二壳层与全息三维回折净增益 $\Delta_{\text{inpaint}}$，直接验证离散掩码扩散是否比 AR 更善于利用锚点约束。

### 3. Road B-1 核心指标
| 维度 | 核心指标 | 物理/架构含义 |
| :--- | :--- | :--- |
| **二壳层协同恢复** | 二壳层（距催化核 `≤ 5.0 Å` 且 $\notin F$）序列恢复率、极性/氢键支撑残基保持率 | 直接检验模型能否围绕固定催化核心重建正确的电子推拉与空间支撑微环境 |
| **催化基序回折精度** | `Protenix-Mini-ISM (-e 5)` 折叠后催化核心全原子对齐偏差 **`motif_allatom_RMSD`（目标 `≤ 1.0–1.5 Å`）** 与相对配体的位置偏移 | 检验设计出的二壳层与骨架能否把固定催化残基真正“钉”在功能构象上 |
| **全息三维复合物通过率** | `scTM ≥ 0.80`、`pktG ≤ 2.0 Å`、`ligC ≤ 3.0 Å`、`pass_phys_strict`、`ipTM` | 与 Road A 100% 同口径衔接 |
| **量子物理结合能** | `OrbMol + GFN2-ALPB` 水相结合自由能 $\Delta G_{\text{bind}}$ | 零 ESM 血统、直接衡量重设计口袋对底物/辅因子的物理亲和力 |
| **锚点增益与吞吐** | 锚点净增益 $\Delta_{\text{inpaint}} = \text{Metric}(F) - \text{Metric}(\varnothing)$、Paired Bootstrap 95% CI、单卡 RTX 5090 耗时 | 验证并行扩散在精度与速度上的联合优势 |

---

## 五、Road B-2 实验设计：RFD3 土壤氨基酸脱氨酶端到端闭环

### 1. 任务背景与脱氨酶生化机制选型表
任务目标为面向“土壤中特定小分子氨基酸分解不完全”场景，设计针对目标氨基酸的脱氨酶。不同氨基酸的脱氨化学机理完全不同（催化核酸碱基的 $\text{Zn}^{2+}$ 胞嘧啶/腺苷脱氨酶无法直接对脂肪族 $\alpha$-氨基酸脱氨）。待确定目标土壤氨基酸后，按以下对照表直接锁定对应催化模板与辅因子配置：

| 目标土壤氨基酸 | 对应天然脱氨酶体系 | 辅因子需求 | RFD3 + GROMACS + OrbMol 落地特征 |
| :--- | :--- | :--- | :--- |
| **Asn / Gln**（侧链酰胺脱氨） | **L-天冬酰胺酶 / L-谷氨酰胺酶**（EC 3.5.1.1/2，Thr/Ser 亲核水解） | **无辅因子** | **首推最小闭环**：单底物 + 亲核残基/氧阴离子洞，MD 力场最干净，反应路径最易由 OrbMol 扫描 |
| **Asp / His / Phe**（$\beta$-消除脱氨） | **氨裂合酶**（EC 4.3.1.x，如天冬氨酸酶 Aspartase） | **无氧化还原辅因子**（Aspartase 零辅因子） | **高度适合口袋重塑**：无需 $\text{O}_2$/电子传递链，单底物 + 催化碱，MD 易建模 |
| **Ser / Thr**（脱水脱氨） | **L-丝氨酸/苏氨酸脱氨酶**（EC 4.3.1.17/19） | **PLP**（磷酸吡哆醛） | **中等难度**：需 PLP-底物席夫碱建模，适合检验 `LigandChorus` 的 `covalent / multi_ligand` 能力 |
| **广谱脂肪族/芳香族 L-AA**（Ala, Val, Leu, Phe, Met 等） | **L-氨基酸脱氨酶 `LAAD`**（EC 1.4.3.2，如 *P. mirabilis* `pmLAAD`）或 **$\text{NAD}^+$ 氨基酸脱氢酶**（EC 1.4.1.x） | **FAD** 或 **$\text{NAD}^+$**（双配体） | **最贴合土壤游离氨基酸广谱降解**：`FAD/NAD + 氨基酸` 双配体共存，最能放大 `V3-M5` 在 `multi_ligand`（`+11.54 pp`）上的优势，MD 需同时参数化辅因子与底物 |

> **推荐推进顺序**：先选 1 个**无辅因子**体系（如 `L-Asn` 或 `L-Asp`）跑通 `RFD3 → 多模型 Inpainting → Protenix/Boltz-2 → GROMACS MD → OrbMol` 全链路，再扩展至目标土壤主攻氨基酸（含 `FAD / PLP` 双配体体系）。

### 2. 上游 RFD3 统一骨架生成（解决“结合体 ≠ 酶”）
单纯以小分子为条件的扩散容易生成只结合不催化的惰性结合体（binder）。Road B-2 固定采用两类催化条件化 RFD3 骨架，所有序列设计模型共享同一批输出 `.cif`：

- **子路径 B-2a（主战推荐：活性口袋局部重塑，Partial Diffusion）**
  - 以对应脱氨酶天然晶体结构为母版，将原始底物替换为目标土壤氨基酸（或过渡态类似物 TSA），使用 RFD3 `partial_t = 5–12 Å` 局部重塑底物结合口袋与入口 loop，同时通过 `select_fixed_atoms` 锚定催化残基与关键氧阴离子洞/辅因子几何；
  - 化学催化机理继承可靠，聚焦考察逆折叠模型在重塑口袋上重建底物特异性与催化预组织的能力。
- **子路径 B-2b（进阶挑战：Theozyme / TSA *De Novo* 支架化）**
  - 提取脱氨酶催化核心（3–5 个催化残基 + 目标氨基酸/过渡态几何），在 RFD3 中使用 `unindex` + `select_fixed_atoms` + `select_hbond_donor/acceptor`（强制氧阴离子洞氢键）+ 非对称 `select_buried / select_exposed`（强制留出底物/$\text{NH}_3$ 进出通道，避免全包死）+ `is_non_loopy` 生成全新折叠骨架。

### 3. 下游多模型固定催化位点平行设计
- 针对每条筛选后的 RFD3 骨架，固定 RFD3 元数据中标注的催化核心位点为 $F$，要求以下模型在同一骨架、同一 $F$、匹配多样性条件下各生成 `50–100` 条候选序列：
  - `LigandChorus V3-M5`（`v3_m5_warm_8p2` / `v3_m5_co_8p2` / `v3_m5_strict_3p1`）
  - 官方 `LigandMPNN (AR)`（`T=0.10`）
  - `ProteinMPNN`（去配体对照）
  - 同学在服务器上补测的新外部基线模型

### 4. 三级纯计算物理评测漏斗（零监督式 $k_{\text{cat}}$ 回归模型）

#### 为什么明确排除监督式 $k_{\text{cat}}$ 机器学习模型
Kroll & Lercher (2024, *Biology Methods and Protocols*) 证实 `DLKcat` 等监督式动力学回归模型存在严重同源泄露：在序列相似度 `< 60%` 的陌生酶上性能劣于常数均值预测（$R^2 < 0$），在未见突变体上几乎无分辨力（$R^2 \approx 0.03$）；后续 `EnzyArena` 基准亦确认监督式 $k_{\text{cat}}$ 回归模型在真实突变排序中不稳定。因此 Road B-2 **不使用任何监督式 $k_{\text{cat}} / K_M$ 预测器**，全部采用基于物理结构、显式水动力学与量子势能面的三级漏斗评测：

| 评测层级 | 输入规模 | 工具与参数（RTX 5090） | 核心物理指标与通关门槛 |
| :--- | :--- | :--- | :--- |
| **L1：全息三维结构与催化初筛** | 每模型全量设计（`50–100` 条/骨架） | 主裁判：**`Protenix-Mini-ISM v0.5.0 (-e 5)`** True-Holo；Top 候选补跑 **`0%-ESM Boltz-2`**（规整 RFD3 骨架上提供零 ESM 血统终审背书） | 1. 全链折叠：`scTM ≥ 0.85`、`pLDDT ≥ 85`<br>2. **催化核心预组织**：`motif_allatom_RMSD ≤ 1.0–1.5 Å`、关键催化原子距底物反应中心 `≤ 3.5 Å`、氧阴离子洞氢键完好<br>3. 底物归位与通道：`ligC ≤ 3.0 Å`、`ipTM ≥ 0.75`、底物通道 SASA 非零无堵死 |
| **L2：GROMACS 显式水分子动力学（核心裁判）** | 每模型 L1 排名 **Top 3–5 条**（共约 `12–20` 条） | **GROMACS GPU**（`Amber ff19SB / ff14SB` + `OPC / TIP3P` 显式水，非标准底物/辅因子用 `GAFF2 / OpenFF + AM1-BCC`，300 K，1 bar，每条 **`3 × 50–100 ns`** 独立重复；2×RTX 5090 约 `2–4` 天跑完） | 1. **热力学稳定性**：稳态骨架 `RMSD ≤ 2.0 Å`、活性位点二壳层 `RMSF` 低涨落<br>2. **底物动态滞留率**：轨迹中底物未解离（`ligand RMSD ≤ 3.0 Å`）的帧占比<br>3. **近攻击构象占比（`NAC%`）与 $\Delta G_{\text{NAC}}^\circ = -RT \ln P_{\text{NAC}}$**：同时满足亲核进攻/氢提取距离、攻击角逼近过渡态几何与极化氢键保持的帧占比（核心区隔“真催化口袋”与“惰性结合体”）<br>4. **通道水通量与动态电势**：确认脱氨所需水分子或 $\text{NH}_3$ 释放路径通畅 |
| **L3：NAC 簇量子反应势垒校验** | 每模型 L2 `NAC%` 最优 **Top 1–2 条** | 从 L2 高概率 NAC 构象簇抽取 `3–5` 帧代表结构，截取活性位点团簇（底物 + 催化核 + 二壳层关键残基），用归档服务器已部署的 **`OrbMol`（$\omega\text{B97M-V/def2-TZVPD}$ 级 MLIP）** 与 **`g-xTB`** 复核（按需上 `GROMACS–CP2K` QM/MM） | 沿待断裂 `C–N` 键（或亲核加成坐标）执行约束反应坐标扫描，对比各模型设计的**活化能垒 $\Delta E^\ddagger$** 及相对非催化水相参考反应的**能垒降低量 $\Delta\Delta E^\ddagger$**（兼看 $\Delta G_{\text{TSA}} - \Delta G_{\text{sub}} < 0$） |

#### 纯计算物理验证的结论边界
经典 MD 力场拓扑固定，单独运行不描述共价键断裂；结合 L3 活性位点量子反应势垒后，整套 L1→L2→L3 流程提供当前无湿实验条件下最完整的物理机制验证链，用于公平排序不同序列设计模型的催化预组织与势垒稳定能力，并为后续湿实验表达测定筛选高命中率候选。体内表达量、可溶性与绝对 $k_{\text{cat}}/K_M$ 数值仍以湿实验测定为最终判据。

---

## 六、分阶段实施路线与验收检查清单

| 阶段 | 工作内容 | 核心交付物与验收门槛 |
| :--- | :--- | :--- |
| **Phase 0（接口与基建）** | 1. [已完成] 在 `ligandchorus/models/v3.py` 与 `infer.py` 实现原生 `fixed_tokens` Inpainting 与 `--fixed-positions` CLI<br>2. [已完成] 补齐 `pytest` 固定位点保守性、无侧链泄露与向后兼容回归测试（`tests/test_road_b1_inpainting.py`）<br>3. [待执行] 检查 归档服务器 服务器 RFD3（`rc-foundry` + 权重）与 GROMACS GPU + 配体参数化工具链（`AmberTools / antechamber / OpenFF`） | `pytest` 全绿；固定位点 100% 锁定且无固定位点时与 v3.0.0 逐比特一致；归档服务器 RFD3 与 GROMACS 单例冒烟待 Road B-2 启动时执行 |
| **Phase 1（Road B-1 实测）** | **[已完成 · 2026-12-08]** 由 [`scripts/eval_road_b1_inpainting.py`](../scripts/eval_road_b1_inpainting.py) 在 `EnzBench-Dev` `35` 催化锚点酶（金属 `17` + M-CSA 非金属 `18`）与 `30` WT 可折酶上完成 `V3-M5`（3 档）vs `Official AR`、`ProteinMPNN`、`LASErMPNN`、`ADFLIP` 全量实测 | 已归档 [`road_b1_anchors_manifest.json`](../reproduction/enzbench_dev/manifests/road_b1_anchors_manifest.json) 与 [`road_b1_inpainting_report.json`](../reproduction/enzbench_dev/results/road_b1_inpainting_report.json)：`V3-M5` 三档全获 `p<0.05` 二壳层锚点净增益（`+1.17~+1.72 pp*`），`catStrict` 达 **`56.7%`**（领先 AR `+15.0 pp`、ADFLIP `+13.4 pp`、LASErMPNN `+8.4 pp`），`strict_3p1` 以 `8.8×` 速度在 `pktG`（`0.990 Å*`）与 `motifBB`（`0.705 Å*`）显著胜 AR |
| **Phase 2（Road B-2 最小闭环）** | 确定目标土壤氨基酸并选定首轮脱氨酶模板；用 RFD3 生成 `10–20` 个口袋重塑/支架化骨架；跑完多模型 Inpainting + L1（`Protenix-Mini-ISM` + `0%-ESM Boltz-2`） | 筛出各模型 L1 合格 Top 3–5 脱氨酶候选，输出统一结构与几何对比报告 |
| **Phase 3（GROMACS MD + 量子势垒）** | 在 2×RTX 5090 对各模型 Top 3–5 候选运行 `3 × 50–100 ns` 显式水 GROMACS MD，统计底物滞留与 `NAC%`，并对最优 NAC 簇运行 `OrbMol / g-xTB` 反应坐标扫描 | 交付完整的脱氨酶动力学轨迹指标图（`RMSD / RMSF / 滞留 / NAC%`）与反应势垒对比，形成论文/答辩 Road B 主打案例 |
