# 全程 Mode-B 强化学习与基底模型协同训练方案（D05）

> **Archive / 历史归档** · [Docs / 文档目录](../../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

> **状态**：已定稿并落地代码（`ligandchorus/rl_rewards.py`、`ligandchorus/grpo.py`、`reproduction/enzyarena_rl/train_grpo.py`，13/13 单测通过）  
> **协同策略**：**方案 2（解耦 SFT → 联合正则化全程 Mode-B GRPO）为主方案**；**方案 3（迭代专家蒸馏 RFT）留存备用**  
> **前置实验依据**：[`D01`](01_V2_1_GRPO_实验报告与问题复盘.md)（RL v1.2 配方）、[`D03`](03_V2_2_125k_GRPO_StageA与ModeB实测报告.md)（V2.2-125k Stage-A/Mode-B 实测）、[`D04`](04_V2_2_125k_ESMFold独立三维回折验证报告.md)（ESMFold 122 酶三维回折验证）

---

## 一、方案总览与核心决策

本方案面向 **LigandChorus（V2.2 干净残差及后续基底版本）**，在 EnzyArena 实证驱动的多信号 GRPO 框架下完成两项升级：

1. **全程 Mode-B 原生逐残基优势（Full-Mode-B Native Per-Token Advantage）**：取消对 Mode-A 野生型单点边际查表缓存（`wt_marginals`）的强依赖，直接从在线 `4 × 25%` 满覆盖互斥分块掩码伪对数似然（Block-Masked PLL）前向输出 `[G, L]` 逐残基非线性得分，完整捕捉多位点上位性（epistasis），并在同一前向中零额外开销完成残基级信用分配。
2. **主协同训练路线（方案 2）**：基底侧（同学）专注通用蛋白 + 酶混合 SFT 与架构迭代并交付冻结检查点；强化学习侧基于该检查点启动全程 Mode-B GRPO，同时通过**冻结基底参考模型 $\pi_{\text{ref}}$ 的 exact `k3 KL`** 与**通用蛋白池 SFT Anchor Replay（`--general-manifest`）**双锚点锁住通用结构域能力，防止针对酶活性优化时破坏 60 个非酶结构的泛化性能。

---

## 二、全程 Mode-B 强化学习技术规范

### 2.1 策略参数化与采样空间

- **可训练参数**：冻结 `LigandMPNN` 三维几何编码器（保留原始三维配体与骨架表示），仅解冻 V2.2 解码器（`decoder_layers`、`edge_updates`、门控参数 `vcb_gate` / `edge_updates.*.gate` 与输出头），由 `prepare_policy_for_grpo()` 强制执行。
- **采样器与参考策略**：每步采样 1 个酶结构，用当前策略 $\pi_\theta$ 按锁定温度生成 $G=8\text{–}12$ 条整链候选序列（V2.2 多轮去噪 + 1 轮精修）；参考策略 $\pi_{\text{ref}}$ 严格冻结为同学交付的 SFT 基底权重。
- **单步训练损失**：

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{GRPO-clip}}(\theta) + \beta_{\text{KL}}\,\mathbb{E}\big[D_{k3}(\pi_\theta \,\|\, \pi_{\text{ref}})\big] + \lambda_{\text{SFT}}\Big[(1 - r_{\text{gen}})\,\mathcal{L}_{\text{CE}}^{\text{enzyme}}(\theta) + r_{\text{gen}}\,\mathcal{L}_{\text{CE}}^{\text{general}}(\theta)\Big]$$

其中：
- $D_{k3}(p \,\|\, q) = \exp(\log q - \log p) - (\log q - \log p) - 1 \ge 0$ 为 Schulman 严格非负 KL 散度；M-CSA 催化残基默认施加 `catalytic_kl_mult` 更高锚定权重。
- $\lambda_{\text{SFT}} > 0$ 且提供 `--general-manifest` 时，每步按比例 $r_{\text{gen}}$（默认 `0.5`）混入一条通用蛋白池样本的掩码交叉熵损失，构成方案 2 的通用域回放锚点。

### 2.2 全程 Mode-B 原生逐残基优势（精确实现）

在 `ESMZeroShotScorer.score_mutants_masked_pll(..., return_per_token=True)` 中，对每步生成的 $G$ 条候选序列采用**共同随机数（CRN）满覆盖互斥分块掩码**：

1. **100% 满覆盖分块**：设置 `--mode-b-blocks 4 --mode-b-mask-frac 0.25`（满足 `num_blocks * mask_frac >= 0.999`），代码将全部有效目标残基无遗漏划分为 4 个互不相交的分块 $B_1, B_2, B_3, B_4$（即使 $L \bmod 4 \neq 0$ 也不漏位点），优先保证活性口袋残基均匀覆盖。
2. **一次前向双输出**：对每个候选 $g \in \{1,\dots,G\}$ 与每个分块 $B_m$，掩码 $B_m$ 后由其余 `75%` **候选自身真实序列上下文**预测被掩码位点的条件对数概率：
   $$s^{(k)}_{g,j} = \log p_k\!\big(x_{g,j} \mid x_{g, -B_m}\big), \quad j \in B_m$$
   同时回收整链均值 $S^{(k)}_g = \frac{1}{|V|}\sum_{j \in V} s^{(k)}_{g,j}$ 与逐残基矩阵 $s^{(k)} \in \mathbb{R}^{G \times L}$。相比原有序列级 Mode-B，前向计算量完全不变（仍为 $4G$ 次前向/评委）。
3. **组内逐位点标准化（消除分块难度偏置）**：因 $G$ 条候选共享完全相同的分块划分 $B_1 \dots B_4$，`combine_mode_b_token_advantages()` 在每个残基位点 $j$ 沿候选维度做零均值单位方差标准化：
   $$\tilde{z}^{(k)}_{g,j} = \frac{s^{(k)}_{g,j} - \bar{s}^{(k)}_{\cdot,j}}{\sigma^{(k)}_{\cdot,j} + 10^{-6}}$$
   野生型基准难度与掩码块上下文难度在减均值时精确抵消，保留纯候选间非线性上位性差异。
4. **融合在线稳定性铰链与活性位点奖励**：
   - 稳定性项支持两种零冲突来源：**在线零缓存**（`--thermompnn-dir` 直接单步前向计算 `[L, 20]` 稳定性表，RTX 5090 单步约 `10 ms`）或复用已有缓存中的 `thermompnn` 表；对每个位点施加单侧铰链上限 $\min(\Delta s^{\text{stab}}_{g,j}, c_{\text{cap}})$（$c_{\text{cap}} = 0.20$）后同样做组内逐位点标准化，避免奖励过度刚性化。
   - 组合残基优势并叠加口袋/催化残基的零均值保留项：
     $$A^{\text{tok}}_{g,j} = \frac{w_{\text{zs}}\,\overline{\tilde{z}}_{g,j} + w_{\text{stab}}\,\tilde{z}^{\text{stab}}_{g,j}}{w_{\text{zs}} + w_{\text{stab}}} + \Delta^{\text{pocket/cat}}_{g,j}$$
   - 与序列级复合奖励优势按 `token_adv_weight`（推荐 `0.75–0.80`）线性融合进入 token 级 GRPO-Clip 代理目标：
     $$A^{\text{eff}}_{g,j} = (1 - \alpha)\,A^{\text{seq}}_g + \alpha\,A^{\text{tok}}_{g,j}$$

### 2.3 复合序列级奖励与门控（EnzyArena 共识）

序列级奖励仍由 `CompositeEnzymeReward` 统一计算并完整写入 `grpo_train.jsonl`：
- **非线性零样本共识（权重 `0.45`）**：`ESM-1v`（序列进化）+ `SaProt`（序列+结构 Foldseek 词表）的 Mode-B 整链分数先组内秩百分位化（`rank_percentiles`）再等权平均。
- **催化/口袋位点保留（权重 `0.35`）**：M-CSA 催化残基（`0.7`）与配体接触口袋（`0.3`）；金属酶层额外保留 `H/C/D/E` 配位化学等价类。
- **配体条件三维结构对数似然（权重 `0.20`）**：冻结参考模型 $\pi_{\text{ref}}$ 对候选序列的配体条件伪对数似然。
- **单侧铰链稳定性门控（乘法门控）**：`ThermoMPNN` `-ddG` 仅作为下界软门控（`floor=-0.10`, `scale=0.08`, `min_gate=0.1`），低于阈值时压低总奖励，达标后不再额外激励刚性化，尊重酶活性-稳定性权衡。

---

## 三、与基底模型的协同训练方案

### 3.1 主执行方案：方案 2（解耦 SFT → 联合正则化通用池 Replay GRPO）

基底侧与强化学习侧保持**异步解耦迭代、统一契约交接**，避免将两套差异极大的梯度动力学（SFT 极大似然 vs. GRPO 高方差策略梯度）耦合在同一训练循环中。

```mermaid
flowchart LR
    Base["同学基底侧<br/>Plan A 通用 + 酶池 SFT"] -->|"交付契约包:<br/>weights.pt + protocol.json + temperature_lock.json"| Handoff["版本冻结交接点<br/>(作为 π_init 与冻结 π_ref)"]
    GenPool["共享通用蛋白池<br/>Plan A manifest.jsonl"] -->|"--general-manifest<br/>r_gen=0.5 联合 SFT Replay"| RL["我方 RL 侧<br/>全程 Mode-B 原生逐残基 GRPO"]
    EnzV2["酶数据集 V2<br/>release <= 2025-07-31"] --> RL
    Handoff --> RL
    RL --> Eval["四步独立验收<br/>128 酶双口径 + 60 非酶回归 + ESMFold + 最终 59 家族盲测"]
```

#### 四项必须落实的工程交接契约

1. **检查点与采样协议包（自动读取）**  
   同学交付新基底权重时，在同目录下保留 `protocol.json`（含 `decoder_dropout`、`shell_cb_cutoff`、`shell_cos_min`）与 `temperature_lock.json`（含 `inside_temp`、`outside_temp`、`v2_rounds`、`v2_refine_rounds`、`v2_shell_bonus`）。RL 启动命令传入 `--auto-base-protocol` 后自动继承全部结构与采样参数，避免口径错位。
2. **通用蛋白池 SFT Anchor Replay（护住非酶泛化）**  
   RL 启动时挂载同学 Plan A 通用蛋白训练清单（`--general-manifest` + `--general-shard-root`），开启 `--sft-anchor 0.08–0.12 --general-sft-ratio 0.50`。每步 GRPO 更新同步计算酶与通用结构的掩码 CE 锚定损失，并在 `grpo_train.jsonl` 中持续记录 `sft_general_replay` 与 `kl_k3`。
3. **统一防泄漏与时间盲测边界**  
   - 双方训练与验证池均强制截断至 `release_date <= 2025-07-31`（由 `--max-release-date 2025-07-31` 与 SHA256 清单校验共同保证）。
   - `2025-08` 之后的 **59 个低同源酶家族时间外推盲测集**严格封存，仅用于最终一次性封榜对比（基底 SFT vs. 基底+GRPO vs. 外部基线）。
4. **目录与分支隔离**  
   - 同学基底架构与 SFT 代码位于 `reproduction/v2_enzyme/`；
   - RL 奖励、GRPO 核心与评测代码位于 `ligandchorus/rl_rewards.py`、`ligandchorus/grpo.py` 与 `reproduction/enzyarena_rl/`；
   - 两边共享 `ligandchorus/v2_model.py` 与标准权重字典，不互相修改对方训练循环。

### 3.2 留存备用方案：方案 3（迭代专家蒸馏 / Self-Play RFT）

当出现以下任一条件时，启用方案 3 作为下一代基底联合演进路径：
- 同学计划启动下一代全量基底重训（例如 V3 架构或扩充后的全酶多配体新数据集），希望基底模型从头吸收 RL 发现的高活性突变分布；
- 单轮方案 2 GRPO 在保持 `kl_k3 < 0.05` 约束下指标进入平台期，需要刷新参考策略 $\pi_{\text{ref}}$ 突破探索半径。

**方案 3 预留接口流程**：
1. 用当前已通过四步验收的方案 2 GRPO 策略，对训练池酶结构批量采样 $N=16$ 条候选；
2. 用独立三维回折（`ESMFold` `pLDDT >= 80, scTM >= 0.80`）+ `Mode-B (ESM-1v + SaProt)` + `ThermoMPNN` 联合过滤 Top-1 合成高质量序列，导出标准 JSONL 伪标签集；
3. 同学将精选合成样本以 `5%–10%` 比例混入下一代基底 SFT 训练集重训新基底，随后再次移交给我方运行新一轮方案 2 GRPO。

---

## 四、评判与参考模型训练集分布与酶系偏置审查

为明确奖励信号的有效外推边界与防泄漏前提，下表汇总本方案所用全部评判与参考模型的原始训练分布、数据截止期及酶系覆盖特征（依据各模型原论文与官方模型卡）：

| 模型 | 角色 | 原始训练集与规模 | 数据截止期 | 酶系覆盖与分布特征 | 对本方案的设计约束 |
|---|---|---|---|---|---|
| **ESM-1v** (`650M`) | Mode-B 序列零样本评委 | **UniRef90**（`2020-03` 快照，约 98M 条 90% 聚类代表序列） | `2020-03` | 覆盖全生命域全部 EC 1–7 酶家族；按 90% 序列一致性聚类缓解热门酶过采样，但天然偏向原核生物与大进化家族，孤儿酶信号较弱 | 适合提供跨物种保守性与非线性共进化信号；不单独作为孤儿酶或人工从头酶的唯一判据 |
| **SaProt** (`650M AF2`) | Mode-B 序列+结构零样本评委 | **AlphaFoldDB** 约 `40M` 预测结构（序列 + Foldseek `3Di` 结构字母表联合词表） | `2023`（AFDB v4） | 同样按全生命域自然分布覆盖广泛酶折叠（TIM 桶、Rossmann、α/β 水解酶等），在单链可折叠域上结构上下文极强；无配体原子显式输入，多聚体界面弱于单链域 | 与 ESM-1v 互补提供三维微环境约束；须与 LigandChorus 的配体条件项联用补齐底物/辅因子信息 |
| **ThermoMPNN** | 折叠稳定性软门控 | 骨干为 **ProteinMPNN**（PDB 多链 `2021-08` 前），微调头为 **Megascale cDNA proteolysis**（约 `298` 个小型蛋白域、约 `272k` 点突变） | `2021-08`（骨干）/ `2023`（Megascale） | 微调数据几乎全为 `40–72 aa` 的小型可溶稳定域，天然缺乏大分子多域酶（`250–600 aa`）、金属酶及活性口袋柔性环 | **绝对禁止作无上限正奖励**：高权重会诱导骨架过度刚性化并压低催化柔性；必须严格限制为下界铰链门控 + 上界截断（`stab_cap=0.20`, `stab_token_weight=0.12`） |
| **ESMFold** (`3B`) | 独立第三方三维回折验收器 | 序列骨干 **ESM-2**（UniRef50/90）+ 结构模块（**PDB `2020-05` 前** + AlphaFold2 蒸馏集） | `2020-05`（PDB） | 覆盖经典酶折叠良好；不显式建模配体与金属离子，部分柔性金属酶/大环区 `pLDDT` 偏低 | 仅作**训练外独立结构可折叠性验收**（`scTM / RMSD / pLDDT`），绝不进入训练奖励环，确保三维几何检验独立 |
| **LigandMPNN** | 冻结三维配体编码器 | **PDB `2022-12-16` 前** X-ray / Cryo-EM 复合物（分辨率 `<= 3.5 Å`，含小分子/核酸/金属原子上下文） | `2022-12-16` | 完整涵盖小分子共晶酶与金属配位中心，与 PDB 热门酶家族（激酶、蛋白酶、氧化还原酶、转移酶）分布一致 | 全部 5 个模型的数据截止期均早于 `2025-08`，对 59 家族时间外推盲测集构成严格的零时间泄漏前提 |

---

## 五、防 Reward Hacking 四步独立验收协议

任何一轮全程 Mode-B GRPO 权重在合并入发布分支或提交最终盲测前，必须依次通过以下 4 项硬门槛：

1. **128 未见酶双口径配对评测**（`eval_rl_vs_base.py`）：
   - 在**固定温度**与**严格同多样性（`±0.3 pp` 序列一致性）**两个口径下，Mode-B 非线性分数（`ESM-1v`、`SaProt`）与 `ThermoMPNN` 通过率均高于基底 SFT，且胜率 `> 55%`。
2. **通用 60 非酶结构回归检查**：
   - 使用同学同口径验证脚本测试 60 个非酶结构，整链序列恢复率下降不超过 `0.5 pp`，确认方案 2 的通用池 SFT Replay 未产生灾难性遗忘。
3. **独立三维回折验证**（`eval_esmfold_refold.py`）：
   - 在未见酶上以 `ESMFold`（不参与训练）评测 `scTM`、`backbone RMSD` 与 `pLDDT`，要求 `scTM` 与 `pLDDT` 不劣于基底且高保真折叠率（`scTM >= 0.80 & pLDDT >= 80`）持平或提升（参照 `D04` V2.2-125k 验证结果）。
4. **最终一次性封榜盲测**：
   - 仅当步骤 1–3 全部通过并锁定最终候选模型后，统一开启 `2025-08` 后 59 家族时间外推盲测集完成终评。

---

## 六、RTX 5090 正式运行命令模板（方案 2 + 全程 Mode-B）

> 前置条件：远端新服务器 `universal` 环境；`--init-weights` 指向同学交付的基底权重（同目录含 `protocol.json` 与 `temperature_lock.json`）；`--mode-b-models` 指向本地已缓存的 `ESM-1v` 与 `SaProt` 目录。

```bash
python reproduction/enzyarena_rl/train_grpo.py \
  --dataset-v2 ${LEGACY_ROOT}/enzyme_dataset_v2_20261130/manifests/dataset_v2.json \
  --max-release-date 2025-07-31 \
  --max-residues 512 \
  --init-weights /path/to/base_ckpt/v2_2_last.pt \
  --auto-base-protocol \
  --mode-b-models esm1v=${LEGACY_ROOT}/hf_cache/esm1v_t33_650M_UR90S_1,saprot=${LEGACY_ROOT}/hf_cache/SaProt_650M_AF2 \
  --mode-b-blocks 4 --mode-b-mask-frac 0.25 --mode-b-batch-size 16 --mode-b-fp16 \
  --mode-b-token-adv \
  --thermompnn-dir ${LEGACY_ROOT}/tools/ThermoMPNN \
  --general-manifest /path/to/plan_a/manifest.jsonl \
  --general-sft-ratio 0.50 \
  --out ${LEGACY_ROOT}/enzyarena_grpo_full_modeb_s2 \
  --steps 1200 --save-every 300 --group-size 8 --grad-accum 8 \
  --token-adv-weight 0.80 --zs-token-weight 0.88 --stab-token-weight 0.12 --stab-token-cap 0.20 \
  --stability-floor -0.10 --stability-scale 0.08 \
  --kl-beta 0.08 --sft-anchor 0.10 --lr 1.0e-5 --cosine-lr --seed 2028
```

若服务器上已有预计算的 `thermompnn` 缓存表，也可将 `--thermompnn-dir ...` 替换为 `--wt-marginal-cache ${LEGACY_ROOT}/rl_cache/wt_marginals`，代码会自动复用缓存中的 `thermompnn` 稳定性表，同时保持 `ESM-1v / SaProt` 全程使用 Mode-B 原生逐残基优势。
