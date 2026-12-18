# LigandChorus V2.2-125k 正式底座衔接与 Mode-B 强化学习方案

> **Archive / 历史归档** · [Docs / 文档目录](../../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

- **文档编号**：`enzyarena_rl/docs/02`（对应大创总索引 `01.006`）
- **编制日期**：2026-12-02
- **前置基线**：
  - 监督底座：同学 `origin/v2.2-clean-residual` 分支的 **V2.2 干净残差正式版（125,000 步）**
  - 强化学习基线：我方 `origin/cloud@758af29` 锁定的 **RL v1.2** 配方（128 未见酶严格同多样性 `±0.24 pp` 下三评委全胜 V2.1-40k Base）

---

## 一、核心路线结论

正式强化学习采用 **“底座无缝切换 + 两阶段混合升级（Stage-A Mode-A 热启 → Stage-B Mode-B 非线性精调）+ 独立三维重折叠终验”** 路线：
1. **零重复预计算**：现有 7,741 酶 Mode-A 缓存（`${LEGACY_ROOT}/rl_cache/wt_marginals/`，`284 MB`）仅依赖野生型骨架与序列，与监督底座版本无关，可直接复用。
2. **先热启再精调**：用 Mode-A RL v1.2（~20 分钟）把 V2.2-125k 快速推入高进化适应度 + 高稳定性的策略流域；随后切入 **Mode-B（整条候选序列非线性前向打分）** 补齐一阶加性近似忽略的位点上位性交互（epistasis），同时保留 Mode-A 逐残基基线压低梯度方差。
3. **重折叠独立验收 + 密封盲测红线**：在 128 验证集上锁定同多样性配对温度并通过独立三维重折叠（`scTM / scRMSD / pocket-RMSD`）检验后，再一次性启封 **140 冻结测试集** 与 **59 家族 post-2025-08 时间外推新酶盲测集**。

---

## 二、与同学 V2.2-125k 正式底座的自然衔接清单

### 1. 代码级兼容性核查（已逐行核对 `origin/v2.2-clean-residual@4a8e0b3` 差异）

对照 `git diff origin/main..origin/v2.2-clean-residual -- ligandchorus/v2_model.py`，同学的 V2.2 干净残差改造包含 3 处与 GRPO 模块直接相关的接口变化，合入 `cloud` 后按以下清单一次对齐即可 100% 兼容 V2.1 与 V2.2 双版本权重：

| 检查项 | V2.2 改动详情 | 对 RL 的影响与精准适配方式 |
|---|---|---|
| **1. `clean_residual` 与零初始化门控** | 移除 `self_seq_norm`，新增 `vcb_gate` 与 `edge_updates.*.gate`（`EdgeUpdateLayer(..., zero_init=True)`） | 更新 `train_grpo.py` 的 `load_ligandchorus_checkpoint()`：从权重字典自动推断 `clean_residual = ("vcb_gate" in state or "edge_updates.0.gate" in state or "self_seq_norm.weight" not in state)` 与 `decoder_dropout = float(proto.get("decoder_dropout", 0.0 if clean_residual else 0.1))`，传入 `build_v2_model(...)` |
| **2. `decoder_dropout=0.0`** | V2.2 原生关闭解码器 Dropout | 对 GRPO 天然利好：$\pi_\theta = \pi_{\text{ref}}$ 时无 Dropout 引起的假 KL 偏移；`prepare_policy_for_grpo()` 保持原逻辑不变（冻结 `encoder.*`，保留 `vcb_gate`、`edge_updates.*.gate` 与解码器层全部可训练） |
| **3. `sample_v2` 默认参数变更** | V2.2 将 `sample_v2` 默认值改为 `rounds=1, refine_rounds=0, shell_bonus=0.0`，而 125k 正式训练以 **`4-pass (rounds=3, refine_rounds=1, shell_bonus=0.00)`** 为主解码配置 | 在 `grpo.py`、`train_grpo.py` 与 `eval_rl_vs_base.py` 中显式透传 `--rounds 3 --refine-rounds 1 --shell-bonus 0.0` 及 V2.2 校准锁定温度（读取 `v2_2_formal125k/temperature_lock.json`），杜绝隐式依赖 `sample_v2` 默认值 |

### 2. 分支合并与资产交接顺序
1. 同学完成 `v2_2_formal125k` 完训、自动温度校准与 140 冻结测试集评测，并将结果提交至 `v2.2-clean-residual`（或合并至 `main`）。
2. 我方在本地执行 `git merge` 将 V2.2 干净残差底座合入 `cloud`，按上表完成 `load_ligandchorus_checkpoint()` 与显式解码参数适配，并补充 1 条 **V2.2 `clean_residual=True` 检查点加载 + `k3 KL == 0` + 反向梯度流单元测试**（单测增至 `10/10`）。
3. 在服务器 `${LEGACY_ROOT}/enzyarena_grpo_v22_formal/` 中备份一份不可变的 `v2_2_formal125k` 锁定权重快照（记录 SHA-256 与 `temperature_lock.json`），不修改同学 `${WORK_ROOT}/` 目录中的任何原文件。

---

## 三、从 Mode-A 升级到 Mode-B 的第一性原理与具体算法设计

### 1. 为什么正式阶段必须升级 Mode-B？

Mode-A 查表本质上是野生型序列 $x^{\text{wt}}$ 邻域的**一阶加性泰勒展开**：
$$S_{\text{Mode-A}}(x) = \sum_{i \in M(x)} \left[\log P_{\text{PLM}}(x_i \mid x^{\text{wt}}) - \log P_{\text{PLM}}(x_i^{\text{wt}} \mid x^{\text{wt}})\right]$$
在 1–10 点局部突变时一阶近似误差很小；但在逆折叠全链生成（突变率 ~45–50%，350 aa 酶约 160 个同时突变）时，二阶及高阶**上位性交互项（epistasis）**不可忽略：
- **空间碰撞与互补堆积**：相邻两位点单独替换为大侧链均可接受，但同时替换会引发空间位阻冲突；反之“一大一小”互补互换在 Mode-A 中可能被低估。
- **静电网络与催化微环境**：盐桥（如 `D/E–K/R`）协同互换、活性口袋氢键网络重构与金属配位二壳层耦合，必须把整条候选序列 $x$ 作为条件上下文送入语言模型前向才能感知。

### 2. 两阶段混合强化学习方案（保留低方差 + 注入上位性）

如果直接从零开始用纯序列级 Mode-B 跑 GRPO，会重新落入 Run 1 已暴露的 **$O(\sqrt{L})$ 信用分配高方差陷阱**。因此正式版采用两阶段串联 + 双层混合优势：

```mermaid
flowchart LR
    BASE["V2.2-125k 正式锁定底座<br>clean_residual=True · 4-pass sb=0.00"] --> SA

    subgraph SA["Stage-A：Mode-A RL v1.2 快速热启 (~20 分钟 · GPU 1)"]
        A1["复用 7,741 酶 [L,20] 缓存<br>zs=0.88 / stab=0.12 · token_adv=0.80<br>floor=-0.10 · kl_beta=0.08 · 1,600 轨迹"]
    end

    subgraph SB["Stage-B：Mode-B 非线性整序精调 (~2–3 小时 · GPU 1)"]
        B1["策略采样 G=8~12 条完整候选序列"]
        B2["在线 fp16 非线性整序前向打分<br>ESM-1v (650M) + SaProt (650M)<br>整序条件上下文 / 口袋加权随机掩码 PLL"]
        B3["混合双层优势构造<br>A_{i,j} = α_tok · a^{Mode-A}_{i,j} + α_seq · A^{Mode-B}_{i}<br>(α_tok=0.55, α_seq=0.45)"]
        B4["局部护栏 + 结构锚定<br>ThermoMPNN 铰链底线 + 催化位点留存<br>+ 冻结 V2.2-125k 原始 π_ref k3 KL (β=0.10)"]
        B1 --> B2 --> B3
        B4 --> B3
    end

    SA -->|"热启权重 (π_ref 仍锚定原始 V2.2-125k)"| SB
    SB --> VAL["128 酶双口径验证 + 独立 3D 重折叠<br>同多样性 ≤ ±0.3 pp · scTM / scRMSD / pocket-RMSD"]
    VAL -->|"验证锁死后一次性启封"| BLIND["140 冻结测试集 + 59 家族时间外推盲测集"]
```

### 3. Mode-B 三个关键技术细节

#### (1) `ESM-1v` 与 `SaProt` 的高效非线性打分（避免 $O(G \cdot L)$ 算力爆炸）
对一条 350 aa 候选序列做完整逐位 masked marginal 需要 350 次前向，12 条候选就要 4,200 次前向，训练期不可行。Mode-B 采用两级精确替代：
- **训练期主打分 — 整序条件对数似然 + 口袋优先随机掩码 PLL（Pocket-Weighted Stochastic PLL）**：
  - **分量一（单次整序前向，$O(G)$）**：直接将整条生成序列 $x^{(g)}$ 送入 `ESM-1v` 与 `SaProt`（`SaProt` 结构词元仍绑定原始 3D 骨架 Foldseek 字符，确保结构条件对齐），计算整链上下文条件下的平均 log-prob 相对参考变化。单条序列仅需 **1 次** fp16 前向，全部 $G=8$ 条候选可打包成一个 micro-batch，在 V100 32 GB 上耗时仅 **~0.15–0.25 s/步**。
  - **分量二（口袋/突变焦点随机掩码 $K=8$ 批前向，可选精调增强）**：为消除无掩码前向的自信息拷贝偏差（`ESM-1v` 输入包含自身氨基酸 token），对每条候选按 **50% 活性口袋位点 + 50% 非口袋突变位点** 构造 4 组不重叠随机掩码（每组掩蔽 ~15% 残基，参考 BERT/ESM 伪似然无偏估计），4 次 batched 前向即可在**完全屏蔽自身 token 泄漏**的前提下获得全链上下文条件下的真实上位性伪对数似然（Masked PLL）：
    $$S_{\text{Mode-B}}^{\text{PLL}}(x) = \frac{1}{|\mathcal{M}|} \sum_{m=1}^{M_{\text{blk}}} \sum_{i \in \mathcal{B}_m} \log P_{\text{PLM}}\!\left(x_i \mid x_{\setminus \mathcal{B}_m}\right)$$
  - **推荐默认**：Stage-B 训练直接采用 **`M_blk = 4` 块掩码（每块 15%，优先覆盖催化与活性口袋）的 Masked PLL**——既彻底杜绝无掩码前向的自拷贝漏洞，又把每次前向次数从 $L \approx 350$ 压到常数 **4 次**，提速 **~85 倍**。

#### (2) 混合双层优势公式（防方差回潮）
$$A_{g,j}^{\text{Mode-B}} = \alpha_{\text{tok}} \cdot \tilde{a}_{g,j}^{\text{Mode-A}} + \alpha_{\text{seq}} \cdot \tilde{A}_{g}^{\text{Mode-B}}$$
- $\tilde{a}_{g,j}^{\text{Mode-A}}$：来自 7,741 酶 Mode-A 缓存的组内零均值逐残基优势（保持 `zs=0.88 / stab=0.12`），精准定位单残基好坏，消除 $O(\sqrt{L})$ 噪声；
- $\tilde{A}_{g}^{\text{Mode-B}}$：来自在线 `ESM-1v + SaProt` 块掩码 PLL 共识秩 + `ThermoMPNN` 铰链稳定性门控 + 催化/口袋留存 + $\pi_{\text{ref}}$ 配体条件似然的组内标准化序列优势，专门把“单点好但组合冲突”的坏上位性序列压下去，把“协同互补”的序列推上来；
- 权重建议：`α_tok = 0.55, α_seq = 0.45`，KL 锚点 $\pi_{\text{ref}}$ **始终锁定为原始未 RL 的 V2.2-125k 权重**（不漂移到 Stage-A 权重，防止两阶段累计偏离配体几何），`kl_beta = 0.10`，`lr = 8e-6` Cosine 衰减，`steps = 800–1,200`（`grad_accum = 8`，`G = 8–12`）。

#### (3) `ThermoMPNN` 边界与独立三维重折叠验证
- `ThermoMPNN` 本质是野生型 3D 骨架上的局部 $\Delta\Delta G$ 预测头，在全链 50% 突变下属于快速局部护栏，不能替代全原子/主链重折叠；
- 因此 Stage-B **训练内循环**保留 `ThermoMPNN` 铰链门控 + $\pi_{\text{ref}}$ 配体条件结构似然做毫秒级护栏，而**验证集锁定与终局盲测**必须引入**独立三维结构重折叠器**（按服务器现有可用环境优先选用 `ESMFold` 或 `${TOOLS_ROOT}/AlphaFold2` / `AlphaFold3` 单序列/快速模式，避免与 `ESM-1v / SaProt / LigandMPNN` 同源打分），定量汇报：
  - **`scTM`**（自洽 TM-score，目标中位 $\ge 0.80$）
  - **`scRMSD`**（全链自洽 Cα-RMSD，目标中位 $\le 2.0\text{ \AA}$）
  - **`pocket-RMSD`**（活性口袋局部骨架 Cα-RMSD，衡量底物结合构象保真度）
  - **`pLDDT`**（重折叠局部置信度）

---

## 四、GPU 1（V100 32 GB）显存与耗时预算

| 阶段 | 常驻显存估算 | 步数 / 规模 | 预计耗时（GPU 1 V100） |
|---|---|---|---:|
| **Stage-A（Mode-A RL v1.2 热启）** | `~2.5 GB`（仅 LigandChorus V2.2 策略 + 参考） | 1,600 轨迹（200 次更新，`G=12`） | **~18–22 分钟** |
| **Stage-B（Mode-B 块掩码 PLL 精调）** | `~7–10 GB`（V2.2 + `ESM-1v fp16` 1.3 GB + `SaProt fp16` 1.3 GB + 激活） | 800–1,200 轨迹（100–150 次更新，`G=8`, `M_blk=4`） | **~1.5–2.5 小时** |
| **128 酶双口径评测（Mode-A + Mode-B 精确整序）** | `~6 GB` | 128 酶 × 10 条（Base vs Stage-A vs Stage-B） | **~15–25 分钟** |
| **独立三维重折叠验证（128 酶代表子集 / 59 盲测集）** | 按重折叠器而定（12–24 GB） | 每酶 Top-1 或 3 条代表序列 | **~1–2 小时** |

> 显存完全在单张 V100 32 GB 安全区间内，且不干扰 GPU 0；训练时通过 `max_len` 过滤或自动滑窗（现有 `ESMZeroShotScorer` 已内置 `1022/512` 滑窗）防止超长酶 OOM。

---

## 五、验收标准与一次性盲测启封红线

1. **验证集锁定门槛（128 未见酶）**：
   - 必须同时报告**固定锁定温度**与**严格同多样性对照（口袋与整链多样性偏差均 $\le \pm 0.30\text{ pp}$）**；
   - 在严格同多样性口径下，Stage-B 需相对 V2.2-125k 原始 Base 实现 **Mode-B 非线性 `ESM-1v`、`SaProt`、`ThermoMPNN` 三项同步净胜**，且独立重折叠 `scTM / scRMSD / pocket-RMSD` 不弱于或优于 Base，同时不发生口袋恢复率显著塌陷。
2. **盲测红线（严格一次性启封）**：
   - 在 128 验证集彻底锁定最终权重文件（记录 SHA-256）与配对温度之前，**绝不触碰 140 冻结测试集（用于 RL 评测）与 59 家族 post-2025-08 时间外推新酶集**；
   - 锁死后再对 **V2.2-125k Base vs Stage-A (RL v1.2) vs Stage-B (Mode-B)** 做一次性三方盲测对照并归档至 `results/R04`（`v2_2_125k_modeb_blind_summary.json`）。
