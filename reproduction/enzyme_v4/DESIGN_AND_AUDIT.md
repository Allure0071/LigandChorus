# Enzyme Dataset V4 · 正式构建方案与工程规程

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

- **最终交付报告与实落指标**：[`README.md`](README.md) · [`results/dataset_v4_final_audit.json`](results/dataset_v4_final_audit.json)
- **上游实测元数据依据**：[`results/audit_summary.json`](results/audit_summary.json) · [`results/stage1_v3plus_enumeration_summary.json`](results/stage1_v3plus_enumeration_summary.json) · [`results/v4_presplit_summary.json`](results/v4_presplit_summary.json)
- **前置基线文档**：[`../enzyme_v3/README.md`](../enzyme_v3/README.md)

---

## 一、定位与格式兼容边界

**Enzyme Dataset V4** 在 `Enzyme Dataset V3`（`31,634` 条）基础上，补回 V3 工程实现遗漏的短肽/共价/多配体/新实验晶体，纳入 **A 级已证实蛋白存在或 BRENDA 收录的非 Swiss-Prot 酶**，并执行全库 + 供体 **`<= 2025-07-31`** 原则性时间截断。构建优先序固定为：**结构与配体质量第一 > 家族广度与数据量第二 > 模态与 EC 类别短板倾斜第三**。

V4 全程保持与既有训练、后训练和催化位点锚定管线的二进制及模式兼容：

1. **单样本 NPZ 模式**：严格保持 6 键格式 `X` (`[L, 4, 3]` N/CA/C/O)、`S` (`[L]` `int64`)、`residue_mask` (`[L]`)、`chain_labels` (`[L]`)、`Y` (`[M, 3]`)、`Y_t` (`[M]` 原子序数)，`allow_pickle=False`。
2. **最终打包格式**：10 文件 `MmapPool` + `meta.jsonl` + 1:1 残基字节对齐的 `catalytic_mask.bin`（`uint8 [total_L]`）。
3. **只读保护**：既有 `train_enzyme_v3_31634` 保持只读不变。

---

## 二、既有基线遗漏短板与时间线清算说明

### 2.1 V3 工程实现遗漏短板（已通过 V3 构建源码确认）

V3 设计协议已放开多配体、共价与短肽，实际数量偏低来自构建阶段的四处工程限制：
1. **短肽仅 `244`**：V3 脚本读取 `BioLiP.txt.gz` 时硬编码跳过了 `PEPTIDE` 配体行（`47,518` 条肽行含 `5,391` 个酶 PDB 被直接忽略），且未接入 `Propedia 26`；
2. **共价仅 `1,450`**：未并入 `CovPDB 2.0` 的 `4,993` 个实验共价酶 PDB 与 `PLINDER` 过滤放行后的共价条；
3. **新实验晶体未纳全**：`CROWN` / `SPINDR` / `HiQBind` / `OpenPLBind` 未用于索引补充，且大分子复合物统一沿用 `total_L <= 2048`；
4. **Tier-2 仅取 Swiss-Prot**：未覆盖同样具有直接蛋白存在证据（`existence:1`）或 `BRENDA` 收录的 A 级非 Swiss-Prot 酶。

### 2.2 原则性时间清算（全库与供体严格 `<= 2025-07-31`）

原 V3 `train_enzyme_v3_31634` 未按 `release_date` 截断，包含 `887` 条显式 `post-2025-07-31` 晶体、`41` 条空日期实查超期晶体，以及 `1,115` 条使用 `post-2025-07-31` PDB 作供体的 V3 Tier-2 条目。为守住绝对时间界线并确保与 `EnzBench-Blind` 的绝对公平，V4 通过 RCSB GraphQL 官方 `initial_release_date` 完成全部 `17,339` 个 PDB 定锚，在 Stage 5 打包阶段将所有超期晶体及其连带 Tier-2 供体全部从 V4 训练集清除（终审 `post-2025-07-31 = 0`）。

---

## 三、数据准入来源与明确拒绝项

所有新增结构坚持 **100% 真实酶（EC 1–7，经 SIFTS `pdb_chain_enzyme.tsv.gz` 或 UniProt EC 确认）+ 100% 可信三维配体（0 Apo、0 刚性对接坐标）**。

### 3.1 准入来源与 Stage 1 实测入选规模

在完成全量元数据交叉与保护集 3-mode MMseqs2 隔离、并严格执行联合同源配额（`95%/80% <= 2`、`30%/80% cap = 10`，优先占用 V3 既有槽位）后的 Stage 1 实测入选规模如下：

1. **新增 Tier-1 实验晶体（入选 `6,432` 条，回源原始未能量最小化 RCSB/PDBe mmCIF）**
   - **来源并集**：`PLINDER 2026-09` 干净全息系统 + **短肽并集**（`BioLiP2 PEPTIDE ∪ Propedia 26 3–30 aa`，原始净新含酶 PDB 达 `7,646`）+ `CovPDB 2.0 Experimental`（`4,993` 含酶共价 PDB）+ `CROWN_HQ` / `SPINDR` / `HiQBind` / `OpenPLBind`。上述外部索引仅用于 PDB/链/共价与配体定位，三维坐标全部回源原始实验 mmCIF。
   - **Stage 1 实测模态分布（`6,432` 条）**：`organic_small_mol 2,445`、`multi_ligand 2,012`、`short_peptide 1,631`、`covalent 343`、`catalytic_metal 1`；`EC 1..7 = 995 / 2,279 / 2,289 / 320 / 193 / 192 / 164`；`CROWN_HQ = 2,156`；新增独立 `30%` 家族 `1,841` 个。
2. **新增 Tier-2 A 级非 Swiss-Prot（`cap = 10` 入选 `12,995` 条，供体命中 `9,505` 条）**
   - **准入检索条件**：UniProt `reviewed:false`（TrEMBL）∩ `ec:*` ∩ `alphafolddb` ∩ 序列长度 `80–800 aa` ∩ 无任意 PDB 实验条目 ∩ (`existence:1` 已证实蛋白水平存在 **OR** `xref:brenda` 酶数据库收录)。
   - **结构与配体生成方式**：拉取 **AFDB v6** 单体骨架，仅以**我方零泄漏 Tier-1 实验全息 NPZ** 作为供体执行本地严档 AlphaFill Kabsch SVD 移植。

### 3.2 明确拒绝项与技术依据

| 候选来源 / 方案 | 实测 / 一手依据 | 决策结论 |
|---|---|---|
| `SKiD` / `UniKineG` / `ESIBank` / `BioLiP3` 计算分支 | 配体位姿分别源自 GNINA、AutoDock Vina 1.2.6 与 Vina-GPU 2.0 刚性/半柔性对接 | **拒绝** |
| `CovPDB 2.0 AF3` | 全量 `3,109` UniProt 中仅 `1,032` 为酶；过严谨置信门禁仅剩 `175` 行（`152` 蛋白） | **拒绝** |
| `SAIR` | 主要覆盖约 `5,149` 个独特蛋白，Co-folding 合成位姿且含大量非酶靶点 | **拒绝** |
| **B 级非 Swiss-Prot（无 `existence:1`/BRENDA）** | 同源标注质量与实验酶学依据较弱 | **拒绝** |
| **`>2048 aa` 大蛋白多链裁剪** | 切链可能破坏活性口袋跨链二聚界面与几何训练一致性 | **拒绝**（保持 `total_L <= 2048` 零裁剪） |

---

## 四、7 套保护集隔离与质量门禁

1. **严格隔离边界（7 套严格保护集 3-mode MMseqs2 `30%/80% = 0` + `val_v3_in_family 95%/80% = 0`）**：
   - 包括 `EnzBench-Blind`（65 家族）、`EnzBench-Dev`（81 家族）、**`T1-RareSupplement-V4`（12 家族）**、`EnzBench-CatInpaint-v1`（48 家族）、`val_v3_novel_fam`（94）、`val128`、`test140` 以及 `val_v3_in_family`（200）。
2. **Tier-1 晶体门禁（`stage2_build_tier1_v4.py`）**：
   - `gemmi` 组装体构建（`total_L > 2048` 退回 `asym_unit`，仍超长或 `< 80` 淘汰）；剔除结晶缓冲盐与水；短肽 `[p0-3, p0+3]` 写入 `Y/Y_t` 并移出 `X/S`；回退非聚合物配体时同步修正 `actual_modality`；全部通过 `structure_to_feature_dict` + `load_record(allow_pickle=False)`。
3. **Tier-2 本地严档 AlphaFill 门禁（`stage2_alphafill_local_v4.py`）**：
   - `local_rmsd <= 1.0 Å`（`>=6` 对齐 `Cα`，单金属 `>=4`）、`TCS <= 0.64 Å`、口袋平均 AFDB `pLDDT >= 85.0`、天然侧链 `< 5.0 Å` 接触门禁。

---

## 五、最终落盘与测试融合方案执行摘要

Stage 2 + Stage 4 预切分阶段共实现 `11,038` 条清洁新增 NPZ（Tier-1 `4,379` + Tier-2 A 级 `6,659`，口袋 `pLDDT` 中位数 `94.81`、`local_rmsd` 中位数 `0.3887 Å`、`TCS` 中位数 `0.2041 Å`）。

随后在 Stage 5 执行最终拍板方案：
1. **严格清除全部 `> 2025-07-31` 晶体与供体**（`t1_post = 0`、`t2_post_donor = 0`）；
2. **彻底清除既有 V3 中与 `EnzBench-CatInpaint-v1` 同源的旁系及其供体**；
3. **切出 `12` 个高质量新增稀疏小家族（`EC 7 / 共价 / 短肽 / 多配体` 各 3 个）并与 `81` 家族 `T1-Holdout-V3` 融合为 `test_v4_general_93`**；
4. 流式打包 `39,952` 条最终 V4 训练集（`12,021` 个 `30%` 家族）、生成 1:1 对齐的 `catalytic_mask.bin`，并通过全库 `55,569` 条实测链 7 套保护集 0% 泄漏终审（完整数据表见 [`README.md`](README.md)）。
