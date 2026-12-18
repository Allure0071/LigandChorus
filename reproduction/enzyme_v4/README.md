# Enzyme Dataset V4 · 数据库总览与最终构建验收报告

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

> 最新划分见 [V4.1 数据集](../dataset_v4_1/README.md)。本页记录原池及早期模型使用的数据版本。

**模型对应关系**　原始池对应 V4 Pure / LightPin，配额修订池对应 V4.1 Base 和 V4.1-Potts。V4.1-M5 继承 V4.1 Base 权重。数据集仍称 Enzyme Dataset V4，详见[模型版本对照](../../docs/MODEL_VERSIONS.md)。

**2026-12-14 更新**　[联合配额修订版 quota_v1](QUOTA_V1.md) 已单独验收，保留 38,299 条及全部 12,021 个 C30 家族，C30 和全局 C95 均无超限。以下为 12 月 13 日原版的数据与路径，复现实验请区分版本。

- **版本与定稿日期**：`Enzyme Dataset V4`（`2026-12-13`；严格时间截断 `<= 2025-07-31`）
- **主力训练集（`10` 文件 `MmapPool`，项目存储）**：`${ARCHIVE_ROOT}/v23_mmap_datasets/train_enzyme_v4_pre202508/`（总占盘约 **`1.07 GB`**，[`results/header.json`](results/header.json) 含全部二进制字节数与 `SHA-256`）
- **催化核心真实数据库掩码**：`${ARCHIVE_ROOT}/v23_mmap_datasets/train_enzyme_v4_pre202508/catalytic_cores/catalytic_mask.bin`（`uint8`，`19,923,116` 字节，与 `S.bin` `1:1` 字节对齐；定量统计见 [`results/catalytic_cores_summary.json`](results/catalytic_cores_summary.json)）
- **融合新通用结构测试集（`93` 独立家族）**：`${ARCHIVE_ROOT}/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_panel.jsonl`（配对参考 `_references.jsonl`；全榜 `158` 条含密封 `65` 家族 `EnzBench-Blind` 位于 `test_v4_struct_158_panel.jsonl`；新增 `12` 例明细见 [`results/test_v4_rare12_panel.jsonl`](results/test_v4_rare12_panel.jsonl)）
- **终审量化验收文件**：[`results/dataset_v4_final_audit.json`](results/dataset_v4_final_audit.json)
- **详细方案与前期检索审计**：[`DESIGN_AND_AUDIT.md`](DESIGN_AND_AUDIT.md) · [`../enzyme_v3/README.md`](../enzyme_v3/README.md)

---

## 一、核心成果与相比 V3 的变化

V4 在保持 **V3 原版目录（`train_enzyme_v3_31634` 与 `enzyme_dataset_v3_20261203`）只读不变** 的前提下，完成了实验晶体与 A 级非 Swiss-Prot 酶扩充、**全库 `<= 2025-07-31` 原则性时间清算**、**`EnzBench-CatInpaint-v1` 旁系彻底清零**，以及 **T1 稀缺模态补充测试集与现有通用测试集融合**。

| 维度 | V3 原版训练集 | **V4 严格时间截断训练集（实落）** | 净变化 / 特性 |
|---|---:|---:|---|
| **总训练样本数** | `31,634` | **`39,952`**（V3 留存 `29,473` + V4 新增 `10,479`） | **`+26.3%`**（已剔除 `2,161` 条 V3 隐含超期/碰撞项） |
| **Tier-1 实验全息晶体** | `12,423` | **`15,733`**（权重 `1.0`） | **`+26.6%`** |
| **Tier-2 严档 AlphaFill** | `19,211` | **`24,219`**（V3 留存 + V4 A 级非 Swiss-Prot） | **`+26.1%`**（新 A 级口袋 `pLDDT` 中位数 `94.81`、`local_rmsd 0.3887 Å`、`TCS 0.2041 Å`） |
| **独立 `30%` 酶家族** | `9,092`（统一聚类 `8,915`） | **`12,021`** | **`+34.8%`**（vs 统一聚类基线） |
| **`short_peptide`（短肽）** | `244` | **`1,333`** | **`5.46×`** |
| **`multi_ligand`（多配体）** | `1,567` | **`3,525`** | **`2.25×`** |
| **`covalent`（共价酶）** | `1,450` | **`1,588`** | **`+9.5%`** |
| **`catalytic_metal`（金属）** | `3,325` | **`3,482`** | **`+4.7%`** |
| **`organic_small_mol`** | `25,048` | **`30,024`** | **`+19.9%`** |
| **`post-2025-07-31` 条目与供体** | `887` 显式 + `41` 空日期 + `1,115` T2 供体 | **`0` 条（全库 + 供体均严格 `<= 2025-07-31`）** | **100% 解决时间截断** |
| **`catalytic_mask.bin` 覆盖** | 对齐 `31,634` | **`15,463 / 39,952`（`38.7%`、`39,144` 催化残基）** | **`1:1` 字节对齐 `S.bin`**（`19,923,116 B`） |
| **通用结构测试集** | `T1-Holdout-V3`（`81` 家族） | **`test_v4_general_93`（`93` 独立家族）** | **`EC 7 / 共价 / 短肽 / 多配体` 各补 `3` 个高质量小家族** |

---

## 二、严格时间截断与去重清洗流水账

为满足严格的 `<= 2025-07-31` 原则性时间线，本次基于 **RCSB GraphQL 官方 `initial_release_date`** 对横跨 V3 与 V4 的全部 **`17,339` 个 PDB** 完成逐一定锚（`0` 条缺失）并回填至 `meta.jsonl`：

1. **V3 基线（`31,634` → 严筛保留 `29,473`，剔除 `2,161`）**：
   - `928` 条实为 `> 2025-07-31` 的 Tier-1 晶体（含 `887` 条已知条目与 `41` 条此前空日期实测超期条目）；
   - **`1,175` 条连带失效的 V3 Tier-2**：主因为 V3 Tier-2 中有 **`1,115`** 条使用了 `2025-08` 后新发布 PDB 作为 AlphaFill 配体供体，连同供体受保护或命中 `CatInpaint` 项一并清除；
   - `17` 条在实测序列上命中 `EnzBench-CatInpaint-v1`（`30%–89%`）的 V3 残留条目；
   - `60` 条在最终观测链上命中扩展后 7 套严格保护集（含新 `12` 个测试家族与 `pdb_seqres` 全链，例如 `T2_SP_A6ZZK4` 与 `CATINPAINT_4q0w_A` 的 `31.2%` 远缘命中）的条目。
2. **V4 新增清洁池（`11,038` → 严筛保留 `10,479`，剔除 `559`）**：
   - `96` 条官方发布日期 `> 2025-07-31` 的新 Tier-1 晶体；
   - `27` 条归属或同源于 `12` 个新增测试家族（`T1-RareSupplement-V4`）的条目；
   - `436` 条使用了超期或测试供体的新 Tier-2 条目。

---

## 三、V4 训练集 EC 分布与催化位点掩码实测

### 3.1 EC 1–7 精确计数（`n = 39,952`）

- `EC 1`（氧化还原酶）：`7,066`（`17.7%`）
- `EC 2`（转移酶）：`14,410`（`36.1%`）
- `EC 3`（水解酶）：`12,218`（`30.6%`）
- `EC 4`（裂合酶）：`2,841`（`7.1%`）
- `EC 5`（异构酶）：`1,672`（`4.2%`）
- `EC 6`（连接酶）：`1,568`（`3.9%`）
- `EC 7`（转位酶）：`177`（`0.4%`）

### 3.2 `catalytic_mask.bin` 实测统计

严格沿用零 AI 伪标签的真实数据库 3D 距离复核协议（`BioLiP CSA` + `UniProt reviewed ACT_SITE` + 晶体金属配位 + 共价亲核锚点，`d_vcb <= 8.5 Å` 或 `d_ca <= 9.5 Å` 且仅落于受监督 `loss_mask > 0` 位置）：

- **覆盖条目**：`15,463 / 39,952`（`38.70%`；其中 Tier-1 `7,805 / 15,733`，Tier-2 `7,658 / 24,219`）；
- **分模态覆盖**：`catalytic_metal 2,866`、`organic_small_mol 9,328`、`multi_ligand 1,730`、`covalent 1,362`、`short_peptide 177`；
- **来源命中数**：`uniprot_actsite = 9,338`、`biolip_csa = 4,243`、`crystal_metal_coord = 3,715`、`crystal_covalent_anchor = 1,310`；
- **单酶平均锚定催化残基**：`2.53` 个（合计 `39,144` 个残基）。

---

## 四、融合新通用测试集 `test_v4_general_93`（`93` 独立家族）

由 `81` 家族 `T1-Holdout-V3` 与 `12` 个新增严格 `<= 2025-07-31` 高分辨率稀疏家族（`T1-RareSupplement-V4`）融合而成；全部案例均已按 `--role test` 生成序列盲化 `backbone.pdb`、`e18_input.npz`、`native_eval.npz` 与 `alignment.json`（文件完整性校验 `true`）：

- **总计 `93` 个独立 `30%` 家族分布**：
  - **五大模态**：`organic_small_mol = 20`、`multi_ligand = 20`、`short_peptide = 20`、`covalent = 17`、`catalytic_metal = 16`；
  - **EC 1–7**：`EC 1 = 14`、`EC 2 = 14`、`EC 3 = 15`、`EC 4 = 11`、`EC 5 = 11`、`EC 6 = 10`、`EC 7 = 18`。

**2026-12-14 评测字段勘误。** General-93 统一用字符串 `primary_ec1` 统计。为兼容旧读取器，`ec1` 在 Dev-81 仍为字符串，在 Rare-12 仍为单元素列表。Rare-12 的 `ec_numbers` 只列 RCSB 条目级四段编号，可能涉及多个实体。4NTD、2W9R、3RL4 缺少四段编号，记为 `[]`，保留原主类。

[4QBB](https://www.rcsb.org/structure/4QBB) 的主类由 2 更正为 3。[3GS2](https://www.rcsb.org/structure/3GS2) 和 [5W7Y](https://www.rcsb.org/structure/5W7Y) 的 PDB 与 UniProt 注释分别支持不同大类，沿用 Dev-81 的 6 和 3。未改变样本、顺序或训练集。下表按主类计数，Dev-81 与 Rare-12 分开报告。

| 评测集 | EC 1 | EC 2 | EC 3 | EC 4 | EC 5 | EC 6 | EC 7 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev-81 | 12 | 12 | 11 | 10 | 11 | 10 | 15 | 81 |
| Rare-12 | 2 | 2 | 4 | 1 | 0 | 0 | 3 | 12 |
| General-93 | 14 | 14 | 15 | 11 | 11 | 10 | 18 | 93 |

### 新增 `12` 个 `T1-RareSupplement-V4` 测试案例明细

| 分类桶 | PDB | 模态 | EC1 (`ec_numbers`) | 配体 CCD | 分辨率 (Å) | 官方发布日期 | 方法 |
|---|---|---|---|---|---:|---|---|
| **EC 7** | `1w2l` | `covalent` | `7` (`1.9.3.1, 7.1.1.9`) | `HEC` | `1.30` | `2005-01-19` | X-ray |
| **EC 7** | `8wkd` | `short_peptide` | `7` (`2.1.1.86, 7.2.1.4`) | `PEP_6aa` | `1.98` | `2025-01-15` | X-ray |
| **EC 7** | `8bee` | `short_peptide` | `7` (`7.1.1.2`) | `PEP_7aa` | `2.04` | `2023-01-11` | EM |
| **共价** | `4qbb` | `covalent` | `3` (`3.4.22.46`) | `E69` | `1.60` | `2014-11-05` | X-ray |
| **共价** | `4ntd` | `covalent` | `1` | `FAD` | `1.60` | `2014-03-05` | X-ray |
| **共价** | `1cv8` | `covalent` | `3` (`3.4.22.48`) | `E64` | `1.75` | `1998-10-14` | X-ray |
| **短肽** | `1mfg` | `short_peptide` | `2` (`2.7.10.1`) | `PEP_9aa` | `1.25` | `2003-01-21` | X-ray |
| **短肽** | `2pie` | `short_peptide` | `2` (`2.3.2.27`) | `PEP_7aa` | `1.35` | `2007-12-11` | X-ray |
| **短肽** | `2w9r` | `short_peptide` | `1` | `PEP_11aa` | `1.70` | `2009-04-28` | X-ray |
| **多配体** | `8bf3` | `multi_ligand` | `3` (`3.1.1.73`) | `XYP` | `1.19` | `2022-11-30` | X-ray |
| **多配体** | `4yzx` | `multi_ligand` | `4` (`4.2.2.2`) | `ADA+CA` | `1.25` | `2015-12-23` | X-ray |
| **多配体** | `3rl4` | `multi_ligand` | `3` | `5GP+MN` | `1.29` | `2011-08-10` | X-ray |

---

## 五、终审独立核验结果与复现脚本清单

对落盘的 `S.bin` 解码全部 **`55,569` 条长度 `>= 30 aa` 观测链**执行独立终审：
- **7 套严格保护集 3-mode MMseqs2（`30%/80%`）泄漏数**（`EnzBench-Blind` + `EnzBench-Dev` + `T1-RareSupplement-V4` + `EnzBench-CatInpaint-v1` + `val_v3_novel_fam` + `val128` + `test140`）：**`0`**；
- **`val_v3_in_family`（`200` 条）3-mode MMseqs2（`95%/80%`）泄漏数**：**`0`**；
- **超期（`> 2025-07-31`）与空日期 Tier-1**：**`0` / `0`**；**超期或受保护供体 Tier-2**：**`0` / `0`**。

### 复现脚本目录（`scripts/`）

1. Stage 1 枚举与清单导出：[`stage1_enumerate_v3plus.py`](scripts/stage1_enumerate_v3plus.py) · [`emit_v4_manifests.py`](scripts/emit_v4_manifests.py)
2. Stage 2A 新 Tier-1 晶体构建与缺口补位：[`stage2_build_tier1_v4.py`](scripts/stage2_build_tier1_v4.py) · [`promote_t1_backups_v4.py`](scripts/promote_t1_backups_v4.py)
3. Stage 2B 零泄漏供体匹配、AFDB v6 拉取与严档 AlphaFill 移植：[`prep_v4_t2_donors.py`](scripts/prep_v4_t2_donors.py) · [`download_afdb_v6.py`](scripts/download_afdb_v6.py) · [`stage2_alphafill_local_v4.py`](scripts/stage2_alphafill_local_v4.py)
4. Stage 4 预切分复检：[`stage4_verify_v4_presplit.py`](scripts/stage4_verify_v4_presplit.py)
5. Stage 5 日期定锚、测试融合、`MmapPool` 打包、催化核掩码与终审：[`stage5_build_t1_test_and_dates.py`](scripts/stage5_build_t1_test_and_dates.py) · [`stage5_pack_v4_mmap.py`](scripts/stage5_pack_v4_mmap.py) · [`build_train_v4_catalytic_cores.py`](scripts/build_train_v4_catalytic_cores.py) · [`stage5_final_audit_v4.py`](scripts/stage5_final_audit_v4.py)
