# 酶数据集 V2：清洗扩充训练集（8,487）与时间外推测试集（59 家族）

> **Archive / 历史归档** · [Docs / 文档目录](../../docs/README.md) · Historical scope / 数据与结论按原评测范围解读

本目录归档 **LigandChorus 酶数据集 V2** 的构造代码、统一加载接口、零泄漏审计证据与使用说明。所有结构化 NPZ、盲测输入与原始 mmCIF 存放在实验服务器 `${LEGACY_ROOT}/enzyme_dataset_v2_20261130/`（总计 1.7 GB），与冻结的 Plan A 数据集（`${WORK_ROOT}/ligandchorus_planA_dataset_20261129/`）完全独立、只读兼容。

---

## 一、新数据集在哪（服务器资产路径）

服务器根目录：`${LEGACY_ROOT}/enzyme_dataset_v2_20261130/`

```text
${LEGACY_ROOT}/enzyme_dataset_v2_20261130/
├── manifests/
│   ├── dataset_v2.json                             # 总描述符（含路径与全部 SHA-256）
│   ├── train_enzyme_v2.jsonl                       # 8,487 条训练结构清单（RecordStore 直接可读）
│   ├── train_enzyme_v2_targets.jsonl               # 8,487 条目标监督链（chain_labels）
│   ├── train_enzyme_v2_metadata.jsonl              # 8,487 条完整元数据（EC/化学分层/配体/口袋/发布日期）
│   ├── new_temporal_enzyme_test_panel.jsonl        # 59 个新时间外推酶测试家族面板
│   ├── new_temporal_enzyme_test_references.jsonl   # 59 例官方 benchmark.py 格式评分参考
│   ├── homology_audit.json                         # 双层三模式 MMseqs2 零泄漏审计结果
│   ├── curation_summary_v2.json                    # 完整筛选漏斗与统计汇总
│   ├── v2_compat_and_obs2obs_audit.json            # V2 虚拟 Cβ 壳层兼容性与全链互查记录
│   └── sha256.txt                                  # 全部 7 份核心清单的 SHA-256 锁定文件
├── npz/                                            # 8,487 个统一格式压缩 NPZ（<pdb>_<asm>.npz）
└── new_test/
    ├── cases/<pdb>/                                # 59 套四模型通用盲化输入
    │   ├── backbone.pdb                            # 蛋白全盲化为 GLY(N,CA,C,O)，主配体位于 L:1
    │   ├── e18_input.npz                           # 序列全盲化为 GLY(S=5) 的 LigandChorus 输入
    │   └── alignment.json                          # 链顺序、目标链与残基编号映射
    └── mmcif/<pdb>.cif.gz                          # 59 例原始 mmCIF 留档
```

---

## 二、新数据集是什么

### 1. 清洗扩充版酶训练集：`train_enzyme_v2`（8,487 独立 PDB）

替代旧版 5,044 组装体（3,570 PDB），与 Plan A 冻结的 50,000 通用蛋白池组合后，80/20 混合训练总规模为 **58,487 条**（50,000 通用 + 8,487 酶，PDB 零重叠）。

- **规模与去冗余**：从 53,243 个与 50k 通用池及全部评估集 PDB 互斥的合格酶中，经 30% 同源隔离得 **51,444 个独立 PDB（4,092 个 30% 簇）**，再按 **单 PDB 最多 1 个生物组装体、EC 1–3 每簇上限 3 / EC 4–7 每簇上限 4（优先不同配体 CCD 与 M-CSA 催化注释）** 抽样，经 `gemmi` 组装体与侧链接触重建及事后 observed 序列复核，最终封板 **8,487 个独立 PDB（3,768 个 30% 簇、3,073,729 个有效监督残基）**。
- **四源构成**：存量未用池新挖掘 **5,761** + `2022-12-17..2025-07-31` 新酶 **1,542** + `>=2025-08-01` 非测试家族新酶 **745** + 旧 5,044 精选 **439**（X-ray 7,970 + Cryo-EM 517，中位分辨率 **1.93 Å**）。
- **化学分层（按实际 NPZ `Y_t` 原子序数标定）**：
  - `organic_ligand`：**7,083 条（83.5%）**（如 FAD, ADP, ATP, HEM, NAD, SAH, SAM, COA, PLP 与单糖底物）
  - `catalytic_metal_only`：**1,053 条（12.4%）**（100% BioLiP2 认证且满足 `≥2` 个侧链 N/O/S 原子 `≤3.0 Å` 配位）
  - `functional_inorganic`：**351 条（4.1%）**（100% BioLiP2 认证，如 `SF4`, `FES`, `PO4`, `SO4`, `POP`, `WO4`, `BEF`, `OXY` 等真实底物/辅因子）
- **配体上下文统一**：**6,658 条**单指定生物配体 + **1,829 条**主配体配对 `≤5 Å` 邻近催化金属（`MG/ZN/MN/CA/FE...`），**0 条表面结晶缓冲盐**，**0 条零接触样本**，组装体长度严格限制在 **`80–2,048`**（中位 506），目标酶链限 **`80–800`**。
- **EC 1–7 全覆盖（主标签 / 多标签）**：
  - EC 1: `1,549 / 1,549` · EC 2: `2,708 / 2,763` · EC 3: `2,677 / 2,811` · EC 4: `703 / 809` · EC 5: `383 / 459` · EC 6: `360 / 403` · EC 7: `107 / 140`（旧 4,027 集 EC 7 为 0）。

### 2. 基线零泄漏时间外推酶测试集：`new_temporal_enzyme_test`（59 独立新家族）

专为与 **LigandMPNN（≤2022-12-16）、LASErMPNN（`ligandmpnn_split`）、PIPPack（2024）、ADFLIP v1（2025-07）** 公平对比构建：

- **发布时间**：全部 **2025-08-06 至 2026-11-25**（X-ray 41 + Cryo-EM 18，最大组装体 1,898 残基，中位侧链口袋 14 残基）。
- **化学分层**：**46 个有机配体**（核心子面板）+ **3 个功能无机分子** + **10 个催化金属中心**；覆盖 EC 1–6（`8 / 21 / 21 / 2 / 3 / 4`；唯一 EC 7 候选 `24vc` 因事后 observed 序列 30.2% 命中历史训练集已严格剔除）。
- **解析验证**：59/59 通过 `benchmark.py` 参考格式、E18 盲化 NPZ、`gemmi` 盲化 `backbone.pdb` 与官方 LigandMPNN `parse_PDB`。
- **零泄漏审计**：见 [audit/homology_audit.json](audit/homology_audit.json)——在 canonical 层与事后 observed 3D 全组装体链上，对 **434,254 条** `<=2025-07-31` 历史序列库、测试内跨 PDB 自比、以及训练集对 `128 验证 + 140 旧测试 + 59 新测试` 在 MMseqs2 30%/80% `cov-mode 0 / 1 / 2` 下全部为 **0 / 0 / 0** 命中。
  - 注：若用全量 8,487 训练自家模型，因其中含 745 条 `2025-08` 后非测试家族酶，对自家模型应报告“后期发布的新家族留出测试（0% 家族泄漏）”；如需严格时间前训练，通过下述 `max_release_date="2025-07-31"` 参数即可直接切出 7,742 条时间前子集。

### 3. 与 V2 新架构（`commit dbfb539`）的兼容性实测

在 V2 源码 `virtual_cb_geometry(cb_cutoff=6.5, cos_min=-0.1, ca_cutoff=5.0)` 上全量实测：
- 训练集 **8,487/8,487（100%）** 与新测试集 **59/59（100%）** 均具非空活性壳层、**0 非有限几何**；
- 虚拟 Cβ 壳层对天然侧链 `<5 Å` 口袋平均召回率：有机层 **84.04%**、催化金属层 **83.87%**、功能无机层 **82.15%**、新测试集 **83.70%**（精确率 78.28%）。

---

## 三、怎么用

### 1. 校验数据完整性与零泄漏断言

```bash
# 本地离线校验（无需服务器，核对 audit/ 中的 SHA-256 与零泄漏计数）
python reproduction/enzyme_dataset_v2/verify.py

# 服务器端全量校验（逐文件核验全部 7 份 manifest SHA-256、8,487 个 NPZ 与 59 套测试目录）
python reproduction/enzyme_dataset_v2/verify.py \
  --data-dir ${LEGACY_ROOT}/enzyme_dataset_v2_20261130
```

### 2. 在 Python / 训练脚本中加载新数据集（推荐直接用 `loader.py`）

`reproduction/enzyme_dataset_v2/loader.py` 封装了 SHA-256 校验与常用子集切分，返回值直接兼容 `ligandchorus.train.training_features()`：

```python
from pathlib import Path
from ligandchorus.train import training_features
from reproduction.enzyme_dataset_v2.loader import load_v2_enzyme_pool, load_v2_temporal_test

DS_V2 = Path("${LEGACY_ROOT}/enzyme_dataset_v2_20261130/manifests/dataset_v2.json")

# 1) 全量 8,487 酶训练集（有机 + 功能无机 + 催化金属）
store, entries, labels_by_key, meta_by_key = load_v2_enzyme_pool(DS_V2)

# 2) 纯有机配体子集（7,083 条，用于与全量 8,487 做配对消融）
store_org, entries_org, labels_org, _ = load_v2_enzyme_pool(DS_V2, strata=("organic_ligand",))

# 3) 严格时间前子集（7,742 条，全部 <= 2025-07-31 发布）
store_pre, entries_pre, labels_pre, _ = load_v2_enzyme_pool(DS_V2, max_release_date="2025-07-31")

# 逐条构建模型输入特征（与 V1 / V2 完全通用的 6 数组接口）
feat = training_features(store, entries[0], labels_by_key[entries[0]["key"]])

# 加载 59 家族时间外推测试集（或传 strata=("organic_ligand",) 取 46 例纯有机子面板）
panel, refs = load_v2_temporal_test(DS_V2)
```

### 3. 接入 `reproduction/v2_enzyme/train.py` 或 `reproduction/mixed_stage/train.py` 的改动要点

现行训练脚本默认硬编码了 Plan A 的 `5044` 截断上限（`targeted_training_entries(..., 5044)` 与 `assert len(enzyme_entries) == 5044`）。接入 V2 数据集时只需修改数据载入段：

1. 通用 50k 池与 128 验证集继续从 Plan A 冻结目录 `${WORK_ROOT}/ligandchorus_planA_dataset_20261129/` 加载并保留原 SHA-256；
2. 酶池改由 `load_v2_enzyme_pool(dataset_v2_json, ...)` 加载（内部已设置 `limit=None`），使用独立的 `RecordStore(enzyme_manifest)`；
3. 校验 `{r["pdb_id"].lower() for r in general_entries}.isdisjoint(r["pdb_id"].lower() for r in enzyme_entries)`（已确保为 `True`），并将子集过滤条件与 `dataset_v2.json` SHA-256 写入 `protocol.json`。

### 4. 在 59 例新时间外推测试集上统一评测四套模型

每套测试案例目录 `${LEGACY_ROOT}/enzyme_dataset_v2_20261130/new_test/cases/<pdb>/` 已同时备齐：
- **LigandMPNN / LASErMPNN / ADFLIP** 共享的序列盲化 `backbone.pdb` + `alignment.json`；
- **LigandChorus（E18 / V2）** 直接可读的序列盲化 `e18_input.npz`。

各模型按 `alignment.json` 中的 `target_chain` 输出归一化 JSONL 预测后，直接调用官方评分脚本：

```bash
python -m ligandchorus.benchmark \
  --references ${LEGACY_ROOT}/enzyme_dataset_v2_20261130/manifests/new_temporal_enzyme_test_references.jsonl \
  --e18 pred_e18.jsonl \
  --ligandmpnn pred_ligandmpnn.jsonl \
  --lasermpnn pred_lasermpnn.jsonl \
  --adflip pred_adflip.jsonl \
  --samples 10 \
  --output temporal_test_v2_scores.json
```

---

## 四、归档文件索引

- [loader.py](loader.py)：v2 酶训练集（含化学分层 / 时间截断过滤）与 59 家族测试集统一加载器
- [verify.py](verify.py)：离线与服务器端 SHA-256 + 零泄漏自动核验脚本
- [scripts/stage2_curate_and_isolate.py](scripts/stage2_curate_and_isolate.py)：元数据/BioLiP2 过滤、全历史三模式 MMseqs2 隔离与多样性簇上限抽样
- [scripts/build_mmcif_records.py](scripts/build_mmcif_records.py)：RCSB/PDBe 双镜像下载与 `gemmi` 生物组装体 → NPZ/盲测 PDB 重建器
- [scripts/stage3c_finalize_and_verify.py](scripts/stage3c_finalize_and_verify.py)：全量 `training_features()` 验证、事后 observed 序列三模式审计与 SHA-256 封板
- [audit/](audit/)：`dataset_v2.json`、`homology_audit.json`、`curation_summary_v2.json`、`v2_compat_and_obs2obs_audit.json`、`v2_biological_breakdown.json`、`sha256.txt`
