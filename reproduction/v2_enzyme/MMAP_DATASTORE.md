# 50k 通用蛋白单文件 `mmap` 极速数据库说明

## 背景与问题
- **全量预加载 (`load_pool`)**：将 50,000 条复合物提前展开为 `xyz_37`、`Y[L, 25, 3]` 等特征张量，常驻内存约 **`~75 GiB`**，在 `64 GiB` 内存主机上会直接 OOM。
- **按需读压缩分片 (`torch.load` / LRU)**：50,000 条样本分布在 ~2,700 个压缩 `.pt` 分片中，随机采样导致高频 `ZIP` 解压、`pickle` 反序列化与 Python **GIL** 争抢，GPU 大量时间空等 CPU。

## 核心方案：单文件 `mmap` + 向量化构特征
1. **拍扁为 6 个紧凑原始数组**（[`build_general_mmap.py`](build_general_mmap.py)）：
   - 每条仅存 `X [L,4,3]`、`S [L]`、`Y [A,3]`、`Y_t [A]`、`residue_mask [L]`、`chain_labels [L]`，平均仅 `~32 KB/条`；
   - 50,000 条顺序写入单个无压缩二进制文件 `general_50k.bin`（总计仅 **`1.59 GiB`**），配偏移索引 `general_50k_meta.npz` 与带 `manifest_sha256` 校验的 `general_50k_meta.json`。
2. **零拷贝读取 + 向量化构特征**：
   - [`train.py`](train.py) 中 `MmapGeneralPool` 通过 `np.memmap(..., mode="r")` 映射文件，按偏移 `np.frombuffer` 切片（`< 0.05 ms`、0 `pickle`、0 GIL，OS 页缓存仅占 `1.59 GiB`）；
   - [`ligandchorus/features.py`](../../ligandchorus/features.py) 将配体近邻索引的 Python `for i in range(L)` 循环向量化（与原逻辑逐比特一致，CPU 构特征提速 ~20×）。

## 使用方法

### 1. 一次性构建 `mmap` 数据库（约 10–13 分钟，仅需单核 CPU）
```bash
python reproduction/v2_enzyme/build_general_mmap.py \
  --dataset /path/to/planA_dataset \
  --out /path/to/general_50k_mmap
```
构建完成后会自动执行 `5/5` 随机样本逐比特一致性校验。

### 2. 训练时一键启用
在 `reproduction/v2_enzyme/train.py` 中添加 `--general-mmap /path/to/general_50k_mmap`（自动校验 `manifest_sha256`）：
```bash
python reproduction/v2_enzyme/train.py \
  --dataset /path/to/planA_dataset \
  --general-mmap /path/to/general_50k_mmap \
  --out /path/to/run_out
```

## 实测对比（62 GiB RAM + RTX 5090）
| 方式 | 内存占用 | 启动耗时 | 冷启动吞吐 (`Step 100–600`) |
| :--- | :---: | :---: | :---: |
| 全量 `load_pool` | `~75 GiB`（OOM） | ~10 min | 无法启动 |
| 按需分片 LRU (`torch.load`) | `~38 GiB` | ~1 min | `1.38 steps/s` |
| **单文件 `mmap` + 向量化** | **OS 页缓存 `1.59 GiB`** | **~10 s** | **`2.73 – 3.07 steps/s`（即时 2×+，随编码器缓存变热继续提升）** |
