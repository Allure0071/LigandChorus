# V3-Potts · Caliby-v5 动态边联合训练与 Scheme E 验证

本目录实现并验证 **Caliby-v5 `GraphPottsHead` + 成对复合伪对数似然（Pairwise Composite Pseudo-Log-Likelihood）** 与 **LigandChorus 多轮并行解码器** 的融合方案。

## 为什么做这一版

前期冻结探针对照（见 [v31_scheme_c](../v31_scheme_c/README.md)）表明，仅在冻结编码器的静态边上拟合孤立二元组残差会过拟合训练集且无法跨家族泛化。本方案改为：

1. 直接基于 Decoder 最后一层交互后的节点表征 `h_V` 与动态更新边 `h_E` 构建 `GraphPottsHead`（`factor` 低秩分解 + 零和规范 + 互选对称化，限定近邻 `k_potts=24`）。
2. 在 V4 严格同源配额训练集 `train_enzyme_v4_pre202508_quota_v1`（38,299 条酶 + `20%` 催化核心锚定）与 `25%` 通用蛋白上，联调优化 `seq_loss + 0.25 * kl_non_shell + 0.50 * potts_composite_loss`。
3. 同一份重训权重可直接在推理时横向比较三种解码机制：
   - **Mode A（Unary 3+1）**：原版多轮并行单点抽样（检验训练期 Potts 辅助监督是否免费增强表征）。
   - **Mode D（Caliby 1-shot DLMC）**：1 次前向产出全图 `(h, J)` 后执行 100–150 sweeps 并行 DLMC（检验纯二阶 Potts 能否替代多轮迭代）。
   - **Mode E（Scheme E · Multi-Round GNN + In-Round Potts-DLMC）**：保留 `3+1` 多轮非线性 GNN 重建高阶协同环境，同时在每轮待填集合内运行 20 步短程 DLMC 消除同轮成对冲突。

## 运行命令（`.60` RTX 5090）

Smoke 核验：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
/data_raid2/lyzhao/envs/rlpt/bin/python \
reproduction/v3_potts/train_v3_stage2_potts.py \
--out /data_raid2/lyzhao/v33_potts_20261214_smoke --gpu-id 2 --smoke
```

全量 55,000 步训练：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
HOME=/data_raid2/lyzhao/home_sandbox TMPDIR=/data_raid2/lyzhao/tmp \
nohup /data_raid2/lyzhao/envs/rlpt/bin/python -u \
reproduction/v3_potts/train_v3_stage2_potts.py \
--out /data_raid2/lyzhao/v33_potts_20261214 --gpu-id 2 \
> /data_raid2/lyzhao/v33_potts_20261214/train.log 2>&1 &
```

### 叠加实验：Decoder 内配体适配器复用（`--adapter-reuse-layers`）

可在同一套 `GraphPottsHead` 训练框架上叠加序列条件化的深层配体再查询（缓存静态 `(K, V, h_sum)`、按层独立零初始化 `LayerNorm + gate`），形成干净消融阶梯 `V4-Base → +GraphPotts (Scheme E) → +Adapter-Reuse (1,3,5)`：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
HOME=/data_raid2/lyzhao/home_sandbox TMPDIR=/data_raid2/lyzhao/tmp \
nohup /data_raid2/lyzhao/envs/rlpt/bin/python -u \
reproduction/v3_potts/train_v3_stage2_potts.py \
--out /data_raid2/lyzhao/v33_potts_reuse_20261214 --gpu-id 2 \
--adapter-reuse-layers 1,3,5 \
> /data_raid2/lyzhao/v33_potts_reuse_20261214/train.log 2>&1 &
```
