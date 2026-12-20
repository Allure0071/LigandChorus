#!/usr/bin/env bash
# Sequential same-protocol evaluation queue for the five historical base checkpoints.
# Uses only physical GPU 2 (the sole free GPU observed on 2026-12-19).
set -euo pipefail
cd /data_raid2/lyzhao/projects/LigandChorus
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HOME=/data_raid2/lyzhao/home_sandbox
export TMPDIR=/data_raid2/lyzhao/tmp
export XDG_CACHE_HOME=/data_raid2/lyzhao/cache
export TORCH_HOME=/data_raid2/lyzhao/cache/torch
export TRITON_CACHE_DIR=/data_raid2/lyzhao/cache/triton_v42
export TORCHINDUCTOR_CACHE_DIR=/data_raid2/lyzhao/cache/torchinductor_v42
export PROTENIX_ROOT_DIR=/data_raid2/lyzhao/cache/protenix
export LAYERNORM_TYPE=torch
OUT=/data_raid2/lyzhao/base_eval_v41_20261219
PY=/data_raid2/lyzhao/envs/rlpt/bin/python
MODELS="v41_base,v4_pure_base,v4_lightpin_base,v31_base,v3_base"
mkdir -p "$OUT/logs"

echo "[queue $(date '+%F %T %Z')] START calibration other bases"
"$PY" -B -u reproduction/v4_2_eval/calibrate_base_models.py --config configs/base_eval_models.json --models "$MODELS" >> "$OUT/logs/calibrate_other.log" 2>&1
echo "[queue $(date '+%F %T %Z')] DONE calibration; START sequence panels"
"$PY" -B -u reproduction/v4_2_eval/eval_base_sequences.py --config configs/base_eval_models.json --models "$MODELS" >> "$OUT/logs/sequences_other.log" 2>&1
echo "[queue $(date '+%F %T %Z')] DONE sequence panels; START RoadA-WT74"
"$PY" -B -u reproduction/v4_2_eval/eval_base_road_a.py --config configs/base_eval_models.json --models "$MODELS" >> "$OUT/logs/road_a_other.log" 2>&1
echo "[queue $(date '+%F %T %Z')] DONE RoadA-WT74; START Clean-64"
"$PY" -B -u reproduction/v4_2_eval/eval_base_clean64.py --config configs/base_eval_models.json --models "$MODELS" --stage all >> "$OUT/logs/clean64_other.log" 2>&1
echo "[queue $(date '+%F %T %Z')] ALL OTHER BASES COMPLETE"
