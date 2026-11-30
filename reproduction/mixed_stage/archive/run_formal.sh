#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/data_raid/yxhuang/ligandchorus_mixed_20261129"
REPO="$ROOT/repo"
DATASET="/data_raid/yxhuang/ligandchorus_planA_dataset_20261129"
OUT="$ROOT/formal"
LOGDIR="$ROOT/formal_logs"
PY="/data/lyzhao/envs/e18-py311-torch251/bin/python"

mkdir -p "$LOGDIR"
echo $$ > "$LOGDIR/pipeline.pid"

on_exit() {
    rc=$?
    echo "$rc" > "$LOGDIR/exit_code"
    if [ "$rc" -ne 0 ]; then
        echo "failed($rc)" > "$LOGDIR/status"
    fi
    echo "[$(date -Iseconds)] Pipeline exited with code $rc" >> "$LOGDIR/pipeline.log"
}
trap on_exit EXIT

echo "[$(date -Iseconds)] Starting Plan A paired 80/20 mixed pipeline on GPU 0" >> "$LOGDIR/pipeline.log"
echo "training" > "$LOGDIR/status"

RESUME_FLAG=""
if [ -f "$OUT/resume.pt" ]; then
    RESUME_FLAG="--resume"
    echo "[$(date -Iseconds)] Found existing resume.pt; resuming training" >> "$LOGDIR/pipeline.log"
fi

"$PY" -B -u "$REPO/reproduction/mixed_stage/train.py" \
    --dataset "$DATASET" \
    --out "$OUT" \
    --steps 125000 \
    --validate-every 5000 \
    --checkpoint-every 1000 \
    --log-every 100 \
    --milestones 25000,50000,75000,100000,125000 \
    --cache-gb 20 \
    $RESUME_FLAG >> "$LOGDIR/train.log" 2>&1

echo "[$(date -Iseconds)] Training completed; starting calibrate" >> "$LOGDIR/pipeline.log"
echo "calibrating" > "$LOGDIR/status"

"$PY" -B -u "$REPO/reproduction/mixed_stage/eval.py" calibrate \
    --dataset "$DATASET" \
    --out "$OUT" >> "$LOGDIR/calibrate.log" 2>&1

echo "[$(date -Iseconds)] Calibration completed; starting 140-structure score" >> "$LOGDIR/pipeline.log"
echo "scoring" > "$LOGDIR/status"

"$PY" -B -u "$REPO/reproduction/mixed_stage/eval.py" score \
    --dataset "$DATASET" \
    --out "$OUT" >> "$LOGDIR/score.log" 2>&1

echo "completed" > "$LOGDIR/status"
echo "[$(date -Iseconds)] Full pipeline (train -> calibrate -> score) completed!" >> "$LOGDIR/pipeline.log"
