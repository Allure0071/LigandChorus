#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/src"
py=/data/lyzhao/envs/e18-py311-torch251/bin/python
export TMPDIR=/data/lyzhao/tmp XDG_CACHE_HOME=/data/lyzhao/cache/xdg PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=GPU-957d9779-4aef-cdfb-db20-658f571e56b3
finish() {
    rc=$?
    echo "$rc" > "$root/training_exit"
    if (( rc != 0 )); then echo FAILED > "$root/status"; fi
}
trap finish EXIT
"$py" -B -c 'import sys,torch;assert sys.prefix=="/data/lyzhao/envs/e18-py311-torch251" and torch.__version__=="2.5.1+cu121"'
echo WAITING_FOR_SPLIT > "$root/status"
while [[ ! -f "$root/selection_exit" ]]; do sleep 30; done
test "$(cat "$root/selection_exit")" = 0
echo WAITING_FOR_GPU > "$root/status"
while [[ -n "$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do sleep 90; done
echo SMOKE > "$root/status"
"$py" -B -u reproduction/two_stage/train.py --split "$root" --out "$root/smoke" --smoke > "$root/smoke_train.log" 2>&1
"$py" -B - "$root/smoke" <<'PY'
import json,sys
from pathlib import Path
import torch
p=Path(sys.argv[1])
for stage,steps in [(1,2),(2,4)]:
    receipt=json.loads((p/f"stage{stage}_complete.json").read_text())
    assert receipt["encoder_bitwise_unchanged"] and set(receipt["optimizer_steps"].values())=={steps}
for f,step in [("stage1_transfer.pt",2),("resume.pt",4)]:
    ck=torch.load(p/f,map_location="cpu",weights_only=False)
    assert ck["global_step"]==step and ck["optimizers"].keys()=={"quota","legacy"}
    for opt in ck["optimizers"].values():
        assert opt["state"] and {int(v["step"]) for v in opt["state"].values()}=={step}
PY
echo TRAIN > "$root/status"
"$py" -B -u reproduction/two_stage/train.py --split "$root" --out "$root/formal" > "$root/train.log" 2>&1 &
pid=$!
echo "$pid" > "$root/train.pid"
wait "$pid"
for phase in calibrate score; do
    echo "$phase" > "$root/status"
    "$py" -B -u reproduction/plan1_formal/run.py "$phase" --out "$root/formal" > "$root/$phase.log" 2>&1
done
echo FINISHED > "$root/status"
