# V4.2 Base training (General 150k → Enzyme 60k)

This directory holds the executable V4.2 adaptation of the verified V4.1 Base trainers.

## Fixed changes relative to V4.1 Base

| Item | V4.1 Base | V4.2 Base |
|---|---:|---:|
| Stage-1 General steps | 125,000 | **150,000** |
| Stage-2 Enzyme steps | 55,000 (30,000 + 25,000) | **60,000 (30,000 + 30,000)** |
| General training pool | old Plan A 48,485 | **General V4.1 Cap 12, 62,166** |
| General replay inside Stage 2 | old Plan A | **General V4.1 Cap 12** |
| Enzyme training rows | raw quota_v1 38,299 | **Enzyme V4.1 Train 37,956** (38,299 raw pool filtered by `train_indices.npy`) |
| Training-time validation | `val_v3` 294 | **`V4.1-val.1` 343** (in-family 186 + novel-family 157) |

Architecture, loss, optimizer, batch size, warmup, learning rates, masking, balanced weighting,
catalyst pinning probabilities, random seeds and save cadence are inherited from the V4.1 run.
Stage 2 keeps Phase 2A at 30,000 steps, so Phase 2B is 30,000 steps under the new 60,000 total.
Blind-65 is never loaded. Old val128 and val_v3 auto-evaluation are not run by the V4.2 trainers.

## Files

- `../../configs/v4_2_training.json`: complete executable run configuration and frozen data fingerprints.
- `run_v4_2.py`: preflight validation and serial two-stage controller; writes `status.json`, `chain.log`, `code_manifest.json`, `final_summary.json`.
- `train_v4_2_stage1.py`: V4.2 Stage-1 trainer, forked from the verified V3 Stage-1 script.
- `train_v4_2_stage2.py`: V4.2 Stage-2 trainer, forked from the verified V4-Data Stage-2 script; adds new validation, the 37,956-row train subset, checkpoint provenance, atomic periodic resume and optional `--resume`.
- `v41_validation.py`: merges the frozen `V4.1-val.1` manifest with pocket annotations from the V4 detailed metadata and builds CPU features.
- `train_v3_stage2_v31.py`: unchanged copy of the Stage-2 loss module imported by the trainer (original SHA-256 `9e47e9497fbf792bf57dfc2d9e604f9fcca8ab806781f88172a30f0390d8d478`).

## Run on `.60`

Use the personal `rlpt` interpreter and personal repo checkout:

```bash
cd <repo-root>
PY=<rlpt-python>

# Read-only hash/index preflight
"$PY" -B -u reproduction/v4_2/run_v4_2.py --config configs/v4_2_training.json --preflight-only

# Ordered two-stage chain in background
setsid nohup "$PY" -B -u reproduction/v4_2/run_v4_2.py \
  --config configs/v4_2_training.json \
  > <run-root>.launch.log 2>&1 < /dev/null &
```

Default archive name: `v42_20261218`.
- `status.json`: chain state and per-stage PID/log/return code/checkpoint digest.
- `stage1_general/train.log`, `val_v41_curve.json`, `protocol.json`, `stage1_final_report.json`, `stage1_last.pt`.
- `stage2_enzyme/train.log`, `val_v41_curve.json`, `protocol.json`, `train_summary.json`, `v4_2_stage2_last.pt`.
- Stage 2 starts only when Stage 1 returns 0 with matching `steps=150000`, `encoder_bitwise_unchanged=true`, checkpoint digest in final report, and valid `protocol.json`; it receives the Stage-1 checkpoint SHA-256 via `--expected-stage1-sha`.

Restart from a periodic checkpoint (manual, after stopping the old chain/process):

```bash
# Stage 1: append --steps 150000 --resume ... plus the same data/validation options as status.json's recorded command
# Stage 2: append --resume to the recorded Stage-2 command (resume.pt is saved every 5,000 steps; Stage 1 saves every 5,000).
```

`resume.pt.tmp` is atomically replaced into `resume.pt` in Stage 2. Stage 1 uses the inherited atomic resume path.

## Verified smoke run (2026-12-18 08:51:02–08:51:40 UTC)

An 8-step two-stage smoke used the actual General V4.1 / Enzyme V4.1 subset / V4.1-val.1 loaders, validation on a 6-record subset (3 in-family + 3 novel-family), GPU 2. Both stages exited 0, each with `encoder_bitwise_unchanged=True`, Stage 2 received the Stage-1 checkpoint SHA-256, and its `dataset_raw_count=38299`, `dataset_train_count=64` smoke subset (full config is 37956) with `val_version=V4.1-val.1`. Smoke artifacts were removed after the pass; formal run is separate at archive `v42_20261218`.
