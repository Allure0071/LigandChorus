"""End-to-end smoke, exact --resume, encoder-freeze integrity, clean-residual gate, calibrate, and score check for V2.2 + Enzyme Dataset V2."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PYTHON = sys.executable
DATASET_PLANA = Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129")
DATASET_V2 = Path("/data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json")
SMOKE_ROOT = Path("/data_raid/yxhuang/ligandchorus_v2_20261130/smoke_v2_2")


def run_cmd(cmd):
    print("  RUN:", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True)

    full_dir = SMOKE_ROOT / "v2_ds_full"
    res_dir = SMOKE_ROOT / "v2_ds_resumed"
    train_py = REPO / "reproduction/v2_enzyme/train.py"
    eval_py = REPO / "reproduction/v2_enzyme/eval.py"

    common = [
        PYTHON, "-B", "-u", train_py,
        "--dataset", DATASET_PLANA,
        "--enzyme-dataset-v2", DATASET_V2,
        "--v2-max-release-date", "2025-07-31",
        "--smoke", "--smoke-steps", "5", "--smoke-val-every", "2",
    ]

    print("[1/3] Running V2.2 (clean-residual zero-init gated VCB + frozen encoder + 1-shot + Enzyme Dataset V2 7,741) smoke + exact --resume...", flush=True)
    run_cmd(common + ["--out", full_dir])
    run_cmd(common + ["--out", res_dir, "--stop-after", "3"])
    run_cmd(common + ["--out", res_dir, "--resume"])

    fl = read_jsonl(full_dir / "train.jsonl")
    rl = read_jsonl(res_dir / "train.jsonl")
    assert len(fl) == len(rl) == 5
    for a, b in zip(fl, rl):
        assert a["batch_keys"] == b["batch_keys"], f"Batch keys mismatch at step {a['global_step']}"
        assert a["cumulative_draws"] == b["cumulative_draws"]
        assert abs(a["loss"] - b["loss"]) < 1e-4, (a["global_step"], a["loss"], b["loss"])

    wa = torch.load(full_dir / "v2_last.pt", map_location="cpu", weights_only=True)
    wb = torch.load(res_dir / "v2_last.pt", map_location="cpu", weights_only=True)
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=1e-4, atol=1e-4)
    assert "vcb_gate" in wa and "self_seq_norm.weight" not in wa, "Clean-residual parameter structure mismatch!"
    assert "edge_updates.0.gate" in wa, "Zero-init edge gate missing!"

    tc = json.loads((full_dir / "training_complete.json").read_text(encoding="utf-8"))
    proto = json.loads((full_dir / "protocol.json").read_text(encoding="utf-8"))
    assert tc["encoder_bitwise_unchanged"] is True, "Frozen encoder was modified!"
    assert proto["clean_residual"] is True and proto["decoder_dropout"] == 0.0
    assert proto["remask_train"] is False and proto["anisotropic_mask"] is False
    assert proto["enzyme_source"]["kind"] == "enzyme_dataset_v2"
    assert proto["enzyme_source"]["count"] == 7741
    print(f"  PASS: clean_residual=True, encoder_bitwise_unchanged=True, count=7741, peak_vram={max(r['peak_vram_gb'] for r in fl):.2f} GB, exact --resume verified!", flush=True)

    print("[2/3] Running V2.2 calibrate --smoke ...", flush=True)
    run_cmd([PYTHON, "-B", "-u", eval_py, "calibrate", "--dataset", DATASET_PLANA, "--out", full_dir, "--smoke"])

    print("[3/3] Running V2.2 score --smoke ...", flush=True)
    run_cmd([PYTHON, "-B", "-u", eval_py, "score", "--dataset", DATASET_PLANA, "--out", full_dir, "--smoke"])
    print("\nALL V2.2 + ENZYME DATASET V2 SMOKE, FREEZE, CLEAN-RESIDUAL, RESUME, CALIBRATE & SCORE CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
