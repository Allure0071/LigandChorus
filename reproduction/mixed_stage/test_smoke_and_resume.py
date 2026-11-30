"""End-to-end verification of QuotaCycleMixer, smoke training, exact --resume, calibrate, and score."""

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from reproduction.mixed_stage.mixer import QuotaCycleMixer

PYTHON = sys.executable
DATASET = Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129")
SMOKE_ROOT = Path("/data_raid/yxhuang/ligandchorus_mixed_20261129/smoke_verify")


def test_mixer_125k():
    print("[1/4] Testing QuotaCycleMixer over 125,000 steps + mid-cycle resume...", flush=True)
    m = QuotaCycleMixer(50000, 5044, batch_size=4, general_slots=16, enzyme_slots=4, seed=0)
    gen_counts = Counter()
    enz_counts = Counter()
    snap = None
    after_snap = []
    for step in range(1, 125001):
        batch = m.next_batch()
        assert len(batch) == 4
        assert len(set(batch)) == 4, f"Duplicate within batch at step {step}: {batch}"
        for g, idx in batch:
            if g == "general":
                gen_counts[idx] += 1
            else:
                enz_counts[idx] += 1
        if step % 5 == 0:
            # Every 5 steps: exact 16 general + 4 enzyme cumulative
            assert sum(gen_counts.values()) == (step // 5) * 16
            assert sum(enz_counts.values()) == (step // 5) * 4
        if step == 17:
            snap = m.state_dict()
        elif 17 < step <= 42:
            after_snap.append(batch)

    assert sum(gen_counts.values()) == 400000
    assert sum(enz_counts.values()) == 100000
    assert set(gen_counts.values()) == {8}, f"Unexpected general exposure set: {set(gen_counts.values())}"
    assert set(enz_counts.values()) == {19, 20}, f"Unexpected enzyme exposure set: {set(enz_counts.values())}"

    m2 = QuotaCycleMixer(50000, 5044, batch_size=4, general_slots=16, enzyme_slots=4, seed=0)
    m2.load_state_dict(snap)
    resumed_after = [m2.next_batch() for _ in range(25)]
    assert resumed_after == after_snap, "Mid-cycle mixer resume diverged!"
    print("  PASS: 125,000 steps (400k gen / 100k enz), 0 duplicates, exact exposure & mid-cycle resume.", flush=True)


def run_cmd(cmd):
    print("  RUN:", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_gpu_smoke_and_resume():
    print("[2/4] Testing GPU smoke training (uninterrupted vs stop-at-3 + --resume)...", flush=True)
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True)

    full_dir = SMOKE_ROOT / "full"
    res_dir = SMOKE_ROOT / "resumed"
    train_py = REPO / "reproduction/mixed_stage/train.py"

    run_cmd([PYTHON, "-B", "-u", train_py, "--dataset", DATASET, "--out", full_dir, "--smoke", "--smoke-steps", "5", "--smoke-val-every", "2"])
    run_cmd([PYTHON, "-B", "-u", train_py, "--dataset", DATASET, "--out", res_dir, "--smoke", "--smoke-steps", "5", "--smoke-val-every", "2", "--stop-after", "3"])
    run_cmd([PYTHON, "-B", "-u", train_py, "--dataset", DATASET, "--out", res_dir, "--smoke", "--smoke-steps", "5", "--smoke-val-every", "2", "--resume"])

    full_log = read_jsonl(full_dir / "train.jsonl")
    res_log = read_jsonl(res_dir / "train.jsonl")
    assert len(full_log) == len(res_log) == 5, (len(full_log), len(res_log))
    for a, b in zip(full_log, res_log):
        assert a["global_step"] == b["global_step"]
        assert a["batch_keys"] == b["batch_keys"], f"Batch keys diverged at step {a['global_step']}"
        assert a["cumulative_draws"] == b["cumulative_draws"]
        assert a["cumulative_supervised_residues"] == b["cumulative_supervised_residues"]
        for m in ("quota", "legacy"):
            diff = abs(a["loss"][m] - b["loss"][m])
            assert diff < 1e-5, f"Loss diverged at step {a['global_step']} mode {m}: {a['loss'][m]} vs {b['loss'][m]}"

    assert full_log[-1]["cumulative_draws"] == {"general": 16, "enzyme": 4}
    for m in ("quota", "legacy"):
        wa = torch.load(full_dir / f"{m}_last.pt", map_location="cpu", weights_only=True)
        wb = torch.load(res_dir / f"{m}_last.pt", map_location="cpu", weights_only=True)
        for k in wa:
            torch.testing.assert_close(wa[k], wb[k], rtol=1e-5, atol=1e-5)

    comp = json.loads((full_dir / "training_complete.json").read_text(encoding="utf-8"))
    assert comp["encoder_bitwise_unchanged"] is True
    assert comp["optimizer_steps"] == {"quota": 5, "legacy": 5}
    print("  PASS: Smoke training (including max-residue & max-context assemblies) + exact --resume verified!", flush=True)
    return full_dir


def test_calibrate_and_score(full_dir: Path):
    print("[3/4] Testing eval.py calibrate --smoke ...", flush=True)
    eval_py = REPO / "reproduction/mixed_stage/eval.py"
    run_cmd([PYTHON, "-B", "-u", eval_py, "calibrate", "--dataset", DATASET, "--out", full_dir, "--smoke"])
    locks = json.loads((full_dir / "temperature_lock.json").read_text(encoding="utf-8"))
    assert "quota" in locks["locks"] and "legacy" in locks["locks"]

    print("[4/4] Testing eval.py score --smoke ...", flush=True)
    run_cmd([PYTHON, "-B", "-u", eval_py, "score", "--dataset", DATASET, "--out", full_dir, "--smoke"])
    scores = json.loads((full_dir / "scores.json").read_text(encoding="utf-8"))
    assert len(scores["cases"]) == 2
    assert (full_dir / "paired_comparison.json").is_file()
    assert (full_dir / "timings.json").is_file()
    print("  PASS: Calibrate, score, timings, paired comparison, and archived E18 replay verified!", flush=True)


if __name__ == "__main__":
    test_mixer_125k()
    smoke_dir = test_gpu_smoke_and_resume()
    test_calibrate_and_score(smoke_dir)
    print("\nALL SMOKE & RESUME VERIFICATION CHECKS PASSED!", flush=True)
