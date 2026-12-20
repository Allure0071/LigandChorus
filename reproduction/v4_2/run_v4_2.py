#!/usr/bin/env python3
"""Validate frozen V4.1 data and run V4.2 Base Stage 1 -> Stage 2 serially.

The controller snapshots its config and code hashes, checks data fingerprints,
pins one physical GPU, and writes `status.json` and `chain.log`. Stage 2 starts
only after Stage 1 exits with code 0 and its checkpoint/report pass validation.
Run with the rlpt interpreter on the compute server.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "v4_2_training.json"
PYTHON_RLPT = Path("/data_raid2/lyzhao/envs/rlpt/bin/python")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def count_lines(path: Path) -> int:
    with Path(path).open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def available_ram_gib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def gpu_status(gpu_id: int) -> dict:
    out = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu_id),
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    fields = [part.strip() for part in out.split(",")]
    return {
        "name": fields[0],
        "memory_used_mib": int(float(fields[1])),
        "memory_total_mib": int(float(fields[2])),
        "utilization_pct": int(float(fields[3])),
        "temperature_c": int(float(fields[4])),
    }


def wait_gpu_free(gpu_id: int, max_used_mib: int, timeout_s: int = 180) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        status = gpu_status(gpu_id)
        if status["memory_used_mib"] <= max_used_mib:
            return status
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU {gpu_id} still uses {status['memory_used_mib']} MiB after {timeout_s}s")
        time.sleep(5)


def command_args(options: dict) -> list[str]:
    args = []
    for key, value in options.items():
        if value is None:
            continue
        args.extend(["--" + key.replace("_", "-"), str(value)])
    return args


class Chain:
    def __init__(self, cfg: dict, run_dir: Path, cfg_source: Path, smoke: bool):
        self.cfg = cfg
        self.run_dir = run_dir
        self.cfg_source = cfg_source
        self.smoke = smoke
        self.chain_log = run_dir / "chain.log"
        self.status_path = run_dir / "status.json"
        self.status = {
            "chain": "V4.2 Base two-stage serial training",
            "state": "starting",
            "smoke": smoke,
            "started_at": now(),
            "updated_at": now(),
            "run_dir": str(run_dir),
            "config_snapshot": str(run_dir / "config.snapshot.json"),
            "stages": {},
        }

    def log(self, message: str) -> None:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        if self.chain_log.parent.exists():
            with self.chain_log.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def update(self, **fields) -> None:
        self.status.update(fields)
        self.status["updated_at"] = now()
        write_json(self.status_path, self.status)
        self.log("status: " + json.dumps({k: fields[k] for k in fields if k != "cmd"}, ensure_ascii=False))

    def verify_inputs(self) -> dict:
        fp = self.cfg["fingerprints"]
        stage1 = self.cfg["stage1"]
        stage2 = self.cfg["stage2"]
        validation = self.cfg["validation"]
        general = Path(stage1["general_mmap"]).resolve()
        if general != Path("/data_raid2/lyzhao/v23_mmap_datasets/general_v41_cap12"):
            raise ValueError(f"general_v41 does not resolve to cap12: {general}")
        header = json.loads((general / "header.json").read_text(encoding="utf-8"))
        if int(header["count"]) != int(fp["general_count"]):
            raise ValueError(f"General count {header['count']} != expected {fp['general_count']}")
        checks = [
            (general / "header.json", fp["general_header_sha256"]),
            (Path(stage1["general_mmap"]) / "meta.jsonl", fp["general_meta_sha256"]),
            (Path(stage2["train_indices"]), fp["train_indices_sha256"]),
            (Path(stage2["train_indices"]).parent / "val_indices.npy", fp["val_indices_sha256"]),
            (Path(validation["manifest"]), fp["val_manifest_sha256"]),
            (Path(validation["detail_metadata"]), fp["val_detail_metadata_sha256"]),
            (Path(stage2["dataset_dir"]) / "S.bin", stage2["expected_s_sha"]),
            (Path(stage2["dataset_dir"]) / "catalytic_cores" / "catalytic_mask.bin", stage2["expected_cat_sha"]),
            (Path(fp["encoder_weights"]), fp["encoder_sha256"]),
        ]
        for path, expected in checks:
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
            self.log(f"SHA-256 OK {path} {actual[:16]}...")

        raw_meta = Path(stage2["dataset_dir"]) / "meta.jsonl"
        raw_count = count_lines(raw_meta)
        if raw_count != int(fp["enzyme_raw_count"]):
            raise ValueError(f"enzyme raw pool rows {raw_count} != {fp['enzyme_raw_count']}")
        train_idx = np.load(stage2["train_indices"])
        val_idx = np.load(Path(stage2["train_indices"]).parent / "val_indices.npy")
        if train_idx.ndim != 1 or val_idx.ndim != 1:
            raise ValueError("train/val indices must be 1-D")
        if len(np.unique(train_idx)) != len(train_idx) or len(np.unique(val_idx)) != len(val_idx):
            raise ValueError("duplicate indices in train/val split")
        if len(np.intersect1d(train_idx, val_idx)) != 0:
            raise ValueError("train/val index overlap")
        union = np.union1d(train_idx, val_idx)
        if len(union) != raw_count or int(union[0]) != 0 or int(union[-1]) != raw_count - 1:
            raise ValueError("train+val indices do not exactly cover the raw pool")
        if (len(train_idx), len(val_idx)) != (int(fp["enzyme_train_count"]), int(fp["val_count"])):
            raise ValueError(f"unexpected split sizes: train={len(train_idx)} val={len(val_idx)}")

        val_rows = [json.loads(line) for line in Path(validation["manifest"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        subset_counts = {name: sum(row["val_subset"] == name for row in val_rows) for name in ("in_family", "novel_family")}
        if len(val_rows) != int(fp["val_count"]) or subset_counts != {"in_family": fp["in_family"], "novel_family": fp["novel_family"]}:
            raise ValueError(f"unexpected V4.1-val.1 composition: {len(val_rows)} {subset_counts}")
        if len({row["key"] for row in val_rows}) != len(val_rows):
            raise ValueError("duplicate keys in val manifest")
        return {
            "general_count": int(header["count"]),
            "enzyme_raw_count": raw_count,
            "enzyme_train_count": int(len(train_idx)),
            "val_count": int(len(val_idx)),
            "val_subsets": subset_counts,
        }

    def run_stage(self, name: str, cmd: list[str], log_path: Path, env: dict) -> int:
        self.log(f"{name} command: " + " ".join(cmd))
        with log_path.open("ab") as log_handle:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.status["stages"][name]["pid"] = proc.pid
        self.status["stages"][name]["log"] = str(log_path)
        self.update(state=f"running_{name}")
        return proc.wait()

    def chain(self) -> None:
        if self.run_dir.exists() and any(self.run_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty run dir: {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(self.cfg_source, self.run_dir / "config.snapshot.json")
        code_files = [
            THIS_DIR / "run_v4_2.py",
            THIS_DIR / "train_v4_2_stage1.py",
            THIS_DIR / "train_v4_2_stage2.py",
            THIS_DIR / "train_v3_stage2_v31.py",
            THIS_DIR / "v41_validation.py",
        ]
        write_json(self.run_dir / "code_manifest.json", {str(p): sha256_file(p) for p in code_files})
        write_json(self.status_path, self.status)

        gpu_id = int(self.cfg["gpu"]["physical_id"])
        if gpu_id != 2:
            raise ValueError("thermal guard in the inherited Stage-1 loop is pinned to physical GPU 2")
        if not PYTHON_RLPT.is_file():
            raise FileNotFoundError(PYTHON_RLPT)
        repo_root = Path(self.cfg["repo_root"])
        if repo_root.resolve() != REPO_ROOT.resolve():
            raise ValueError(f"config repo_root {repo_root} != executing repo {REPO_ROOT}")

        self.update(state="preflight")
        shapes = self.verify_inputs()
        stage1_cfg, stage2_cfg = self.cfg["stage1"], self.cfg["stage2"]
        validation_cfg = self.cfg["validation"]
        all_cfg = json.loads(self.cfg_source.read_text(encoding="utf-8"))
        gpu = wait_gpu_free(gpu_id, int(all_cfg["resources"]["max_idle_gpu_used_mib"]))
        ram = available_ram_gib()
        if ram < float(all_cfg["resources"]["min_available_ram_gib"]):
            raise RuntimeError(f"available RAM {ram:.1f} GiB below reservation threshold")
        self.log(f"preflight OK shapes={shapes} gpu={gpu} available_ram_gib={ram:.1f}")

        env = dict(os.environ)
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": str(repo_root) + os.pathsep + str(THIS_DIR),
            "HOME": "/data_raid2/lyzhao/home_sandbox",
            "TMPDIR": "/data_raid2/lyzhao/tmp",
            "XDG_CACHE_HOME": "/data_raid2/lyzhao/cache",
            "HF_HOME": "/data_raid2/lyzhao/cache/huggingface",
            "TORCH_HOME": "/data_raid2/lyzhao/cache/torch",
            "TRITON_CACHE_DIR": "/data_raid2/lyzhao/cache/triton_v42",
            "TORCHINDUCTOR_CACHE_DIR": "/data_raid2/lyzhao/cache/torchinductor_v42",
        })
        for key in ("TMPDIR", "HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            Path(env[key]).mkdir(parents=True, exist_ok=True)

        stage1_dir = self.run_dir / "stage1_general"
        stage2_dir = self.run_dir / "stage2_enzyme"
        stage1_dir.mkdir()
        stage2_dir.mkdir()
        self.status["stages"]["stage1_general"] = {"state": "pending", "started_at": None}
        self.status["stages"]["stage2_enzyme"] = {"state": "pending", "started_at": None}
        write_json(self.status_path, self.status)

        stage1_cmd = [str(PYTHON_RLPT), "-u", str(THIS_DIR / "train_v4_2_stage1.py")]
        stage1_cmd += command_args(stage1_cfg)
        stage1_cmd += ["--out", str(stage1_dir), "--val-manifest", validation_cfg["manifest"],
                       "--val-detail-metadata", validation_cfg["detail_metadata"], "--val-source-root", validation_cfg["source_root"]]
        if self.smoke:
            stage1_cmd.append("--smoke")
        self.status["stages"]["stage1_general"].update(state="running", started_at=now())
        rc1 = self.run_stage("stage1_general", stage1_cmd, stage1_dir / "train.log", env)
        stage1_info = self.status["stages"]["stage1_general"]
        stage1_info.update(returncode=rc1, finished_at=now())
        if rc1 != 0:
            stage1_info["state"] = "failed"
            self.update(state="failed_stage1", error=f"stage1 returncode {rc1}")
            raise RuntimeError(f"Stage 1 failed with return code {rc1}; see {stage1_dir / 'train.log'}")
        report1_path = stage1_dir / "stage1_final_report.json"
        if not report1_path.is_file() or not (stage1_dir / "stage1_last.pt").is_file():
            raise RuntimeError("Stage 1 finished without required report/checkpoint")
        report1 = json.loads(report1_path.read_text(encoding="utf-8"))
        expected_steps1 = 8 if self.smoke else int(stage1_cfg["steps"])
        if int(report1["steps"]) != expected_steps1 or not bool(report1["encoder_bitwise_unchanged"]):
            raise RuntimeError(f"Stage 1 report failed validation: steps={report1.get('steps')} encoder={report1.get('encoder_bitwise_unchanged')}")
        sha1 = sha256_file(stage1_dir / "stage1_last.pt")
        if report1["last_weights_sha256"] != sha1:
            raise RuntimeError("Stage 1 checkpoint hash differs from final report")
        stage1_info.update(state="completed", weights=str(stage1_dir / "stage1_last.pt"), weights_sha256=sha1)
        self.update(state="stage1_completed")

        gpu = wait_gpu_free(gpu_id, int(all_cfg["resources"]["max_idle_gpu_used_mib"]))
        ram = available_ram_gib()
        if ram < float(all_cfg["resources"]["min_available_ram_gib"]):
            raise RuntimeError(f"available RAM {ram:.1f} GiB below reservation threshold before Stage 2")
        self.log(f"Stage 1 verified; starting Stage 2 gpu={gpu} available_ram_gib={ram:.1f}")

        stage2_cmd = [str(PYTHON_RLPT), "-u", str(THIS_DIR / "train_v4_2_stage2.py")]
        stage2_cmd += command_args(stage2_cfg)
        stage2_cmd += [
            "--out", str(stage2_dir),
            "--gpu-id", str(gpu_id),
            "--stage1-ckpt", str(stage1_dir / "stage1_last.pt"),
            "--expected-stage1-sha", sha1,
            "--val-manifest", validation_cfg["manifest"],
            "--val-detail-metadata", validation_cfg["detail_metadata"],
            "--val-source-root", validation_cfg["source_root"],
        ]
        if self.smoke:
            stage2_cmd.append("--smoke")
        self.status["stages"]["stage2_enzyme"].update(state="running", started_at=now())
        rc2 = self.run_stage("stage2_enzyme", stage2_cmd, stage2_dir / "train.log", env)
        stage2_info = self.status["stages"]["stage2_enzyme"]
        stage2_info.update(returncode=rc2, finished_at=now())
        if rc2 != 0:
            stage2_info["state"] = "failed"
            self.update(state="failed_stage2", error=f"stage2 returncode {rc2}")
            raise RuntimeError(f"Stage 2 failed with return code {rc2}; see {stage2_dir / 'train.log'}")
        report2_path = stage2_dir / "train_summary.json"
        if not report2_path.is_file() or not (stage2_dir / "v4_2_stage2_last.pt").is_file():
            raise RuntimeError("Stage 2 finished without required summary/checkpoint")
        report2 = json.loads(report2_path.read_text(encoding="utf-8"))
        expected_steps2 = 8 if self.smoke else int(stage2_cfg["steps"])
        if int(report2["steps"]) != expected_steps2 or not bool(report2["encoder_bitwise_unchanged"]):
            raise RuntimeError(f"Stage 2 report failed validation: steps={report2.get('steps')} encoder={report2.get('encoder_bitwise_unchanged')}")
        proto2 = json.loads((stage2_dir / "protocol.json").read_text(encoding="utf-8"))
        if proto2["init_stage1_sha256"] != sha1 or (not self.smoke and int(proto2["dataset_train_count"]) != int(self.cfg["fingerprints"]["enzyme_train_count"])):
            raise RuntimeError("Stage 2 protocol does not match the verified Stage-1 checkpoint or V4.1 training split")
        sha2 = sha256_file(stage2_dir / "v4_2_stage2_last.pt")
        if report2["last_weights_sha256"] != sha2:
            raise RuntimeError("Stage 2 checkpoint hash differs from train summary")
        stage2_info.update(state="completed", weights=str(stage2_dir / "v4_2_stage2_last.pt"), weights_sha256=sha2)
        finished = now()
        self.update(state="completed", finished_at=finished)
        write_json(self.run_dir / "final_summary.json", {
            "chain": self.status["chain"],
            "smoke": self.smoke,
            "finished_at": finished,
            "shape_checks": shapes,
            "stage1_report": report1,
            "stage2_summary": report2,
            "stage1_checkpoint": stage1_info["weights"],
            "stage1_checkpoint_sha256": sha1,
            "stage2_checkpoint": stage2_info["weights"],
            "stage2_checkpoint_sha256": sha2,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    run_dir = args.run_dir.resolve() if args.run_dir else Path(cfg["run_root"] + ("_smoke" if args.smoke else "")).resolve()
    chain = Chain(cfg, run_dir, args.config.resolve(), args.smoke)
    if args.preflight_only:
        shapes = chain.verify_inputs()
        print(json.dumps({"preflight": "OK", "shapes": shapes, "gpu": gpu_status(int(cfg["gpu"]["physical_id"])), "available_ram_gib": round(available_ram_gib(), 1)}, ensure_ascii=False))
        return
    try:
        chain.chain()
    except Exception as exc:
        chain.status["state"] = "failed"
        chain.status["error"] = f"{type(exc).__name__}: {exc}"
        chain.status["updated_at"] = now()
        if run_dir.exists():
            write_json(chain.status_path, chain.status)
            chain.log("CHAIN FAILED: " + chain.status["error"])
        raise


if __name__ == "__main__":
    main()
