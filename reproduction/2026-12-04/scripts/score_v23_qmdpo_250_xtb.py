#!/usr/bin/env python3
"""Phase 3A-CPU: Polite-CPU Q1-clean GFN2-xTB//GFN-FF scoring for V2.3-200k QM-DPO candidates.

Uses <= 48/192 CPU cores (12 workers x 4 OMP threads, nice -n 10) with incremental JSONL
checkpointing and immediate temp-dir cleanup. Zero GPU usage!
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time

# Ensure lc_qm bin (xtb, obabel) is on PATH
os.environ["PATH"] = "/data_raid2/yxhuang/envs/lc_qm/bin:" + os.environ.get("PATH", "")

QM_PROTO = Path("/data_raid2/yxhuang/qm_proto")
sys.path.insert(0, str(QM_PROTO))
from run_q1_noise_benchmark import eval_q1_conformation

OUT_DIR = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/qmdpo_v23_240")
JOBS_FILE = OUT_DIR / "jobs.jsonl"
SCORES_FILE = OUT_DIR / "xtb_scores.jsonl"
WORK_TMP = OUT_DIR / "xtb_work_tmp"

WORKERS = 12
THREADS_PER_WORKER = 4  # 12 * 4 = 48 / 192 cores polite cap


def run_one(job: dict) -> dict:
    vdir = WORK_TMP / job["unique_key"]
    vdir.mkdir(parents=True, exist_ok=True)
    j = dict(job)
    j["vdir"] = str(vdir)
    j["threads"] = THREADS_PER_WORKER
    try:
        res = eval_q1_conformation(j)
    except Exception as exc:
        res = {
            "unique_key": job["unique_key"],
            "target_id": job["target_id"],
            "status_numeric": f"worker_exc:{exc}",
            "qc_pass": False,
        }
    finally:
        shutil.rmtree(vdir, ignore_errors=True)

    # Carry forward metadata needed for pair construction
    res["key"] = job["key"]
    res["pdb_id"] = job["pdb_id"]
    res["c30_id"] = job["c30_id"]
    res["npz_path"] = job["npz_path"]
    res["shell_positions"] = job["shell_positions"]
    res["sequence"] = job["sequence"]
    res["pocket_sig"] = job["pocket_sig"]
    res["pkt_rec"] = job["pkt_rec"]
    return res


def main():
    t0 = time.monotonic()
    WORK_TMP.mkdir(parents=True, exist_ok=True)

    all_jobs = [json.loads(ln) for ln in JOBS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_keys = set()
    if SCORES_FILE.is_file():
        for ln in SCORES_FILE.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_keys.add(json.loads(ln)["unique_key"])

    pending = [j for j in all_jobs if j["unique_key"] not in done_keys]
    print(
        f"Total jobs={len(all_jobs)}, already_done={len(done_keys)}, pending={len(pending)} "
        f"(workers={WORKERS} x {THREADS_PER_WORKER} threads = {WORKERS*THREADS_PER_WORKER} cores)",
        flush=True,
    )
    if not pending:
        print("All jobs already scored!", flush=True)
        return

    n_ok = 0
    n_qc = 0
    with SCORES_FILE.open("a", encoding="utf-8") as fout:
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(run_one, j) for j in pending]
            for idx, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                fout.write(json.dumps(res) + "\n")
                fout.flush()
                if res.get("status_numeric") == "ok":
                    n_ok += 1
                if res.get("qc_pass"):
                    n_qc += 1
                if idx == 1 or idx % 50 == 0 or idx == len(pending):
                    el = time.monotonic() - t0
                    rate = idx / max(el, 1e-3)
                    eta = (len(pending) - idx) / max(rate, 1e-6)
                    print(
                        f"[{idx}/{len(pending)}] ok={n_ok} qc_pass={n_qc} "
                        f"rate={rate:.2f}/s elapsed={el/60:.1f}m ETA={eta/60:.1f}m",
                        flush=True,
                    )

    shutil.rmtree(WORK_TMP, ignore_errors=True)
    print(f"DONE scoring {len(pending)} jobs in {(time.monotonic()-t0)/60:.1f}m (ok={n_ok}, qc_pass={n_qc})", flush=True)


if __name__ == "__main__":
    main()
