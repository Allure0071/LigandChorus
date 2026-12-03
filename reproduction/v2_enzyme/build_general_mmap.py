"""Build a zero-pickle, zero-GIL, 100% lossless single-file mmap store for the 50k general pool.

Stores only the 6 compact raw structural arrays per complex:
  - X            : float32 [L, 4, 3]
  - S            : int32   [L]
  - Y            : float32 [A, 3]
  - Y_t          : int32   [A]
  - residue_mask : float32 [L]
  - chain_labels : int32   [L]

Output files in --out:
  - general_50k.bin       : contiguous little-endian raw tensor stream (~1.59 GiB for 50k complexes)
  - general_50k_meta.npz  : int64 offsets [N], int32 L [N], int32 A [N]
  - general_50k_meta.json : format tag, manifest_sha256, count, total_bytes, keys
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_mmap(dataset_dir: Path, out_dir: Path, verify_samples: int = 5):
    t0 = time.monotonic()
    ds_meta = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    gen_manifest = dataset_dir / ds_meta["partitions"]["general"]["manifest"]
    shard_root = Path(ds_meta["shared_readonly_assets"]["training_shard_root"])
    manifest_sha = sha256_file(gen_manifest)

    entries = [json.loads(ln) for ln in gen_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(entries)
    print(f"Building mmap for {n} general structures (manifest sha256={manifest_sha[:12]}...)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "general_50k.bin"
    tmp_bin = out_dir / "general_50k.bin.tmp"

    offsets = np.zeros(n, dtype=np.int64)
    Ls = np.zeros(n, dtype=np.int32)
    As = np.zeros(n, dtype=np.int32)
    keys = []

    cur_shard_key = None
    cur_shard = None
    byte_pos = 0

    with tmp_bin.open("wb", buffering=8 << 20) as fout:
        for i, row in enumerate(entries):
            sk = row["shard"]
            if sk != cur_shard_key:
                sp = (shard_root / Path(sk)).resolve()
                cur_shard = torch.load(sp, map_location="cpu", weights_only=False)
                cur_shard_key = sk
            rec = cur_shard[row["index"]]
            X = np.ascontiguousarray(rec["X"], dtype="<f4")
            S = np.ascontiguousarray(rec["S"], dtype="<i4")
            Y = np.ascontiguousarray(rec["Y"], dtype="<f4")
            Y_t = np.ascontiguousarray(rec["Y_t"], dtype="<i4")
            rm = np.ascontiguousarray(rec["residue_mask"], dtype="<f4")
            cl = np.ascontiguousarray(rec["chain_labels"], dtype="<i4")

            L = int(X.shape[0])
            A = int(Y.shape[0])
            assert X.shape == (L, 4, 3) and S.shape == (L,) and rm.shape == (L,) and cl.shape == (L,)
            assert Y.shape == (A, 3) and Y_t.shape == (A,)

            offsets[i] = byte_pos
            Ls[i] = L
            As[i] = A
            keys.append(row["key"])

            for arr in (X, S, Y, Y_t, rm, cl):
                raw = arr.tobytes()
                fout.write(raw)
                byte_pos += len(raw)

            if (i + 1) % 10000 == 0 or (i + 1) == n:
                elapsed = time.monotonic() - t0
                print(
                    f"  [{i+1:5d}/{n}] size={byte_pos / (1024**3):.2f} GiB "
                    f"elapsed={elapsed:.1f}s ({(i+1)/elapsed:.0f} struct/s)",
                    flush=True,
                )

    tmp_bin.replace(bin_path)
    np.savez(out_dir / "general_50k_meta.npz", offsets=offsets, L=Ls, A=As)
    (out_dir / "general_50k_meta.json").write_text(
        json.dumps(
            {
                "format": "ligandchorus_general_mmap_v1",
                "manifest_sha256": manifest_sha,
                "count": n,
                "total_bytes": byte_pos,
                "keys": keys,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    if verify_samples > 0:
        mm = np.memmap(bin_path, dtype=np.uint8, mode="r")
        check_ids = np.linspace(0, n - 1, num=min(verify_samples, n), dtype=int).tolist()
        for ci in check_ids:
            row = entries[ci]
            orig = torch.load((shard_root / Path(row["shard"])).resolve(), map_location="cpu", weights_only=False)[row["index"]]
            pos = int(offsets[ci])
            L, A = int(Ls[ci]), int(As[ci])
            X = np.frombuffer(mm[pos : pos + L * 12 * 4], dtype="<f4").reshape(L, 4, 3); pos += L * 12 * 4
            S = np.frombuffer(mm[pos : pos + L * 4], dtype="<i4"); pos += L * 4
            Y = np.frombuffer(mm[pos : pos + A * 3 * 4], dtype="<f4").reshape(A, 3); pos += A * 3 * 4
            Y_t = np.frombuffer(mm[pos : pos + A * 4], dtype="<i4"); pos += A * 4
            rm = np.frombuffer(mm[pos : pos + L * 4], dtype="<f4"); pos += L * 4
            cl = np.frombuffer(mm[pos : pos + L * 4], dtype="<i4"); pos += L * 4
            assert np.array_equal(X, np.asarray(orig["X"], dtype=np.float32))
            assert np.array_equal(S, np.asarray(orig["S"], dtype=np.int32))
            assert np.array_equal(Y, np.asarray(orig["Y"], dtype=np.float32))
            assert np.array_equal(Y_t, np.asarray(orig["Y_t"], dtype=np.int32))
            assert np.array_equal(rm, np.asarray(orig["residue_mask"], dtype=np.float32))
            assert np.array_equal(cl, np.asarray(orig["chain_labels"], dtype=np.int32))
        print(
            f"SUCCESS: {len(check_ids)}/{len(check_ids)} bitwise checks passed! "
            f"Total {byte_pos/(1024**3):.2f} GiB in {time.monotonic()-t0:.1f}s",
            flush=True,
        )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Plan A dataset directory containing dataset.json")
    p.add_argument("--out", type=Path, required=True, help="Output directory for general_50k mmap files")
    p.add_argument("--verify-samples", type=int, default=5, help="Number of records for post-build bitwise verification")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_mmap(args.dataset.resolve(), args.out.resolve(), verify_samples=args.verify_samples)
