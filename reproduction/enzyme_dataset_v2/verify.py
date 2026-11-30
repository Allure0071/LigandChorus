#!/usr/bin/env python3
"""Offline and on-server integrity verifier for Enzyme Dataset V2."""

import argparse
import hashlib
import json
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent / "audit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_txt(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.strip().split(None, 1)
            out[name.strip()] = digest.strip()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Optional server root (/data_raid/lyzhao/enzyme_dataset_v2_20261130) to verify all live manifests & NPZs.",
    )
    args = parser.parse_args()

    sha_lock = parse_sha256_txt(AUDIT_DIR / "sha256.txt")
    dataset_v2 = json.loads((AUDIT_DIR / "dataset_v2.json").read_text(encoding="utf-8"))
    homology = json.loads((AUDIT_DIR / "homology_audit.json").read_text(encoding="utf-8"))
    summary = json.loads((AUDIT_DIR / "curation_summary_v2.json").read_text(encoding="utf-8"))

    # 1. Verify committed local JSON digests match sha256.txt
    for local_name in ("dataset_v2.json", "homology_audit.json"):
        actual = sha256_file(AUDIT_DIR / local_name)
        expected = sha_lock[local_name]
        assert actual == expected, f"Local {local_name} SHA-256 mismatch: {actual} != {expected}"

    # 2. Verify counts & exact zero-leakage invariants
    assert dataset_v2["counts"]["train_enzyme_v2"] == 8487
    assert dataset_v2["counts"]["train_enzyme_v2_distinct_30pct_clusters"] == 3768
    assert dataset_v2["counts"]["test_new_temporal_enzyme"] == 59
    assert dataset_v2["counts"]["test_new_temporal_enzyme_organic"] == 46
    assert summary["stage3b_train_build"]["zero_contact_entries"] == 0
    assert summary["stage3b_train_build"]["assemblies_per_pdb_max"] == 1

    for k, v in homology["exact_pdb_disjointness"].items():
        assert v == 0, f"PDB overlap detected: {k}={v}"
    for key in (
        "mmseqs_posthoc_observed_newtest_vs_pre202508_history",
        "mmseqs_posthoc_observed_train_vs_all_eval",
        "mmseqs_posthoc_observed_allchains_train_vs_newtest",
        "mmseqs_posthoc_observed_allchains_newtest_vs_pre202508_history",
    ):
        for cm in (0, 1, 2):
            assert homology[key][f"cov_mode_{cm}_hits"] == 0, f"{key} cm{cm} nonzero"
    for cm in (0, 1, 2):
        assert homology["mmseqs_posthoc_observed_allchains_newtest_self"][f"cov_mode_{cm}_cross_pdb_hits"] == 0

    print("OFFLINE_AUDIT_OK: counts=8487 train (3768 clusters) + 59 temporal test, zero-leakage=0/0/0")

    # 3. Optional on-server live manifest & file check
    if args.data_dir is not None:
        root = args.data_dir.resolve()
        manifests_dir = root / "manifests"
        for name, expected in sha_lock.items():
            target = manifests_dir / name
            assert target.is_file(), f"Missing server manifest: {target}"
            actual = sha256_file(target)
            assert actual == expected, f"Server {name} SHA-256 mismatch: {actual} != {expected}"
        npz_count = sum(1 for _ in (root / "npz").glob("*.npz"))
        case_count = sum(1 for p in (root / "new_test/cases").iterdir() if p.is_dir())
        assert npz_count == 8487, f"Expected 8487 NPZs, found {npz_count}"
        assert case_count == 59, f"Expected 59 test case dirs, found {case_count}"
        print(f"SERVER_LIVE_OK: all 7 manifests SHA-256 verified, npz={npz_count}, test_cases={case_count}")


if __name__ == "__main__":
    main()
