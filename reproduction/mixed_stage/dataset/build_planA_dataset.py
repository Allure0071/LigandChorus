"""Assemble and verify the Plan A (50,000 general + 5,044 enzyme) dataset package under /data_raid/yxhuang."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import itertools
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

HOME = Path("/data_raid/yxhuang")
OLD_SPLIT = Path("/data_raid/lyzhao/ligandchorus_controls/20261128_two_stage_split")
ENZYME_DIR = HOME / "ligandchorus_e18_formal_20261127.HU2EG6/inputs"
FORMAL_DIR = HOME / "ligandchorus_baseline_integration_20261127.Q63llc/formal_inputs_20261127.v40feGpQ"
SHARDS = HOME / "ligandmpnn_formal_abc/data"
PEER_ASSETS = Path("/data/lyzhao/projects/LigandChorus/reproduction/2026-11-27/assets.json")
OUT_DIR = HOME / "ligandchorus_planA_dataset_20261129"

sys.path.insert(0, str(OLD_SPLIT / "release_review_889d38d/src"))
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.validation import load_validation

EXPECTED_SHA = {
    "general": "e23ba020c9ceb979b9c5b3a0845285aeb6ff32f9a35d39d299236a079457f3c6",
    "structures": "e7541c687f75d514de06308309acffa1a71a5374d2b203a64a7dad9029d6751d",
    "enzyme_targets": "527c26869833dc9c939a4fb2960483bf3ea2626b726d2537fbabf8d5be40dfac",
    "validation": "0b0e54e43a03cc93b0fbfdd6040785aa18b462287421f57348ae1bf21df1e74c",
    "test": "0db87bfde49d33fddb25d9826b170191b6302db419b21c57d3f781242064658a",
    "ref_enzyme": "7c284d33a26f1877840b81cbdb79921baf908ca0effbf4bc1956de5df00b72f9",
    "ref_nonenzyme": "96075839015476a0f20f34889a546ca1483558e6f2f964b354e6acddca7535d3",
    "official_ligandmpnn": "161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970",
}
EXPECTED_ENZYME_SUPERVISED = 3460336


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path: Path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def check_item_tensors(item):
    x = item["X"]
    s = item["S"]
    mask = item["residue_mask"]
    labels = item["chain_labels"]
    y = item["Y"]
    y_t = item["Y_t"]
    assert x.ndim == 3 and x.shape[1:] == (4, 3), f"Bad X shape: {x.shape}"
    n_res = x.shape[0]
    assert s.shape == (n_res,) and mask.shape == (n_res,) and labels.shape == (n_res,)
    assert y.shape == (len(y_t), 3), f"Bad Y shape: {y.shape} vs Y_t {len(y_t)}"
    assert int(s.min()) >= 0 and int(s.max()) <= 20
    known = mask.astype(bool) & (s < 20)
    assert known.any(), "No valid labelled residues"
    assert np.isfinite(x[known]).all(), "Non-finite backbone coords on known residues"
    assert np.isfinite(y).all(), "Non-finite context atom coords"
    return known, labels, n_res, len(y_t)


def inspect_general_chunk(job):
    chunk, manifest_path = job
    torch.set_num_threads(1)
    store = RecordStore(Path(manifest_path), SHARDS)
    count = 0
    total_res = 0
    total_known = 0
    nonzero_lig = 0
    lengths = []
    knowns = []
    lig_counts = []
    for row in chunk:
        item = store.read(row)
        known, _, n_res, n_lig = check_item_tensors(item)
        k_sum = int(known.sum())
        count += 1
        total_res += n_res
        total_known += k_sum
        if n_lig > 0:
            nonzero_lig += 1
        lengths.append(n_res)
        knowns.append(k_sum)
        lig_counts.append(n_lig)
    return count, total_res, total_known, nonzero_lig, lengths, knowns, lig_counts


def inspect_enzyme_chunk(job):
    chunk, target_map, manifest_path = job
    torch.set_num_threads(1)
    store = RecordStore(Path(manifest_path), SHARDS)
    count = 0
    total_res = 0
    total_sup = 0
    nonzero_lig = 0
    lengths = []
    sups = []
    lig_counts = []
    for row in chunk:
        item = store.read(row)
        known, labels, n_res, n_lig = check_item_tensors(item)
        specified = target_map[row["key"]]
        assert set(specified) <= set(labels[known].tolist()), f"Target chain missing: {row['key']}"
        sup = int((known & np.isin(labels, specified)).sum())
        assert sup > 0, f"Zero supervised residues: {row['key']}"
        count += 1
        total_res += n_res
        total_sup += sup
        if n_lig > 0:
            nonzero_lig += 1
        lengths.append(n_res)
        sups.append(sup)
        lig_counts.append(n_lig)
    return count, total_res, total_sup, nonzero_lig, lengths, sups, lig_counts


def summarize_dist(values):
    arr = np.asarray(values, dtype=np.int64)
    return {
        "min": int(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


def group_by_shard(rows, manifest: Path):
    by_file = defaultdict(list)
    path_count = 0
    for row in rows:
        if "path" in row:
            path_count += 1
            p = (manifest.parent / row["path"]).resolve()
            assert p.is_file(), f"Missing path payload {p} for {row['key']}"
            by_file[str(p)].append(row)
        else:
            assert "shard" in row, f"Expected shard/index or path record: {row['key']}"
            p = (SHARDS / row["shard"]).resolve()
            assert p.is_file() and p.is_relative_to(SHARDS.resolve()), f"Missing shard {p} for {row['key']}"
            by_file[str(p)].append(row)
    return [by_file[k] for k in sorted(by_file)], path_count


def main():
    t0 = time.monotonic()
    torch.set_num_threads(2)

    assets = json.loads(PEER_ASSETS.read_text(encoding="utf-8"))
    sources = {
        "general": OLD_SPLIT / "stage1_manifest.jsonl",
        "structures": ENZYME_DIR / "structures.jsonl",
        "enzyme_targets": ENZYME_DIR / "train_targets.jsonl",
        "validation": ENZYME_DIR / "validation.jsonl",
        "test": FORMAL_DIR / "common_panel.jsonl",
        "ref_enzyme": FORMAL_DIR / "scoring_references_enzyme.jsonl",
        "ref_nonenzyme": FORMAL_DIR / "scoring_references_nonenzyme.jsonl",
        "official_ligandmpnn": Path(assets["files"]["official_ligandmpnn"]["path"]),
    }

    print("Step 1/5: Verifying upstream source SHA-256 digests...", flush=True)
    source_hashes = {}
    for k, p in sources.items():
        assert p.is_file(), f"Missing source file {k}: {p}"
        h = digest(p)
        assert h == EXPECTED_SHA[k], f"SHA-256 mismatch for {k}: got {h}, expected {EXPECTED_SHA[k]}"
        source_hashes[k] = h
    print("  All 8 upstream source files matched frozen SHA-256 digests.", flush=True)

    print("Step 2/5: Copying frozen manifests & audit files into Plan A directory...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audits_dir = OUT_DIR / "audits"
    audits_dir.mkdir(exist_ok=True)

    # Exact byte-identical copies of frozen canonical files
    exact_copies = [
        (sources["general"], OUT_DIR / "train_general.jsonl"),
        (sources["structures"], OUT_DIR / "structures_enzyme_and_val.jsonl"),
        (sources["enzyme_targets"], OUT_DIR / "train_enzyme_targets.jsonl"),
        (sources["validation"], OUT_DIR / "validation.jsonl"),
        (sources["test"], OUT_DIR / "test_panel.jsonl"),
        (sources["ref_enzyme"], OUT_DIR / "scoring_references_enzyme.jsonl"),
        (sources["ref_nonenzyme"], OUT_DIR / "scoring_references_nonenzyme.jsonl"),
    ]
    for src, dst in exact_copies:
        shutil.copyfile(src, dst)
        assert digest(dst) == digest(src), f"Copy mismatch: {dst}"

    audit_files = ["cluster_preflight.json", "selection_audit.json", "independent_verification.json"]
    audit_hashes = {}
    for name in audit_files:
        src = OLD_SPLIT / name
        dst = audits_dir / name
        shutil.copyfile(src, dst)
        audit_hashes[name] = digest(dst)

    general_rows = read_jsonl(OUT_DIR / "train_general.jsonl")
    enzyme_rows, target_map = targeted_training_entries(
        OUT_DIR / "structures_enzyme_and_val.jsonl",
        OUT_DIR / "train_enzyme_targets.jsonl",
        5044,
    )
    all_struct_rows = read_jsonl(OUT_DIR / "structures_enzyme_and_val.jsonl")
    val_rows = [r for r in all_struct_rows if r.get("split") == "valid"]
    test_rows = read_jsonl(OUT_DIR / "test_panel.jsonl")

    assert len(general_rows) == 50000, len(general_rows)
    assert len(enzyme_rows) == 5044 and len(target_map) == 5044
    assert len(val_rows) == 128, len(val_rows)
    assert len(test_rows) == 140, len(test_rows)

    # Write clean partition-specific manifests & combined index
    general_tagged = [{**r, "dataset_group": "general"} for r in general_rows]
    enzyme_tagged = [{**r, "dataset_group": "enzyme"} for r in enzyme_rows]
    write_jsonl(OUT_DIR / "train_enzyme.jsonl", enzyme_tagged)
    write_jsonl(OUT_DIR / "validation_structures.jsonl", val_rows)
    write_jsonl(OUT_DIR / "structures.jsonl", general_tagged + enzyme_tagged + val_rows)

    # Verify zero PDB overlap across all 4 partitions and zero key overlap across train+val
    part_names = ("general", "enzyme", "validation", "test")
    part_pdbs = {
        "general": {r["pdb_id"].lower() for r in general_rows},
        "enzyme": {r["pdb_id"].lower() for r in enzyme_rows},
        "validation": {r["pdb_id"].lower() for r in val_rows},
        "test": {r["key"].lower() for r in test_rows},
    }
    overlaps = {}
    for a, b in itertools.combinations(part_names, 2):
        ov = len(part_pdbs[a] & part_pdbs[b])
        overlaps[f"{a}__{b}"] = ov
        assert ov == 0, f"PDB overlap {a} vs {b}: {ov}"

    gen_keys = {r["key"] for r in general_rows}
    enz_keys = {r["key"] for r in enzyme_rows}
    val_keys = {r["key"] for r in val_rows}
    assert len(gen_keys) == 50000 and len(enz_keys) == 5044 and len(val_keys) == 128
    assert gen_keys.isdisjoint(enz_keys) and gen_keys.isdisjoint(val_keys) and enz_keys.isdisjoint(val_keys)
    print("  Partition counts and 0 cross-partition PDB/key overlaps verified.", flush=True)

    print("Step 3/5: Verifying all 50,000 general + 5,044 enzyme coordinate payloads...", flush=True)
    gen_chunks, gen_path_cnt = group_by_shard(general_rows, OUT_DIR / "train_general.jsonl")
    enz_chunks, enz_path_cnt = group_by_shard(enzyme_rows, OUT_DIR / "train_enzyme.jsonl")
    print(f"  General chunks: {len(gen_chunks)} (path entries: {gen_path_cnt}); Enzyme chunks: {len(enz_chunks)} (path entries: {enz_path_cnt})", flush=True)

    ctx = get_context("spawn")
    gen_count = gen_res = gen_known = gen_lig = 0
    gen_lengths, gen_knowns, gen_ligs = [], [], []
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        jobs = [(chunk, str(OUT_DIR / "train_general.jsonl")) for chunk in gen_chunks]
        for idx, res in enumerate(pool.map(inspect_general_chunk, jobs), 1):
            c, tr, tk, nl, ls, ks, lcs = res
            gen_count += c
            gen_res += tr
            gen_known += tk
            gen_lig += nl
            gen_lengths.extend(ls)
            gen_knowns.extend(ks)
            gen_ligs.extend(lcs)
            if idx % 100 == 0 or idx == len(gen_chunks):
                print(f"  General shards verified: {idx}/{len(gen_chunks)} ({gen_count}/50000 assemblies)", flush=True)
    assert gen_count == 50000

    enz_count = enz_res = enz_sup = enz_lig = 0
    enz_lengths, enz_sups, enz_ligs = [], [], []
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        jobs = [
            (chunk, {r["key"]: target_map[r["key"]] for r in chunk}, str(OUT_DIR / "train_enzyme.jsonl"))
            for chunk in enz_chunks
        ]
        for idx, res in enumerate(pool.map(inspect_enzyme_chunk, jobs), 1):
            c, tr, ts, nl, ls, ss, lcs = res
            enz_count += c
            enz_res += tr
            enz_sup += ts
            enz_lig += nl
            enz_lengths.extend(ls)
            enz_sups.extend(ss)
            enz_ligs.extend(lcs)
            if idx % 100 == 0 or idx == len(enz_chunks):
                print(f"  Enzyme shards verified: {idx}/{len(enz_chunks)} ({enz_count}/5044 assemblies)", flush=True)
    assert enz_count == 5044 and enz_sup == EXPECTED_ENZYME_SUPERVISED, (enz_count, enz_sup)

    print("Step 4/5: Verifying 128 validation + 140 frozen test panel inputs & references...", flush=True)
    val_store = RecordStore(OUT_DIR / "structures_enzyme_and_val.jsonl", SHARDS)
    val_cases = load_validation(
        OUT_DIR / "validation.jsonl",
        OUT_DIR / "structures_enzyme_and_val.jsonl",
        val_store,
        enzyme_rows,
    )
    assert len(val_cases) == 128
    val_pocket_counts = [int(c.pocket_positions.numel()) for c in val_cases]

    test_group_counts = Counter()
    test_families = defaultdict(Counter)
    for row in test_rows:
        p = Path(row["input_path"])
        assert p.is_file() and digest(p) == row["input_sha256"], f"Bad test input: {row['key']}"
        g = row["test_group"]
        test_group_counts[g] += 1
        test_families[g][row.get("family_id", row.get("family", "unknown"))] += 1
    assert test_group_counts == {"enzyme": 80, "nonenzyme": 60}, test_group_counts

    ref_enz = read_jsonl(OUT_DIR / "scoring_references_enzyme.jsonl")
    ref_non = read_jsonl(OUT_DIR / "scoring_references_nonenzyme.jsonl")
    assert len(ref_enz) == 80 and len(ref_non) == 60
    assert {r["key"] for r in ref_enz} == {r["key"] for r in test_rows if r["test_group"] == "enzyme"}
    assert {r["key"] for r in ref_non} == {r["key"] for r in test_rows if r["test_group"] == "nonenzyme"}
    print("  All 128 validation cases and 140 test inputs + references verified.", flush=True)

    print("Step 5/5: Writing dataset.json, verification.json, README.md, and sha256.txt...", flush=True)
    indep_audit = json.loads((audits_dir / "independent_verification.json").read_text(encoding="utf-8"))
    sel_audit = json.loads((audits_dir / "selection_audit.json").read_text(encoding="utf-8"))

    dataset_doc = {
        "name": "ligandchorus_planA_mixed_dataset_20261129",
        "plan": "Plan A — Frozen 50,000-assembly general pool + 5,044-assembly enzyme pool for paired 80/20 mixed training",
        "code_baseline_target": "origin/cloud@4bc27d4ec8aa40484ceca4b68699cb90b296d1cb",
        "historical_two_stage_reference": "origin/main@889d38d50f18964e04cdbf36dc0c13e4a0c2a7f2",
        "counts": {
            "train_general": 50000,
            "train_enzyme": 5044,
            "train_total": 55044,
            "validation": 128,
            "test": {"enzyme": 80, "nonenzyme": 60, "total": 140},
            "all_partitions_total": 55312,
        },
        "distinct_pdbs": {k: len(v) for k, v in part_pdbs.items()},
        "mixing_protocol": {
            "general_ratio": 0.80,
            "enzyme_ratio": 0.20,
            "batch_size": 4,
            "cycle_steps": 5,
            "cycle_slots": {"general": 16, "enzyme": 4, "total": 20},
            "total_optimizer_steps": 125000,
            "total_draws": {"general": 400000, "enzyme": 100000, "total": 500000},
            "expected_exposures_per_assembly": {
                "general": round(400000 / 50000, 4),
                "enzyme": round(100000 / 5044, 4),
            },
            "matches_two_stage_exposure_exactly": True,
        },
        "partitions": {
            "general": {
                "manifest": "train_general.jsonl",
                "shard_root": str(SHARDS),
                "supervision": "All valid masked positions with native standard AA labels (residue_mask & 0 <= S < 20)",
            },
            "enzyme": {
                "manifest": "train_enzyme.jsonl",
                "legacy_combined_manifest": "structures_enzyme_and_val.jsonl",
                "targets": "train_enzyme_targets.jsonl",
                "shard_root": str(SHARDS),
                "supervision": "Valid labelled masked positions on designated enzyme target chains only; non-target chains & ligand kept as structure context",
            },
            "validation": {
                "structures": "validation_structures.jsonl",
                "targets": "validation.jsonl",
                "legacy_combined_manifest": "structures_enzyme_and_val.jsonl",
                "shard_root": str(SHARDS),
                "usage": "Training monitoring (fixed T=0.29/0.24), checkpoint selection, and post-training regional temperature calibration",
            },
            "test": {
                "panel": "test_panel.jsonl",
                "coordinate_store": str(FORMAL_DIR),
                "enzyme_references": "scoring_references_enzyme.jsonl",
                "nonenzyme_references": "scoring_references_nonenzyme.jsonl",
                "usage": "Frozen retest panel evaluated strictly after checkpoint and temperature lock",
            },
        },
        "shared_readonly_assets": {
            "training_shard_root": str(SHARDS),
            "official_ligandmpnn_weights": str(sources["official_ligandmpnn"]),
            "official_ligandmpnn_sha256": source_hashes["official_ligandmpnn"],
            "calibration_ar_reference_metrics": assets["files"]["calibration_structure_metrics"]["path"],
        },
        "combined_structure_index": "structures.jsonl",
        "audits": {name: f"audits/{name}" for name in audit_files},
        "source_manifest_sha256": source_hashes,
    }
    write_json(OUT_DIR / "dataset.json", dataset_doc)

    verification_doc = {
        "verified_at_unix": int(time.time()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "all_upstream_sha256_matched": True,
        "payload_checks_completed": {
            "general": gen_count,
            "enzyme": enz_count,
            "validation": len(val_cases),
            "test": sum(test_group_counts.values()),
        },
        "distinct_pdbs": {k: len(v) for k, v in part_pdbs.items()},
        "cross_partition_pdb_overlaps": overlaps,
        "general_stats": {
            "assemblies": gen_count,
            "unique_pdbs": len(part_pdbs["general"]),
            "shard_files_referenced": len(gen_chunks),
            "total_residues": gen_res,
            "total_known_supervised_positions": gen_known,
            "with_nonzero_context_atoms": gen_lig,
            "with_zero_context_atoms": gen_count - gen_lig,
            "nonzero_context_ratio": round(gen_lig / gen_count, 6),
            "assembly_length_dist": summarize_dist(gen_lengths),
            "known_positions_dist": summarize_dist(gen_knowns),
            "context_atoms_dist": summarize_dist(gen_ligs),
            "linclust_clusters_covered": sel_audit.get("selected_clusters"),
            "max_assemblies_per_cluster": max(
                int(k) for k in sel_audit.get("selected_count_per_cluster_histogram", {"0": 0})
            ),
        },
        "enzyme_stats": {
            "assemblies": enz_count,
            "unique_pdbs": len(part_pdbs["enzyme"]),
            "shard_files_referenced": len(enz_chunks),
            "total_residues": enz_res,
            "total_target_chain_supervised_positions": enz_sup,
            "with_nonzero_context_atoms": enz_lig,
            "with_zero_context_atoms": enz_count - enz_lig,
            "assembly_length_dist": summarize_dist(enz_lengths),
            "supervised_positions_dist": summarize_dist(enz_sups),
            "context_atoms_dist": summarize_dist(enz_ligs),
        },
        "validation_stats": {
            "assemblies": len(val_cases),
            "unique_pdbs": len(part_pdbs["validation"]),
            "pocket_positions_dist": summarize_dist(val_pocket_counts),
        },
        "test_stats": {
            "total": sum(test_group_counts.values()),
            "groups": dict(test_group_counts),
            "enzyme_families": len(test_families["enzyme"]),
            "nonenzyme_families": len(test_families["nonenzyme"]),
            "all_input_sha256_verified": True,
            "scoring_references_matched": True,
        },
        "homology_audit": indep_audit,
    }
    write_json(OUT_DIR / "verification.json", verification_doc)

    readme_text = f"""# LigandChorus 方案 A 混合训练数据集（2026-11-29）

本目录为 **方案 A（配对单阶段 80/20 混合训练）** 的冻结数据集清单与完整核验包。所有坐标分片均只读引用服务器原始路径 `{SHARDS}`，不复制底层大文件、不修改任何只读源目录。

## 1. 数据分区概览

| 分区 | 清单文件 | 组装体数 | 独立 PDB | 监督位置数 | 含配体上下文 | 监督口径 |
|---|---|---:|---:|---:|---:|---|
| 通用训练集 | `train_general.jsonl` | 50,000 | 49,447 | {gen_known:,} | {gen_lig:,} ({gen_lig/gen_count:.2%}) | 全部有效天然残基 (`residue_mask & 0 <= S < 20`) |
| 酶训练集 | `train_enzyme.jsonl` + `train_enzyme_targets.jsonl` | 5,044 | 3,570 | {enz_sup:,} | {enz_lig:,} ({enz_lig/enz_count:.2%}) | 仅监督指定目标酶链有效天然残基，其余链与配体作上下文 |
| 验证集 | `validation_structures.jsonl` + `validation.jsonl` | 128 | 128 | 128 独立簇 | 128 (100%) | 仅用于训练监控、选权与区域温度校准 |
| 冻结复测面板 | `test_panel.jsonl` + `scoring_references_*.jsonl` | 140 | 140 | 80 酶 + 60 非酶 | 140 (100%) | 选权和温度锁定后统一盲评 |

## 2. 混合采样与两阶段对齐口径

- **比例与周期**：80% 通用 / 20% 酶，每 5 个更新步（20 个样本槽位）固定分配 **16 个通用 + 4 个酶**，周期内随机混排切分为 5 个 `batch_size=4` 批次。
- **预算对齐**：总步数 **125,000 步** → 累计 **400,000 次通用抽取**（平均 8.00 次/组装体）+ **100,000 次酶抽取**（平均 19.83 次/组装体），与 `origin/main@889d38d` 已完成的两阶段训练（100k 通用 + 25k 酶）数据池、总更新步数及两组样本暴露总量严格一致。

## 3. 隔离与完整性核验

- **跨分区 PDB 重合**：通用 / 酶 / 验证 / 测试 6 组两两交集均为 **0**。
- **同源隔离**：`audits/independent_verification.json` 复核 50,000 条通用组装体与受保护集合（酶训练 + 验证 + 测试）双向 MMseqs2（30% 一致性、≥80% 双边覆盖、E-value ≤ 0.001）命中数为 **0**，跨组装体完全相同链数为 **0**。
- **全量载荷实测**：已逐条读取并校验全部 **50,000 通用 + 5,044 酶 + 128 验证 + 140 测试** 结构张量及 SHA-256，详见 `verification.json` 与 `sha256.txt`。
"""
    (OUT_DIR / "README.md").write_text(readme_text, encoding="utf-8")

    # Write sha256.txt for all files in OUT_DIR (excluding sha256.txt itself)
    all_files = sorted(
        p for p in OUT_DIR.rglob("*") if p.is_file() and p.name != "sha256.txt"
    )
    lines = [f"{digest(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in all_files]
    (OUT_DIR / "sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"DONE in {time.monotonic() - t0:.1f}s! Output written to {OUT_DIR}", flush=True)


def refresh_meta():
    v = json.loads((OUT_DIR / "verification.json").read_text(encoding="utf-8"))
    sa = json.loads((OUT_DIR / "audits/selection_audit.json").read_text(encoding="utf-8"))
    v["general_stats"]["linclust_clusters_covered"] = sa["selected_clusters"]
    v["general_stats"]["max_assemblies_per_cluster"] = max(
        int(k) for k in sa["selected_count_per_cluster_histogram"]
    )
    fams = defaultdict(set)
    for row in read_jsonl(OUT_DIR / "test_panel.jsonl"):
        fams[row["test_group"]].add(row["family_id"])
    v["test_stats"]["enzyme_families"] = len(fams["enzyme"])
    v["test_stats"]["nonenzyme_families"] = len(fams["nonenzyme"])
    write_json(OUT_DIR / "verification.json", v)
    all_files = sorted(
        p for p in OUT_DIR.rglob("*") if p.is_file() and p.name != "sha256.txt"
    )
    lines = [f"{digest(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in all_files]
    (OUT_DIR / "sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        "Refreshed metadata:",
        v["general_stats"]["linclust_clusters_covered"],
        v["general_stats"]["max_assemblies_per_cluster"],
        v["test_stats"]["enzyme_families"],
        v["test_stats"]["nonenzyme_families"],
    )


if __name__ == "__main__":
    if "--refresh-meta" in sys.argv:
        refresh_meta()
    else:
        main()
