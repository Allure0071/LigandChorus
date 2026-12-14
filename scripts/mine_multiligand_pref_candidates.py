#!/usr/bin/env python3
"""Mine zero-leakage multi-ligand and short-peptide candidates for balanced M5 preference pools.

Addresses P1-1 & P1-2 (historical multi-ligand pool had only 9-10 scored / 4-6 retained sources).
Strictly enforces:
  1. Pre-cutoff release date (`release_date <= max_release_date`, default 2025-07-31).
  2. Resolution filter (`resolution <= max_resolution`, default 2.5 A).
  3. Crystallization artifact/buffer filtering so multi-ligand entries contain >= 2 genuine
     non-artifact ligand/ion entities.
  4. Direct PDB exclusion against protected dev panels + optional cluster deduplication
     (at most 1 representative per sequence cluster) + optional bidirectional MMseqs2 (30%/80%)
     homology check against a caller-supplied dev-only FASTA.
  5. NEVER reads or touches sealed `EnzBench-Blind`.
  6. Writes strictly to a brand-new `--out-dir` (`exist_ok=False`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Iterable, Mapping, Sequence

ARTIFACT_CCDS: frozenset[str] = frozenset({
    "HOH", "DOD", "GOL", "EDO", "PEG", "PGE", "1PE", "P6G", "PG4", "2PE",
    "SO4", "PO4", "DMS", "ACT", "ACY", "MPD", "EPE", "TRS", "MES", "CIT",
    "FMT", "CL", "BR", "IOD", "NA", "K", "NO3", "SCN", "BME", "DTT", "IMD",
    "NH4", "TAR", "TLA", "MLI", "SUC", "TRE", "BCT", "CO3", "OXL", "URE",
})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_ligand_components(row: Mapping) -> list[str]:
    """Extract uppercase CCD/component tokens from metadata fields."""
    instances = row.get("ligand_instances")
    if isinstance(instances, list) and instances:
        out = [str(item.get("ccd", "")).strip().upper() for item in instances if item.get("ccd")]
        if out:
            return out
    for field in ("ligand_component", "lig_sig", "ligand_ccds"):
        val = row.get(field)
        if isinstance(val, list):
            out = [str(x).strip().upper() for x in val if str(x).strip()]
            if out:
                return out
        if isinstance(val, str) and val.strip():
            tokens = [t.strip().upper() for t in re.split(r"[+,;]+", val) if t.strip()]
            if tokens:
                return tokens
    return []


def infer_pdb4(row: Mapping) -> str:
    for field in ("pdb_id", "key", "id"):
        val = row.get(field)
        if val is not None:
            s = str(val).strip().lower()
            if len(s) >= 4 and s[:4].isalnum():
                return s[:4]
    return ""


def infer_cluster_id(row: Mapping) -> str:
    for field in ("c30_cluster", "cluster_id", "mmseqs_cluster", "family_cluster", "family_id"):
        val = row.get(field)
        if val is not None and str(val).strip():
            return str(val).strip()
    return infer_pdb4(row) or str(row.get("key", ""))


def infer_modality(row: Mapping) -> str:
    for field in ("modality", "mod", "category"):
        val = row.get(field)
        if val is not None and str(val).strip():
            return str(val).strip().lower()
    return "unknown"


def has_genuine_multi_ligand(row: Mapping, artifact_ccds: frozenset[str] = ARTIFACT_CCDS) -> bool:
    """Require >= 2 genuine non-artifact ligand/ion components (either distinct or repeated instances)."""
    comps = [c for c in parse_ligand_components(row) if c and c not in artifact_ccds]
    return len(comps) >= 2


def run_mmseqs_overlap_check(
    candidates: Sequence[dict],
    protected_fasta: Path,
    mmseqs_bin: str,
    *,
    min_seq_id: float = 0.30,
    coverage: float = 0.80,
) -> set[str]:
    """Return candidate keys that share >= 30% identity & >= 80% coverage with `protected_fasta`."""
    with tempfile.TemporaryDirectory(prefix="lc_mmseqs_pref_") as tmp:
        td = Path(tmp)
        q_fa = td / "cand.fasta"
        lines = []
        for row in candidates:
            seq = str(row.get("sequence", "")).strip().upper()
            if seq:
                lines.append(f">{row['key']}\n{seq}\n")
        if not lines:
            return set()
        q_fa.write_text("".join(lines), encoding="utf-8")
        out_tsv = td / "hits.tsv"
        cmd = [
            mmseqs_bin, "easy-search", str(q_fa), str(protected_fasta),
            str(out_tsv), str(td / "tmp"),
            "--min-seq-id", str(min_seq_id),
            "-c", str(coverage),
            "--cov-mode", "0",
            "-s", "5.7",
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"MMseqs2 failed (rc={proc.returncode}): {proc.stderr[-500:]}")
        hits = set()
        if out_tsv.is_file():
            for ln in out_tsv.read_text(encoding="utf-8").splitlines():
                parts = ln.split("\t")
                if parts and parts[0]:
                    hits.add(parts[0].strip())
        return hits


def select_candidates(
    records: Sequence[dict],
    *,
    target_counts: Mapping[str, int],
    max_release_date: str = "2025-07-31",
    max_resolution: float = 2.5,
    blocked_pdbs: Iterable[str] = (),
    existing_keys: Iterable[str] = (),
    existing_clusters: Iterable[str] = (),
    artifact_ccds: frozenset[str] = ARTIFACT_CCDS,
    require_crystal: bool = True,
) -> tuple[list[dict], dict]:
    """Filter, cluster-deduplicate, and rank candidate enzymes by resolution & novelty."""
    blocked = {str(p).strip().lower()[:4] for p in blocked_pdbs if str(p).strip()}
    existing_k = {str(k).strip() for k in existing_keys if str(k).strip()}
    existing_c = {str(c).strip() for c in existing_clusters if str(c).strip()}
    targets = {str(k).strip().lower(): int(v) for k, v in target_counts.items() if int(v) > 0}

    drop_reasons: Counter[str] = Counter()
    eligible_by_mod: dict[str, list[dict]] = defaultdict(list)

    for row in records:
        mod = infer_modality(row)
        if mod not in targets:
            drop_reasons["other_modality"] += 1
            continue
        rdate = str(row.get("release_date", "")).strip()
        if not rdate or len(rdate) < 10 or rdate > max_release_date:
            drop_reasons["release_date_blocked"] += 1
            continue
        if require_crystal:
            tier = str(row.get("tier", row.get("source_tier", "tier1"))).strip().lower()
            if "afdb" in tier or "tier2" in tier or "alphafill" in tier:
                drop_reasons["non_crystal_tier"] += 1
                continue
        res = row.get("resolution")
        if res is None or float(res) <= 0.0 or float(res) > max_resolution:
            drop_reasons["resolution_filtered"] += 1
            continue
        pdb4 = infer_pdb4(row)
        if pdb4 and pdb4 in blocked:
            drop_reasons["blocked_pdb"] += 1
            continue
        if mod == "multi_ligand" and not has_genuine_multi_ligand(row, artifact_ccds=artifact_ccds):
            drop_reasons["artifact_only_multiligand"] += 1
            continue
        eligible_by_mod[mod].append(row)

    selected: list[dict] = []
    per_mod_stats: dict[str, dict] = {}
    used_clusters = set(existing_c)

    for mod, quota in sorted(targets.items()):
        pool = eligible_by_mod.get(mod, [])
        # Prefer novel entries not in existing pool, then higher resolution (lower A), then deterministic key
        pool_sorted = sorted(
            pool,
            key=lambda r: (
                1 if str(r.get("key", "")) in existing_k else 0,
                float(r.get("resolution", 99.0)),
                str(r.get("key", "")),
            ),
        )
        chosen: list[dict] = []
        dup_cluster = 0
        for row in pool_sorted:
            if len(chosen) >= quota:
                break
            cid = infer_cluster_id(row)
            if cid in used_clusters:
                dup_cluster += 1
                continue
            used_clusters.add(cid)
            chosen.append(row)
        selected.extend(chosen)
        per_mod_stats[mod] = {
            "quota": quota,
            "eligible_after_filters": len(pool),
            "skipped_duplicate_cluster": dup_cluster,
            "selected": len(chosen),
            "quota_met": len(chosen) >= quota,
        }

    manifest = {
        "max_release_date": max_release_date,
        "max_resolution": max_resolution,
        "require_crystal": require_crystal,
        "n_input_records": len(records),
        "n_selected": len(selected),
        "drop_reasons": dict(drop_reasons),
        "per_modality": per_mod_stats,
        "selected_keys": [str(r.get("key", "")) for r in selected],
    }
    return selected, manifest


def load_blocked_pdbs(paths: Sequence[Path]) -> set[str]:
    blocked = set()
    for p in paths:
        for ln in p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("{"):
                row = json.loads(s)
                pdb4 = infer_pdb4(row)
                if pdb4:
                    blocked.add(pdb4)
            else:
                tok = s.split(",")[0].strip().lower()
                if len(tok) >= 4 and tok[:4].isalnum():
                    blocked.add(tok[:4])
    return blocked


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata-jsonl", type=Path, required=True, help="Pre-cutoff enzyme metadata JSONL (e.g. V4 or V3)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Brand-new output directory (must not exist)")
    ap.add_argument("--target-multiligand", type=int, default=60)
    ap.add_argument("--target-short-peptide", type=int, default=35)
    ap.add_argument("--max-release-date", default="2025-07-31")
    ap.add_argument("--max-resolution", type=float, default=2.5)
    ap.add_argument("--allow-non-crystal", action="store_true")
    ap.add_argument("--blocked-panel", type=Path, action="append", default=[], help="Eval panel JSONL/CSV/TXT whose PDB4 IDs must be excluded")
    ap.add_argument("--existing-pool", type=Path, default=None, help="Optional existing preference pool JSONL to deprioritize/deduplicate")
    ap.add_argument("--mmseqs-protected-fasta", type=Path, default=None, help="Optional dev-only FASTA for bidirectional MMseqs2 (30%/80%) overlap check")
    ap.add_argument("--mmseqs-bin", default="/data_raid2/lyzhao/tools/mmseqs/bin/mmseqs")
    args = ap.parse_args(argv)

    records = [json.loads(ln) for ln in args.metadata_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blocked_pdbs = load_blocked_pdbs(args.blocked_panel)

    existing_keys: set[str] = set()
    existing_clusters: set[str] = set()
    if args.existing_pool is not None:
        for ln in args.existing_pool.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("key"):
                existing_keys.add(str(r["key"]))
            cid = infer_cluster_id(r)
            if cid:
                existing_clusters.add(cid)

    targets = {}
    if args.target_multiligand > 0:
        targets["multi_ligand"] = args.target_multiligand
    if args.target_short_peptide > 0:
        targets["short_peptide"] = args.target_short_peptide

    selected, manifest = select_candidates(
        records,
        target_counts=targets,
        max_release_date=args.max_release_date,
        max_resolution=args.max_resolution,
        blocked_pdbs=blocked_pdbs,
        existing_keys=existing_keys,
        existing_clusters=existing_clusters,
        require_crystal=not args.allow_non_crystal,
    )

    mmseqs_removed = []
    if args.mmseqs_protected_fasta is not None and selected:
        hits = run_mmseqs_overlap_check(selected, args.mmseqs_protected_fasta, args.mmseqs_bin)
        mmseqs_removed = sorted(hits)
        selected = [r for r in selected if str(r.get("key", "")) not in hits]
        manifest["mmseqs_removed_keys"] = mmseqs_removed
        manifest["n_selected"] = len(selected)
        manifest["selected_keys"] = [str(r.get("key", "")) for r in selected]

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    out_jsonl = out_dir / "candidates_expanded.jsonl"
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected).encode("utf-8")
    out_jsonl.write_bytes(body)

    manifest["metadata_jsonl"] = str(args.metadata_jsonl.resolve())
    manifest["out_jsonl"] = str(out_jsonl)
    manifest["out_jsonl_sha256"] = sha256_bytes(body)
    (out_dir / "mining_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_selected": manifest["n_selected"],
        "per_modality": manifest["per_modality"],
        "mmseqs_removed": len(mmseqs_removed),
        "out_jsonl": str(out_jsonl),
    }, indent=2))


if __name__ == "__main__":
    main()
