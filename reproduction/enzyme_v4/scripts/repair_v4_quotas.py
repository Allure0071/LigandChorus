"""Repack the existing V4 pool as a strict subset. No training or changes to source files."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

LIMITS = (10, 2)
MOD_ORDER = ("short_peptide", "covalent", "multi_ligand", "catalytic_metal", "organic_small_mol")
RICH = "train_enzyme_v4_metadata.jsonl"
CORES = "catalytic_cores/train_v4_catalytic_cores.jsonl"
MASK = "catalytic_cores/catalytic_mask.bin"
SUMMARY = "catalytic_cores/summary.json"
# Column in offsets.npy, bytes per item.
LAYOUT = {"X.bin": (0, 48), "S.bin": (0, 1), "residue_mask.bin": (0, 1),
          "chain_labels.bin": (0, 2), "loss_mask.bin": (0, 1), "Y.bin": (1, 12),
          "Y_t.bin": (1, 1), MASK: (0, 1)}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def clusters(path, ids):
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        representative, member = line.split("\t")
        if member in table or not representative:
            raise ValueError(f"Invalid cluster assignment for {member}")
        table[member] = representative
    return [table[k] for k in ids]


def select(pairs, old_count, priority, limits=LIMITS):
    """Maximum cardinality bipartite b-matching, one unit per original record."""
    totals = [Counter(col) for col in zip(*pairs)]
    fixed, active = [], []
    for i, (a, b) in enumerate(pairs):
        over = totals[0][a] > limits[0] or totals[1][b] > limits[1]
        (active if over else fixed).append(i)
    if not active:
        return fixed
    # Edges whose two endpoints are under quota can always stay.
    used = [Counter(pairs[i][j] for i in fixed) for j in range(2)]
    graph = nx.MultiDiGraph()
    n = len(active)
    base = n + 1
    # Lexicographic rewards: count, family coverage, existing slots, C95 coverage,
    # Tier-1 count, then the aggregate of deterministic within-tier ranks.
    unit = base ** 2
    graph.add_edge("end", "start", capacity=n, weight=0)
    for j in range(2):
        for cid in sorted({pairs[i][j] for i in active}):
            node = (j, cid)
            u, v = ("start", node) if j == 0 else (node, "end")
            free = limits[j] - used[j][cid]
            if not used[j][cid]:
                graph.add_edge(u, v, capacity=1, weight=-unit * base ** (3 if j == 0 else 1))
                free -= 1
            if free:
                graph.add_edge(u, v, capacity=free, weight=0)
    for rank, i in enumerate(sorted(active, key=priority.__getitem__)):
        a, b = pairs[i]
        reward = unit * (base**4 + (i < old_count) * base**2 + (priority[i][0] == 1))
        graph.add_edge((0, a), (1, b), key=i, capacity=1, weight=rank - reward)
    _, flow = nx.network_simplex(graph)
    selected = [i for i in active if flow[(0, pairs[i][0])][(1, pairs[i][1])][i]]
    # Independent max-flow bound on the number of rows, ignoring all priorities.
    graph.remove_edge("end", "start")
    check = nx.DiGraph()
    for u, v, cap in graph.edges(data="capacity"):
        total = check.get_edge_data(u, v, {}).get("capacity", 0)
        check.add_edge(u, v, capacity=total + cap)
    if len(selected) != nx.maximum_flow_value(check, "start", "end"):
        raise ValueError("Selection is not maximal")
    return sorted(fixed + selected)


def distribution(meta, pairs, indices, old_count, backups):
    result = {"count": len(indices), "old": sum(i < old_count for i in indices),
              "backups": sum(meta[i]["key"] in backups for i in indices)}
    for field in ("tier", "modality", "ec1", "sample_weight"):
        result[field] = dict(sorted(Counter(str(meta[i][field]) for i in indices).items()))
    for j, name in enumerate(("c30", "c95")):
        counts = Counter(pairs[i][j] for i in indices)
        over = {cid for cid, num in counts.items() if num > LIMITS[j]}
        old_only = over - {pairs[i][j] for i in indices if i >= old_count}
        result[name] = dict(groups=len(counts), maximum=max(counts.values()), over=len(over),
                            excess=sum(counts[a] - LIMITS[j] for a in over), old_only_over=len(old_only),
                            over_with_backup=len({pairs[i][j] for i in indices
                                                  if meta[i]["key"] in backups} & over))
    # Reference only: train_v3_stage2_enzyme.py. Draw probability != loss weight.
    for phase in ("2a", "2b"):
        draw = Counter()
        loss = Counter()
        for i in indices:
            row = meta[i]
            if phase == "2b" and row["tier"] != 1:
                continue
            w = {"covalent": 2., "multi_ligand": 1.5, "organic_small_mol": 1.25}.get(row["modality"], 1.)
            if row["ec1"] == "1":
                w *= 1.4
            draw[pairs[i][0]] += w
            loss[pairs[i][0]] += w * (row["sample_weight"] if phase == "2a" else 1.)
        result["reference_" + phase] = {
            "max_family_draw_pct": round(100 * max(draw.values()) / sum(draw.values()), 6),
            "max_family_weighted_mass_pct": round(100 * max(loss.values()) / sum(loss.values()), 6),
        }
    return result


def repair(source, output):
    pool = source / "pool"
    header = json.loads((pool / "header.json").read_text())
    meta = list(rows(pool / "meta.jsonl"))
    rich = list(rows(source / RICH))
    n, old = header["count"], header["v3_kept"]
    if len(meta) != n or len(rich) != n or len({m["key"] for m in meta}) != n:
        raise ValueError("Wrong row count or duplicate keys")
    ids = ["OLD_" + m["key"] if i < old else rich[i]["id"] for i, m in enumerate(meta)]
    if len(set(ids)) != n:
        raise ValueError("Duplicate unified IDs")
    pairs = list(zip(*(clusters(source / f"u_c{t}_cluster.tsv", ids) for t in (30, 95))))
    backups = {r["id"] for kind in ("tier1", "tier2_a")
               for r in rows(source / f"v4_new_{kind}_backups.jsonl")}
    priority = []
    for i, (m, r) in enumerate(zip(meta, rich)):
        if any(m[k] != r[k] for k in ("key", "tier", "modality", "ec1", "sample_weight", "residues")):
            raise ValueError(f"Metadata mismatch at {i}")
        if m["unified_c30_id"] != pairs[i][0] or r["role"] != "train":
            raise ValueError(f"Invalid input at {i}")
        priority.append((m["tier"], m["ec1"] != "7", MOD_ORDER.index(m["modality"]),
                         m["key"] in backups, not r.get("hq_crown", False),
                         float(r.get("resolution") or 99) if m["tier"] == 1 else 99, m["key"]))
    keep = select(pairs, old, priority)
    before = distribution(meta, pairs, range(n), old, backups)
    after = distribution(meta, pairs, keep, old, backups)
    if any(after[k]["over"] for k in ("c30", "c95")) or after["c30"]["groups"] != before["c30"]["groups"]:
        raise ValueError("Quota or family coverage failure")
    audit = dict(before=before, after=after, removed=n-len(keep), networkx=nx.__version__,
                 max_cardinality_verified=True)
    print(json.dumps(audit, indent=2), flush=True)
    if output is None:
        return

    offsets = np.load(pool / "offsets.npy", allow_pickle=False)
    if offsets.shape != (n + 1, 2) or offsets[0].any() or not np.array_equal(
        np.diff(offsets, axis=0), [[m["residues"], m["atoms"]] for m in meta]
    ):
        raise ValueError("Source offsets do not agree with metadata")
    core_summary = json.loads((pool / SUMMARY).read_text())
    for name, digest in {**header["file_sha256"], MASK: core_summary["mask_sha256"]}.items():
        if sha(pool / name) != digest:
            raise ValueError(f"Source checksum mismatch: {name}")
    dates = json.loads((source / "rcsb_release_dates.json").read_text())
    for i in keep:
        m = meta[i]
        pdbs = [m["pdb_id"]] if m["tier"] == 1 else rich[i]["donor_pdbs"]
        if not pdbs:
            raise ValueError(f"Missing provenance: {m['key']}")
        for pdb in pdbs:
            date = dates[pdb[:4].lower()]["release_date"]
            if not date or date > "2025-07-31" or (m["tier"] == 1 and m["release_date"] != date):
                raise ValueError(f"Date mismatch: {m['key']}")
    output.mkdir(exist_ok=False)
    (output / "catalytic_cores").mkdir()
    logs = output / "audit"
    logs.mkdir()
    new_idx = {i: j for j, i in enumerate(keep)}
    new_off = np.zeros((len(keep) + 1, 2), dtype=np.int64)
    new_off[1:] = np.cumsum(np.diff(offsets, axis=0)[keep], axis=0)
    np.save(output / "offsets.npy", new_off)
    # Merge consecutive retained runs. Check every stream on readback.
    runs = np.split(np.asarray(keep), np.flatnonzero(np.diff(keep) != 1) + 1)
    for name, (col, width) in LAYOUT.items():
        if (pool / name).stat().st_size != offsets[-1, col] * width:
            raise ValueError(f"Wrong source size: {name}")
        expected = hashlib.sha256()
        with (pool / name).open("rb") as src, (output / name).open("xb") as dest:
            for group in runs:
                start = int(offsets[group[0], col]) * width
                size = int(offsets[group[-1] + 1, col]) * width - start
                src.seek(start)
                while size:
                    chunk = src.read(min(size, 1024 * 1024))
                    if not chunk:
                        raise ValueError(f"Short read: {name}")
                    dest.write(chunk)
                    expected.update(chunk)
                    size -= len(chunk)
        if (output / name).stat().st_size != new_off[-1, col] * width or sha(output / name) != expected.hexdigest():
            raise ValueError(f"Bad output: {name}")

    counts = [Counter(pairs[i][j] for i in keep) for j in range(2)]
    with (output / "meta.jsonl").open("x", encoding="utf-8") as simple, \
         (output / RICH).open("x", encoding="utf-8") as full, \
         (logs / "index.tsv").open("x", encoding="utf-8") as index:
        index.write("old_idx\tnew_idx\tkey\tcluster_member\tc30\tc95\tv4_backup\tbinding_quota_if_removed\n")
        for i, (a, b) in enumerate(pairs):
            m = meta[i]
            reason = ""
            if i in new_idx:
                for row, f in ((m, simple), (rich[i], full)):
                    updated = dict(row, source_c30_id=row["c30_id"], source_c95_id=row["c95_id"],
                                   c30_id=a, c95_id=b, unified_c30_id=a, unified_c95_id=b)
                    f.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n")
            else:
                reason = "+".join(tag for j, tag in enumerate(("C30", "C95"))
                                  if counts[j][pairs[i][j]] == LIMITS[j])
                if not reason:
                    raise ValueError("Unexplained removal")
            index.write("\t".join(map(str, (i, new_idx.get(i, ""), m["key"], ids[i], a, b,
                                           int(m["key"] in backups), reason))) + "\n")
    with (logs / "quotas.tsv").open("x", encoding="utf-8") as f:
        f.write("quota\tcluster\tbefore\tafter\tlimit\n")
        for j, tag in enumerate(("C30", "C95")):
            for cid, num in sorted(Counter(pair[j] for pair in pairs).items()):
                f.write(f"{tag}\t{cid}\t{num}\t{counts[j][cid]}\t{LIMITS[j]}\n")

    covered_tier, covered_mod, sources = Counter(), Counter(), Counter()
    mask = np.memmap(output / MASK, mode="r", dtype=np.uint8)
    reconstructed = np.zeros_like(np.asarray(mask))
    with (output / CORES).open("x", encoding="utf-8") as f:
        for c in rows(pool / CORES):
            i = c["idx"]
            if c["key"] != meta[i]["key"]:
                raise ValueError("Core key mismatch")
            if i not in new_idx:
                continue
            c["idx"] = j = new_idx[i]
            start, end = new_off[j:j+2, 0]
            positions = c["fixed_positions"]
            if min(positions) < 0 or max(positions) >= end - start:
                raise ValueError("Core index out of bounds")
            reconstructed[start:end][positions] = 1
            covered_tier[f"tier_{c['tier']}"] += 1
            covered_mod[c["modality"]] += 1
            sources.update(c["sources"])
            f.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")
    if not np.array_equal(mask, reconstructed):
        raise ValueError("Core metadata / mask mismatch")
    covered = sum(covered_tier.values())
    lengths, atoms = map(int, new_off[-1])
    summary = dict(total_entries=len(keep), covered_entries=covered, coverage_rate=round(covered/len(keep), 4),
                   total_residues=lengths, catalytic_residues_masked=int(mask.sum()), mask_bytes=mask.size,
                   mask_sha256=sha(output / MASK), by_tier={"tier_"+t: k for t, k in after["tier"].items()},
                   covered_by_tier=covered_tier, by_modality=after["modality"], covered_by_modality=covered_mod,
                   source_counts=sources, mean_fixed_per_covered=round(int(mask.sum()) / max(covered, 1), 2))
    dump(output / SUMMARY, summary)
    sizes = {f: (output / f).stat().st_size for f in header["file_bytes"]}
    revised = dict(header, count=len(keep), total_residues=lengths, total_atoms=atoms,
                   total_bytes=sum(sizes.values()), file_bytes=sizes,
                   file_sha256={f: sha(output / f) for f in sizes},
                   source=header["source"] + " / quota_v1", tier1_count=after["tier"]["1"],
                   tier2_count=after["tier"]["2"], unified_c30_families=len(counts[0]),
                   unified_c95_clusters=len(counts[1]), modalities=after["modality"], ec1=after["ec1"],
                   v3_kept=after["old"], v4_new_kept=len(keep)-after["old"])
    revised["removed_v3"]["joint_quota"] = old - after["old"]
    revised["removed_new"]["joint_quota"] = n - old - revised["v4_new_kept"]
    dump(output / "header.json", revised)
    audit.update(date_checks=len(keep), source_header_sha256=sha(pool / "header.json"),
                 source_hashes={f.name: sha(f) for f in sorted(source.glob("*.*")) if f.is_file()},
                 source_meta_sha256=sha(pool / "meta.jsonl"), source_cores_sha256=sha(pool / CORES),
                 mask_positions_verified=True, script_sha256=sha(Path(__file__)),
                 output_hashes={str(f.relative_to(output)): sha(f) for f in sorted(output.rglob("*")) if f.is_file()})
    dump(logs / "repair.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Snapshot directory containing pool/ and audit inputs")
    parser.add_argument("--output", type=Path, help="New directory. Omit to preview counts only.")
    args = parser.parse_args()
    repair(args.source, args.output)
