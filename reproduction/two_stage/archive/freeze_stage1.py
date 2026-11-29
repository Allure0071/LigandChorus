"""Freeze 50,000 stage-1 pointers after the cross-dataset and duplicate-chain screens."""
import hashlib
import heapq
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 20261128
LIMIT = 50000


def read_rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def hit_ids(name, column):
    with (ROOT / name).open() as f:
        return {line.split("\t", 2)[column] for line in f if line.strip()}


def main():
    receipt = json.loads((ROOT / "cluster_preflight.json").read_text())
    source = Path("/data_raid/yxhuang/ligandmpnn_formal_abc/data/manifest_strict.jsonl")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["base_sha"]
    original = {r["key"]: r for r in map(json.loads, source.read_text().splitlines()) if r["split"] == "train"}
    assert len(original) == 204571
    query_map = json.loads((ROOT / "query_members.json").read_text())
    external = set(json.loads((ROOT / "excluded_exact_or_missing.json").read_text()))
    for q in hit_ids("hits.tsv", 0) | hit_ids("reverse_hits.tsv", 1):
        external.update(query_map[q])
    protected = {hashlib.sha256(s.strip().encode()).hexdigest() for s in
                 (ROOT / "protected_chains.fasta").read_text().splitlines() if not s.startswith(">")}
    observed_hits = hit_ids("observed_hits.tsv", 0) | hit_ids("observed_reverse_hits.tsv", 1) | protected
    observed = {r["key"]: set(r["chains"]) for r in read_rows("observed_chains.jsonl")}
    groups = {}
    with (ROOT / "chain_group_cluster.tsv").open() as f:
        for line in f:
            rep, seq = line.rstrip().split("\t")
            groups[seq] = rep
    native = defaultdict(set)
    frame = pd.read_pickle("/data_raid/yxhuang/downloads/all_data/pdb_dataset/cluster_representative_add_bromo.pkl")
    for chain, seq in frame[["chain", "sequence"]].itertuples(index=False):
        key = chain.lower().split("-", 1)[0]
        if key in observed:
            native[key].add(hashlib.sha256("".join(str(seq).split()).upper().encode()).hexdigest())

    candidates = read_rows("candidate_keys_after_id_and_mapped_cluster_screen.jsonl") + read_rows("unmapped_candidate_keys.jsonl")
    assert set(observed) == {r["key"] for r in candidates}
    # Remove an entire PDB if any observed chain in its candidate assemblies matches a protected set.
    for r in candidates:
        if (observed[r["key"]] | native[r["key"]]) & observed_hits:
            external.add(r["pdb_id"].lower())
    external_clean = [r["key"] for r in candidates if r["pdb_id"].lower() not in external and observed[r["key"]]]
    marks = {k: observed[k] | native[k] for k in external_clean}
    cluster_sets = {k: {groups[s] for s in observed[k]} for k in external_clean}
    rng = random.Random(SEED)
    priorities = {k:rng.random() for k in sorted(external_clean)}
    counts = Counter()
    def priority(k):
        loads = [counts[g] for g in cluster_sets[k]]
        return max(loads), sum(loads), len(marks[k]), priorities[k], k
    queue = [priority(k) for k in external_clean]
    heapq.heapify(queue)
    used, selected = set(), []
    while queue and len(selected) < LIMIT:
        old = heapq.heappop(queue)
        k = old[-1]
        if used & marks[k]:
            continue
        current = priority(k)
        if current != old:
            heapq.heappush(queue, current)
            continue
        selected.append(k)
        used.update(marks[k])
        counts.update(cluster_sets[k])
    summary = {"external_screened_assemblies":len(external_clean), "requested":LIMIT,
               "selected":len(selected),"seed":SEED,"distinct_selected_pdbs":len({original[k]["pdb_id"] for k in selected}),
               "eligible_clusters":len({g for k in external_clean for g in cluster_sets[k]}),
               "selected_clusters":len(counts),"selected_count_per_cluster_histogram":dict(Counter(counts.values())),
               "labelled_context_counts":dict(Counter("positive" if original[k]["ligand_heavy_atoms"] else "zero" for k in selected)),
               "unique_native_or_observed_chain_hashes":len(used), "pool_sha256":receipt["base_sha"]}
    assert len(used) == sum(len(marks[k]) for k in selected)
    if len(selected) == LIMIT:
        path = ROOT / "stage1_manifest.jsonl"
        payload = "".join(json.dumps(original[k], sort_keys=True)+"\n" for k in sorted(selected)).encode()
        path.write_bytes(payload)
        summary["stage1_sha256"] = hashlib.sha256(payload).hexdigest()
    (ROOT / "selection_audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if len(selected) != LIMIT:
        raise RuntimeError("The balanced disjoint-chain selection fell short; no training manifest was frozen.")


if __name__ == "__main__":
    main()
