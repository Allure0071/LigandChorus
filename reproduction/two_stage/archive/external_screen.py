"""Read-only coordinate manifests; write screening intermediates in the experiment directory."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = Path("/data/lyzhao/projects/LigandChorus")
sys.path.insert(0, str(REPO))
from ligandchorus.records import RecordStore

PEER = REPO / "reproduction/2026-11-27"
PRIOR = Path("/data_raid/yxhuang/ligandmpnn_data_audit/homology")
AA = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWYX", dtype="S1")


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def fasta(path):
    key, fragments = None, []
    with path.open() as f:
        for line in f:
            if line.startswith(">"):
                if key is not None:
                    yield key, "".join(fragments)
                key, fragments = line[1:].strip(), []
            else:
                fragments.append(line.strip())
    if key is not None:
        yield key, "".join(fragments)


def main():
    assets = json.loads((PEER / "assets.json").read_text())
    cfg = json.loads((PEER / "configs/resident_benchmark.json").read_text())
    manifest = Path(assets["files"]["training_manifest"]["path"])
    enzyme_and_valid = rows(manifest)
    test = rows(cfg["panel"]["path"])
    protected_pdbs = {r["pdb_id"].lower() for r in enzyme_and_valid} | {r["key"].lower() for r in test}
    candidates = rows(ROOT / "candidate_keys_after_id_and_mapped_cluster_screen.jsonl") + rows(ROOT / "unmapped_candidate_keys.jsonl")
    candidate_pdbs = {r["pdb_id"].lower() for r in candidates}
    assert candidate_pdbs.isdisjoint(protected_pdbs)
    queries = defaultdict(set)
    references = set()
    protected_reference_pdbs = set()
    for name, map_name in (("query.fasta", "query_map.json"), ("protected.fasta", "reference_map.json")):
        memberships = json.loads((PRIOR / map_name).read_text())
        for key, seq in fasta(PRIOR / name):
            pdbs = {p.lower() for group in memberships[key].values() for p in group}
            match = protected_pdbs & pdbs
            if match:
                references.add(seq)
                protected_reference_pdbs.update(match)
            for pdb in pdbs & candidate_pdbs:
                queries[seq].add(pdb)
    store = RecordStore(manifest, Path(assets["directories"]["training_shard_root"]))
    for row in sorted(enzyme_and_valid, key=lambda r:(r.get("shard",""), r.get("index",0))):
        struct = store.read(row)
        for label in np.unique(struct["chain_labels"]):
            seq = AA[struct["S"][struct["chain_labels"] == label]].tobytes().decode()
            if seq and set(seq) != {"X"}:
                references.add(seq)
                protected_reference_pdbs.add(row["pdb_id"].lower())
    for source in cfg["references"].values():
        for item in rows(source["path"]):
            references.add(item["native_sequence"])
            protected_reference_pdbs.add(item["key"].lower())
    assert protected_pdbs <= protected_reference_pdbs
    query_ids = {}
    with (ROOT / "candidate_chains.fasta").open("w") as q:
        for i, seq in enumerate(sorted(queries)):
            q.write(f">q{i}\n{seq}\n")
            query_ids[f"q{i}"] = sorted(queries[seq])
    with (ROOT / "protected_chains.fasta").open("w") as f:
        for i, seq in enumerate(sorted(references)):
            f.write(f">r{i}\n{seq}\n")
    exact_pdbs = {p for seq in references & queries.keys() for p in queries[seq]}
    missing_pdbs = candidate_pdbs - {p for seq in queries for p in queries[seq]}
    (ROOT / "query_members.json").write_text(json.dumps(query_ids))
    (ROOT / "excluded_exact_or_missing.json").write_text(json.dumps(sorted(exact_pdbs | missing_pdbs)))
    print(json.dumps({"unique_candidate_sequences":len(queries), "unique_protected_sequences":len(references),
                      "candidate_pdbs": len(candidate_pdbs), "exact_protected_match_pdbs":len(exact_pdbs),
                      "candidate_pdbs_missing_sequence":len(missing_pdbs)}), flush=True)


if __name__ == "__main__":
    main()
