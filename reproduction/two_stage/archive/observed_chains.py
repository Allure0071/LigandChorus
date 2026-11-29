"""Index the deposited token sequences by assembly. Keep multiplicity within a homomer."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, "/data/lyzhao/projects/LigandChorus")
from ligandchorus.records import RecordStore

manifest = Path("/data_raid/yxhuang/ligandmpnn_formal_abc/data/manifest_strict.jsonl")
assert sha256(manifest.read_bytes()).hexdigest() == json.loads((ROOT/"cluster_preflight.json").read_text())["base_sha"]
selected = {json.loads(line)["key"] for name in ("candidate_keys_after_id_and_mapped_cluster_screen.jsonl", "unmapped_candidate_keys.jsonl")
            for line in (ROOT/name).read_text().splitlines()}
entries = sorted((r for r in map(json.loads, manifest.read_text().splitlines()) if r["key"] in selected),
                 key=lambda r:(r.get("shard",""),r.get("index",0)))
assert len(entries) == len(selected)
store = RecordStore(manifest, manifest.parent)
alphabet = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWYX",dtype="S1")
sequence_ids = {}
with (ROOT/"observed_chains.jsonl").open("w") as output, (ROOT/"observed_unique.fasta").open("w") as fasta:
    for i,row in enumerate(entries):
        example = store.read(row)
        chains = set()
        for label in np.unique(example["chain_labels"]):
            seq = alphabet[example["S"][example["chain_labels"]==label]].tobytes().decode()
            if not seq or set(seq)=={"X"}:
                chains.clear()
                break
            if seq not in sequence_ids:
                name = sha256(seq.encode()).hexdigest()
                sequence_ids[seq] = name
                fasta.write(f">{name}\n{seq}\n")
            chains.add(sequence_ids[seq])
        output.write(json.dumps({"key":row["key"],"chains":sorted(chains)})+"\n")
        if (i+1)%20000==0: print(i+1,len(sequence_ids),flush=True)
print(json.dumps({"indexed_assemblies":len(entries),"unique_observed_seqs":len(sequence_ids)}),flush=True)
