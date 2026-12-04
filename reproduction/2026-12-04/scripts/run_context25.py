import hashlib
import json
import math
from pathlib import Path
import sys
import types
from collections import defaultdict

import numpy as np
import torch

root = Path(sys.argv[1])
out = root / "v23_qmdpo_context25"
src = root / "train_eval_v23_posttrain_verified.py"
past = root / "v23_posttrain_results"
frozen_pairs = past / "v23_qmdpo_cleaned_pairs.jsonl"
old_weights = past / "v23_qm_dpo" / "v23_qm_dpo_last.pt"
baseline_report = past / "v23_posttrain_enzbench_report.json"
expected = {
    src: "56b2868b3663849cc896d40bd89d53914b7e028d08753bd600796af8cd1e9ec3",
    frozen_pairs: "0e847cb91d3b0af9b4a5b3029b04731fa8494b31dbbf8f3e0e3ee330a94fa327",
    old_weights: "869c164ba9eb62eead6878a6e998f5cd3bfa14ccfb661ee21cd9dadb61f78e80",
    baseline_report: "9854eab1dcbdb664f296facc520983385ebb5a88b859e54095c3b356b7aa25e7",
}
for path, digest in expected.items():
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path

source = src.read_text(encoding="utf-8")
old = "structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=16)"
new = "structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)"
assert source.count(old) == 1
paired = types.ModuleType("ligandchorus_qmdpo_context25")
paired.__file__ = str(src)
exec(compile(source.replace(old, new, 1), str(src), "exec"), paired.__dict__)
paired.OUT_DIR = out
pairs = [json.loads(line) for line in frozen_pairs.read_text().splitlines() if line.strip()]
assert len(pairs) == 567 and len({row["key"] for row in pairs}) == 132
previous = json.loads(baseline_report.read_text())
print("Frozen inputs verified. Reusing 567 preference pairs across 132 structures.", flush=True)
base_model, _ = paired.load_v23(paired.V23_WEIGHTS)
feature_cache = paired.cache_encodings(pairs, base_model)
del base_model
torch.cuda.empty_cache()
print("25-atom cache ready:", len(feature_cache), flush=True)
weights25, train_stats = paired.train_arm("qm_dpo_context25", "qm_dpo", pairs, feature_cache)
expected_updates = previous["training"]["v23_qm_dpo"]["updates"]
assert train_stats["updates"] == expected_updates
del feature_cache
torch.cuda.empty_cache()

def state_dict(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    return data.get("model_state_dict", data)

base_state = state_dict(paired.V23_WEIGHTS)
state25 = state_dict(weights25)
assert set(base_state) == set(state25)
frozen = [key for key in base_state if key.startswith("ligandmpnn.")]
assert frozen and all(torch.equal(base_state[key], state25[key]) for key in frozen)
assert any(not torch.equal(base_state[key], state25[key]) for key in base_state if key not in frozen)
del base_state, state25

panel_path = paired.ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl"
panel = {row["key"]: row for row in (json.loads(line) for line in panel_path.read_text().splitlines() if line.strip())}
all_scores, metrics = {}, {}
original_scorer = paired.score_panel
runs = {"base": paired.V23_WEIGHTS, "context16": old_weights, "context25": weights25}
for name, weight in runs.items():
    case_metrics = {}
    def capture(refs, predictions, samples):
        scored = original_scorer(refs, predictions, samples)
        for key, case in zip(refs, scored["cases"]):
            case_metrics[key] = case["models"]["arm"]
        return scored
    paired.score_panel = capture
    model, _ = paired.load_v23(weight)
    result = paired.eval_on_enzbench_dev(model)
    if name in ("base", "context16"):
        control = {"base": "v2_3_base", "context16": "v2_3_qm_dpo"}[name]
        assert result == previous["enzbench_dev"][control], name
    assert set(case_metrics) == set(panel)
    all_scores[name] = case_metrics
    metrics[name] = result
    del model
    torch.cuda.empty_cache()
    print("Evaluated", name, len(case_metrics), flush=True)

enz = [key for key, row in panel.items() if row["group"] == "enzyme_dev"]
groups = {
    "enzyme_all81": enz,
    "enzyme_late12": [key for key in enz if panel[key]["is_post_lmpnn"]],
    "enzyme_other69": [key for key in enz if not panel[key]["is_post_lmpnn"]],
}
families = defaultdict(list)
for key, row in panel.items():
    if row["group"] == "nonenzyme_60":
        families[row["family_id"]].append(key)
assert [len(v) for v in groups.values()] == [81, 12, 69]
assert len(families) == 7 and sum(map(len, families.values())) == 60
rng = np.random.default_rng(20261204)

def summarize(values):
    values = np.asarray(values, dtype=float)
    samples = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return {
        "n": len(values),
        "mean_pp": round(float(values.mean()) * 100, 3),
        "paired_bootstrap_95_pp": [round(float(v) * 100, 3) for v in np.quantile(samples, (.025, .975))],
        "improved": int((values > 1e-8).sum()),
        "declined": int((values < -1e-8).sum()),
        "ties": int((np.abs(values) <= 1e-8).sum()),
    }

comparisons = {}
for comparator in ("base", "context16"):
    first, second = all_scores["context25"], all_scores[comparator]
    pocket = "pocket_recovery"
    result = {
        key: summarize([first[case][pocket] - second[case][pocket] for case in group])
        for key, group in groups.items()
    }
    result["nonenzyme_7family_macro"] = summarize([
        np.median([first[key][pocket] for key in rows]) - np.median([second[key][pocket] for key in rows])
        for rows in families.values()
    ])
    comparisons["context25_minus_" + comparator] = result
    print("Paired comparison", comparator, json.dumps(result), flush=True)

report = {
    "variable": "Training-time maximum ligand context atom count in cache_encodings",
    "context_atoms": {"context16": 16, "context25": 25},
    "reference_trainer_sha256": expected[src],
    "source_weights": {"base_sha256": paired.sha256_file(paired.V23_WEIGHTS), "context16_sha256": expected[old_weights]},
    "frozen_pair_file_sha256": expected[frozen_pairs],
    "train_seed": 2026,
    "optimizer_updates": expected_updates,
    "encoder_tensor_count_unchanged": len(frozen),
    "training": train_stats,
    "enzbench_dev": metrics,
    "paired_comparisons": comparisons,
}
tmp = out / "comparison.json.pending"
tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
tmp.replace(out / "comparison.json")
print("DONE", str(out / "comparison.json"), flush=True)
