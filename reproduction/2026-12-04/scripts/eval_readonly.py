from collections import defaultdict
import importlib.util
import inspect
import json
from pathlib import Path
from statistics import mean
import sys

import torch

root = Path(sys.argv[1])
out = Path(sys.argv[2])
def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

bench = load_module(root / "bench_5090_fair_and_valv3.py", "valv3_archive_eval")
post = load_module(root / "train_eval_v23_posttrain_verified.py", "enzbench_archive_eval")
paths = {
    "base": post.V23_WEIGHTS,
    "context16": root / "v23_posttrain_results/v23_qm_dpo/v23_qm_dpo_last.pt",
    "context25": root / "v23_qmdpo_context25/qm_dpo_context25/qm_dpo_context25_last.pt",
}
models = {name: post.load_v23(path)[0].eval() for name, path in paths.items()}
source = inspect.getsource(bench.benchmark_val_v3)
header = "def benchmark_val_v3(ar_model, e18_model, v22_model, v23_model):"
assert source.count(header) == 1
source = source.replace(header, "def audit_val_v3(models):", 1)
start = source.index("        tok_ar, _ = run_ar")
end = source.index("        for mname, tok in runs:", start)
source = source[:start] + '''        runs = [(name, run_v2(model, feat_design, seed, 0.28, 0.43)[0])
                for name, model in models.items()]

''' + source[end:]
source = source.replace("across all 4 models", "across 3 fixed checkpoints")
scope = dict(vars(bench))
exec(compile(source, str(bench.__file__), "exec"), scope)
with torch.inference_mode():
    val = scope["audit_val_v3"](models)
past_val = json.loads((root / "fair_5090_and_valv3_report.json").read_text())["val_v3_294_breakdown"]["v2_3_200k"]
print("VAL_BASE_REPRODUCED", val["base"] == past_val, flush=True)
for name, arm in val.items():
    print("VAL", name, arm["overall"], {k: v["mean"]["pocket_recovery"] for k,v in arm["by_subset"].items()}, flush=True)

panel_path = post.ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl"
panel = {row["key"]:row for row in (json.loads(x) for x in panel_path.read_text().splitlines() if x)}
previous = json.loads((root / "v23_qmdpo_context25/comparison.json").read_text())["enzbench_dev"]
original = post.score_panel
scores = {}
for name, model in models.items():
    per_case = {}
    def capture(refs, predictions, samples):
        score = original(refs, predictions, samples)
        for key, case in zip(refs, score["cases"]):
            per_case[key] = case["models"]["arm"]
        return score
    post.score_panel = capture
    assert post.eval_on_enzbench_dev(model) == previous[name], name
    assert set(per_case) == set(panel)
    scores[name] = per_case
    print("DEV_REPRODUCED", name, flush=True)
groups = defaultdict(list)
for key,row in panel.items():
    if row["group"] == "enzyme_dev" and row["is_post_lmpnn"]:
        groups[row["modality"]].append(key)
assert sum(map(len,groups.values())) == 12
late = {}
for key, subset in sorted(groups.items()):
    breakdown = {"n":len(subset)}
    for arm, values in scores.items():
        before = scores["base"]
        differences = [values[k]["pocket_recovery"] - before[k]["pocket_recovery"] for k in subset]
        breakdown[arm] = {
            "pocket_mean":mean(values[k]["pocket_recovery"] for k in subset),
            "delta_pp":100*mean(differences),
            "declined":sum(v < -1e-8 for v in differences),
        }
    late[key] = breakdown
    print("DEV_LATE_SLICE", key, breakdown, flush=True)
result = {"val_v3_base_reproduced":val["base"] == past_val, "val_v3":val, "enzbench_late_subset_by_modality":late}
(out / "diagnostic_summary.json").write_text(json.dumps(result,indent=2)+"\n")
print("DONE", out / "diagnostic_summary.json", flush=True)
