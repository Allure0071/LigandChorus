"""Reconcile entity multiplicity with the original, non-deduplicated export."""

from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def component_counts(path: Path, labels: list[str], instances, ions: set[str]) -> dict[str, int]:
    with path.open(encoding="utf-8") as stream:
        rows = [line for line in stream if line.startswith("HETATM")]
    if not rows:
        raise ValueError(f"Empty reference inventory in {path}")

    if instances:
        counts = Counter(item["ccd"] for item in instances)
        sizes = [item["atoms"] for item in instances]
        if (set(counts) != set(labels) or any(type(n) is not int or n <= 0 for n in sizes)
                or sum(sizes) != len(rows)):
            raise ValueError(f"Inconsistent instance metadata in {path}")
        return {code: counts[code] for code in dict.fromkeys(labels)}

    # Legacy exports flatten all HETATM records into L/1. Only infer extra
    # ion copies when both the atom name and element agree at distinct sites.
    counts = Counter(labels)
    for code in counts:
        residue_ids = {line[21:27] for line in rows if line[17:20].strip().upper() == code}
        counts[code] = max(counts[code], len(residue_ids))
        if code not in ions:
            continue
        element = code.rstrip("0123456789")
        sites = [line for line in rows if line[76:78].strip().upper() == element
                 and line[12:16].strip().upper() == element]
        if len(sites) > counts[code]:
            aliases = [label for label in counts if label in ions and label.rstrip("0123456789") == element]
            if len(aliases) != 1:
                raise ValueError(f"Ambiguous component labels in {path}")
            if any(line[16] != " " for line in sites) or len({line[30:54] for line in sites}) != len(sites):
                raise ValueError(f"Ambiguous alternate or repeated records in {path}")
            counts[code] = len(sites)
    return dict(counts)


def check_cached_inputs(snapshot: Path, jobs: list[dict]) -> None:
    """A changed inventory invalidates predictions cached by name alone."""
    if not snapshot.is_file():
        return
    entries = json.loads(snapshot.read_text(encoding="utf-8"))
    old = {entry["name"]: entry["sequences"] for entry in entries}
    if len(old) != len(entries):
        raise ValueError(f"Duplicate cached input names in {snapshot}")
    changed = [job["name"] for job in jobs if job["name"] in old and old[job["name"]] != job["sequences"]]
    if changed:
        raise ValueError(f"{len(changed)} changed inputs in {snapshot}. Use a separate output directory.")


def check_wt_cache(folder: Path, jobs: list[dict]) -> None:
    """Do not accept cached files with missing or conflicting input records."""
    names = {job["name"] for job in jobs}
    if len(names) != len(jobs):
        raise ValueError("Duplicate WT input names")
    documented = set()
    for filename in ("protenix_inputs.json", "protenix_inputs_todo.json"):
        path = folder / filename
        check_cached_inputs(path, jobs)
        if path.is_file():
            documented.update(e["name"] for e in json.loads(path.read_text(encoding="utf-8")))
    for name in names - documented:
        if any((folder / "preds" / name).rglob("*.cif")):
            raise ValueError(f"Missing WT input snapshot for {name}. Use a separate output directory.")


def check_cached_context(folder: Path, inputs: dict) -> None:
    """Compare non-receptor entities before accepting a cached design run."""
    documented = set()
    snapshot = folder / "protenix_inputs.json"
    if snapshot.is_file():
        for entry in json.loads(snapshot.read_text(encoding="utf-8")):
            if entry["name"] in documented:
                raise ValueError(f"Duplicate cached job in {snapshot}")
            documented.add(entry["name"])
            key = entry["name"].rsplit("__s", 1)[0]
            if key in inputs and entry["sequences"][1:] != inputs[key]["sequences"][1:]:
                raise ValueError(f"Inventory changed for {key} in {snapshot}. Use a separate output directory.")
    full = folder / "contexts.json"
    contexts = {}
    if full.is_file():
        contexts = json.loads(full.read_text(encoding="utf-8"))
        for key, context in contexts.items():
            if key in inputs and context != inputs[key]["sequences"][1:]:
                raise ValueError(f"Inventory changed for {key} in {full}. Use a separate output directory.")

    result = folder.parent / (folder.name + ".json")
    if result.is_file():
        rows = json.loads(result.read_text(encoding="utf-8"))["per_enzyme"]
        if not rows:
            raise ValueError(f"Empty cached result: {result}")
        for row in rows:
            key = row["key"]
            samples = row["samples"]
            if key not in inputs or not samples or (key not in contexts and any(
                    f"{key}__s{sample['sample_idx']}" not in documented for sample in samples)):
                raise ValueError(f"Missing input provenance for {key} in {result}")
    for job in (folder / "preds").glob("*__s*"):
        key = job.name.rsplit("__s", 1)[0]
        if key in inputs and key not in contexts and job.name not in documented and any(job.rglob("*.cif")):
            raise ValueError(f"Missing input provenance for {job.name}")


def save_context_keys(folder: Path, inputs: dict, keys) -> None:
    """Persist non-receptor input entities for any iterable of enzyme keys."""
    folder.mkdir(parents=True, exist_ok=True)
    contexts = {}
    for key in keys:
        contexts[key] = inputs[key]["sequences"][1:]
    snapshot = folder / "contexts.json"
    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8", delete=False) as stream:
        json.dump(contexts, stream, sort_keys=True)
    Path(stream.name).replace(snapshot)


def save_context(folder: Path, inputs: dict, jobs: list) -> None:
    save_context_keys(folder, inputs, (item["anchor"]["key"] for item, _, _ in jobs))
