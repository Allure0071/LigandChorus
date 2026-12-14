"""Stratified and source-balanced sampling for Stage-3 M5 QM-DPO preference pairs.

Pure Python standard-library module (zero PyTorch dependency) so it can be unit-tested
offline and imported cleanly by `scripts/train_v3_m5.py`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Mapping, Sequence

DEFAULT_MODALITY_WEIGHTS: dict[str, float] = {
    "organic_small_mol": 0.25,
    "catalytic_metal": 0.25,
    "covalent": 0.20,
    "multi_ligand": 0.15,
    "short_peptide": 0.15,
}


def infer_pair_source(row: Mapping) -> str:
    """Return a stable source identifier for a preference pair record."""
    for field in ("source_key", "source", "key", "pdb_id"):
        val = row.get(field)
        if val is not None and str(val).strip():
            return str(val).strip()
    raise ValueError(f"Preference pair missing source identifier: {sorted(row.keys())}")


def infer_pair_modality(row: Mapping) -> str:
    """Return normalized modality label for a preference pair record."""
    for field in ("modality", "mod", "category"):
        val = row.get(field)
        if val is not None and str(val).strip():
            return str(val).strip().lower()
    return "unknown"


def infer_pair_pdb4(row: Mapping) -> str:
    """Extract lowercase 4-character PDB code when present."""
    for field in ("pdb_id", "source_key", "key"):
        val = row.get(field)
        if val is not None:
            s = str(val).strip().lower()
            if len(s) >= 4 and s[:4].isalnum():
                return s[:4]
    return ""


def parse_modality_weights(spec: str | Mapping[str, float] | None) -> dict[str, float] | None:
    """Parse CLI modality-weight specification: 'default', 'equal', JSON dict, or dict."""
    if spec is None:
        return dict(DEFAULT_MODALITY_WEIGHTS)
    if isinstance(spec, Mapping):
        out = {str(k).strip().lower(): float(v) for k, v in spec.items()}
    else:
        text = str(spec).strip()
        if not text or text.lower() == "default":
            return dict(DEFAULT_MODALITY_WEIGHTS)
        if text.lower() == "equal":
            return None
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("--modality-weights JSON must be an object mapping modality -> weight")
        out = {str(k).strip().lower(): float(v) for k, v in parsed.items()}
    if any(v < 0.0 for v in out.values()) or sum(out.values()) <= 0.0:
        raise ValueError(f"Invalid modality weights: {out}")
    return out


def effective_count(counts: Iterable[int]) -> float:
    """Kish effective sample size N_eff = (sum c_i)^2 / sum(c_i^2)."""
    vals = [int(c) for c in counts if int(c) > 0]
    if not vals:
        return 0.0
    total = sum(vals)
    denom = sum(v * v for v in vals)
    return round((total * total) / denom, 3)


def validate_preference_pool_provenance(
    pairs: Sequence[Mapping],
    *,
    blocked_pdbs: Iterable[str] = (),
) -> dict:
    """Audit pair pool for duplicate ordered pairs and direct PDB overlap against eval panels."""
    blocked = {str(p).strip().lower()[:4] for p in blocked_pdbs if str(p).strip()}
    seen_ordered = set()
    dup_ordered = 0
    blocked_hits = set()
    by_mod_pairs: Counter[str] = Counter()
    by_mod_sources: dict[str, set[str]] = defaultdict(set)
    by_source: Counter[str] = Counter()

    for row in pairs:
        src = infer_pair_source(row)
        mod = infer_pair_modality(row)
        by_mod_pairs[mod] += 1
        by_mod_sources[mod].add(src)
        by_source[src] += 1

        w = str(row.get("winner_seq", ""))
        l = str(row.get("loser_seq", ""))
        sig = (src, w, l)
        if sig in seen_ordered:
            dup_ordered += 1
        seen_ordered.add(sig)

        pdb4 = infer_pair_pdb4(row)
        if pdb4 and pdb4 in blocked:
            blocked_hits.add(pdb4)

    total_pairs = len(pairs)
    per_mod = {}
    for mod in sorted(by_mod_pairs):
        n_p = by_mod_pairs[mod]
        per_mod[mod] = {
            "sources": len(by_mod_sources[mod]),
            "pairs": n_p,
            "pair_share_pct": round(100.0 * n_p / total_pairs, 2) if total_pairs else 0.0,
        }
    return {
        "n_pairs": total_pairs,
        "n_unique_sources": len(by_source),
        "effective_sources": effective_count(by_source.values()),
        "duplicate_ordered_pairs": dup_ordered,
        "blocked_pdb_overlap": sorted(blocked_hits),
        "per_modality": per_mod,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PreferencePairSampler:
    """Supports `uniform`, `source_balanced`, and `modality_balanced` sampling with full audit logs."""

    VALID_MODES = ("uniform", "source_balanced", "modality_balanced")

    def __init__(
        self,
        pairs: Sequence[dict],
        *,
        mode: str = "uniform",
        modality_weights: str | Mapping[str, float] | None = "default",
        max_pairs_per_source: int = 0,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported pair sampling mode '{mode}'. Choose from {self.VALID_MODES}")
        if not pairs:
            raise ValueError("Cannot build PreferencePairSampler from empty pair list")
        if max_pairs_per_source < 0:
            raise ValueError("max_pairs_per_source must be >= 0")

        self.mode = mode
        self.max_pairs_per_source = int(max_pairs_per_source)

        # Optionally cap pairs per source (deterministic prefix order) before building index
        by_src_raw: dict[str, list[dict]] = defaultdict(list)
        kept_pairs: list[dict] = []
        for row in pairs:
            src = infer_pair_source(row)
            if self.max_pairs_per_source > 0 and len(by_src_raw[src]) >= self.max_pairs_per_source:
                continue
            by_src_raw[src].append(row)
            kept_pairs.append(row)

        self.pairs: list[dict] = kept_pairs
        self.by_source: dict[str, list[dict]] = dict(by_src_raw)
        self.source_keys: list[str] = sorted(self.by_source)

        by_mod_src: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for row in self.pairs:
            by_mod_src[infer_pair_modality(row)][infer_pair_source(row)].append(row)
        self.by_modality_sources: dict[str, list[str]] = {
            mod: sorted(src_map) for mod, src_map in sorted(by_mod_src.items())
        }
        self.modalities: list[str] = sorted(self.by_modality_sources)

        parsed_w = parse_modality_weights(modality_weights)
        if parsed_w is None:
            raw_w = [1.0 for _ in self.modalities]
        else:
            missing = [m for m in self.modalities if m not in parsed_w]
            fallback = (sum(parsed_w.values()) / len(parsed_w)) if parsed_w else 1.0
            raw_w = [float(parsed_w.get(m, fallback)) for m in self.modalities]
            if missing and sum(raw_w) <= 0.0:
                raw_w = [1.0 for _ in self.modalities]
        w_sum = sum(raw_w)
        if w_sum <= 0.0:
            raise ValueError(f"Non-positive modality weights over {self.modalities}: {raw_w}")
        self.modality_probs: dict[str, float] = {
            m: w / w_sum for m, w in zip(self.modalities, raw_w)
        }
        self._cum_probs: list[float] = []
        acc = 0.0
        for m in self.modalities:
            acc += self.modality_probs[m]
            self._cum_probs.append(acc)
        self._cum_probs[-1] = 1.0

        self.total_draws: int = 0
        self.draws_by_modality: Counter[str] = Counter()
        self.draws_by_source: Counter[str] = Counter()

    def sample(self, rng: random.Random) -> dict:
        if self.mode == "uniform":
            row = self.pairs[rng.randrange(len(self.pairs))]
        elif self.mode == "source_balanced":
            src = self.source_keys[rng.randrange(len(self.source_keys))]
            bucket = self.by_source[src]
            row = bucket[rng.randrange(len(bucket))]
        else:
            u = rng.random()
            mod_idx = 0
            for i, cp in enumerate(self._cum_probs):
                if u <= cp:
                    mod_idx = i
                    break
            mod = self.modalities[mod_idx]
            srcs = self.by_modality_sources[mod]
            src = srcs[rng.randrange(len(srcs))]
            bucket = self.by_source[src]
            row = bucket[rng.randrange(len(bucket))]

        self.total_draws += 1
        self.draws_by_modality[infer_pair_modality(row)] += 1
        self.draws_by_source[infer_pair_source(row)] += 1
        return row

    def pool_summary(self) -> dict:
        summary = validate_preference_pool_provenance(self.pairs)
        summary["mode"] = self.mode
        summary["max_pairs_per_source"] = self.max_pairs_per_source
        if self.mode == "modality_balanced":
            summary["target_modality_probs"] = {
                m: round(p, 4) for m, p in self.modality_probs.items()
            }
        return summary

    def draw_summary(self) -> dict:
        n = self.total_draws
        per_mod = {}
        for mod in self.modalities:
            c = int(self.draws_by_modality[mod])
            per_mod[mod] = {
                "steps": c,
                "share_pct": round(100.0 * c / n, 2) if n else 0.0,
            }
        return {
            "total_draws": n,
            "unique_sources_drawn": len(self.draws_by_source),
            "source_coverage_pct": round(100.0 * len(self.draws_by_source) / len(self.source_keys), 2),
            "effective_sources_drawn": effective_count(self.draws_by_source.values()),
            "per_modality": per_mod,
        }
