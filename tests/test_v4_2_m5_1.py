"""Gate 3 unit tests for V4.2-M5.1 hardened primitives."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

CORE_PATH = Path(__file__).resolve().parents[1] / "reproduction" / "v4_2_m5_1" / "m5_1_core.py"
spec = importlib.util.spec_from_file_location("m5_1_core", CORE_PATH)
assert spec is not None and spec.loader is not None
m5_1 = importlib.util.module_from_spec(spec)
sys.modules["m5_1_core"] = m5_1
spec.loader.exec_module(m5_1)


class _DummyPolicy(nn.Module):
    def __init__(self, bias: float = 0.0):
        super().__init__()
        self.mask_token = 20
        self.shift = nn.Parameter(torch.full((20,), bias))

    def encode_from_static(self, static_enc, X=None, ctx48=None):
        return static_enc

    def decode(self, enc, mask, noisy, clock):
        B, L = noisy.shape
        return self.shift.view(1, 1, 20).expand(B, L, 20)


def test_validate_schedule():
    assert m5_1.validate_schedule(2064, 8, 2) == 258
    assert m5_1.validate_schedule(800, 8, 2) == 100
    with pytest.raises(ValueError):
        m5_1.validate_schedule(5411, 8, 2)
    with pytest.raises(ValueError):
        m5_1.validate_schedule(800, 8, 3)
    with pytest.raises(ValueError):
        m5_1.validate_schedule(0, 8, 2)


def test_strict_pareto_accepts_and_rejects_missing():
    good = {"dG_gain": 6.0, "winner_dG": -12.0, "pocket_dth_sum": -0.5, "pocket_dvg": -0.1}
    assert m5_1.strict_pareto_accepts(good)

    # Historical 2.0 kcal/mol gap must be rejected under strict 4.0 kcal/mol rule
    assert not m5_1.strict_pareto_accepts({**good, "dG_gain": 3.5})
    assert not m5_1.strict_pareto_accepts({**good, "dG_gain": 125.0})
    assert not m5_1.strict_pareto_accepts({**good, "winner_dG": -4.0})
    assert not m5_1.strict_pareto_accepts({**good, "pocket_dth_sum": -1.6})
    assert not m5_1.strict_pareto_accepts({**good, "pocket_dvg": -0.30})

    # Missing fields must raise, NEVER default to 0.0
    for key in ("dG_gain", "winner_dG", "pocket_dth_sum", "pocket_dvg"):
        bad = dict(good)
        del bad[key]
        with pytest.raises(ValueError):
            m5_1.strict_pareto_accepts(bad)
    with pytest.raises(ValueError):
        m5_1.strict_pareto_accepts({**good, "pocket_dvg": float("nan")})


def test_validate_pair_record():
    row = {"key": "k1", "winner_seq": "ACDEFGHIKL", "loser_seq": "ACDEFGHIKM", "shell_positions": [0, 9]}
    assert m5_1.validate_pair_record(row, 10) == [0, 9]
    with pytest.raises(ValueError):
        m5_1.validate_pair_record({**row, "shell_positions": [0, 1]}, 10)  # no pocket diff
    with pytest.raises(ValueError):
        m5_1.validate_pair_record({**row, "winner_seq": "ACDEFGHIKX"}, 10)  # invalid AA
    with pytest.raises(ValueError):
        m5_1.validate_pair_record({**row, "shell_positions": [10]}, 10)  # OOB
    with pytest.raises(ValueError):
        m5_1.validate_pair_record(row, 11)  # length mismatch


def test_strict_pocket_qm_dpo_no_fullchain_fallback():
    pol = _DummyPolicy(0.1)
    ref = _DummyPolicy(0.0)
    mask = torch.ones(1, 6)
    valid = torch.ones(1, 6, dtype=torch.bool)
    y_w = torch.tensor([[0, 1, 2, 3, 4, 5]])
    y_l = torch.tensor([[0, 1, 2, 3, 4, 6]])  # diff ONLY at position 5 (outside shell [0,1,2])
    gen = torch.Generator().manual_seed(0)

    tot, dpo, kl = m5_1.strict_pocket_qm_dpo_loss(
        pol, ref, (), mask, valid, y_w, y_l, [0, 1, 2], 10.0, pocket_only=True, generator=gen
    )
    assert tot is None and dpo is None and kl is None

    tot2, dpo2, kl2 = m5_1.strict_pocket_qm_dpo_loss(
        pol, ref, (), mask, valid, y_w, y_l, [0, 5], 10.0, pocket_only=True, generator=gen
    )
    assert tot2 is not None and dpo2 is not None and kl2 is not None
    assert tot2.requires_grad
    tot2.backward()
    assert pol.shift.grad is not None and float(pol.shift.grad.abs().sum()) > 0.0

    # Invalid token >= 20 rejected
    with pytest.raises(ValueError):
        m5_1.strict_pocket_qm_dpo_loss(
            pol, ref, (), mask, valid, torch.tensor([[0, 1, 2, 3, 4, 20]]), y_l, [0, 5], 10.0, generator=gen
        )


def test_epoch_deck_coverage_and_resume():
    deck = m5_1.EpochDeck(10, seed=42)
    seen = [deck.next_index()[0] for _ in range(10)]
    assert sorted(seen) == list(range(10))

    d1 = m5_1.EpochDeck(15, seed=7)
    first = [d1.next_index() for _ in range(6)]
    st = d1.state_dict()
    cont = [d1.next_index() for _ in range(20)]

    d2 = m5_1.EpochDeck(15, seed=999)
    d2.load_state_dict(st)
    resumed = [d2.next_index() for _ in range(20)]
    assert cont == resumed
    assert len({x[0] for x in first + cont[:9]}) == 15


def test_cluster_pair_deck_equal_weight_and_resume():
    # PDB A has 6 pairs, PDB B has 1 pair; in 2 draws per epoch both must appear once
    pairs = [{"pdb_id": "A", "id": i} for i in range(6)] + [{"pdb_id": "B", "id": 100}]
    deck = m5_1.ClusterPairDeck(pairs, seed=123)
    draw2 = [deck.next_pair_index() for _ in range(2)]
    assert {d[1] for d in draw2} == {"A", "B"}

    st = deck.state_dict()
    cont = [deck.next_pair_index() for _ in range(12)]
    deck2 = m5_1.ClusterPairDeck(pairs, seed=0)
    deck2.load_state_dict(st)
    assert [deck2.next_pair_index() for _ in range(12)] == cont

    # Across 6 epochs (12 draws), all 6 pairs of A are visited exactly once before repeating
    deck3 = m5_1.ClusterPairDeck(pairs, seed=55)
    a_ids = [pairs[idx]["id"] for idx, g, _ in (deck3.next_pair_index() for _ in range(12)) if g == "A"]
    assert sorted(a_ids) == [0, 1, 2, 3, 4, 5]


def test_select_best_checkpoint_dual_bounds_and_tie_break():
    base = {
        "n_val": 343, "encoder_frozen": True, "pkt_rec": 57.5, "in_family_pkt_rec": 59.0,
        "nov_pkt_rec": 55.6, "chn_rec": 53.0, "pkt_div": 15.1, "chn_div": 20.0,
        "probe_kl_ref_to_policy": 0.002, "updates": 100,
    }
    bad_high_div = {**base, "name": "bad_high", "pkt_rec": 59.0, "chn_div": 20.6}  # upper bound!
    bad_kl = {**base, "name": "bad_kl", "pkt_rec": 59.0, "probe_kl_ref_to_policy": 0.02}
    ok_a = {**base, "name": "ok_a", "pkt_rec": 57.80, "nov_pkt_rec": 55.40, "updates": 200}
    ok_b = {**base, "name": "ok_b", "pkt_rec": 57.75, "nov_pkt_rec": 55.70, "updates": 150}  # within 0.10 pp, higher novel!

    best, audited = m5_1.select_best_checkpoint(
        [bad_high_div, bad_kl, ok_a, ok_b], k800_probe_kl=0.003
    )
    assert best is not None and best["name"] == "ok_b"
    assert not audited[0]["guardrail_ok"]
    assert not audited[1]["guardrail_ok"]

    none_best, _ = m5_1.select_best_checkpoint([bad_high_div, bad_kl], k800_probe_kl=0.003)
    assert none_best is None
