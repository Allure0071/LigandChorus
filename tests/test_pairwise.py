"""Tests of matching, joint categorical sampling and V3 compatibility."""
from unittest.mock import patch

import torch
from conftest import build_tiny_v3_stage2
from ligandchorus.data import structure_to_feature_dict
from ligandchorus.models.pairwise import PairHead, mutual_pairs


def test_mutual_pairs_no_self_or_overlap():
    idx = torch.tensor([[[0, 1, 2], [1, 0, 2], [2, 1, 3], [3, 2, 1]]])
    active = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    b, i, j, f, r = mutual_pairs(active, idx)
    assert list(zip(b.tolist(), i.tolist(), j.tolist())) == [(0, 0, 1), (1, 2, 3)]
    assert torch.equal(idx[0, i, f], j) and torch.equal(idx[0, j, r], i)
    assert not mutual_pairs(active & False, idx)[0].numel()


def test_zero_init_symmetry_and_gradient():
    head = PairHead(7, 3)
    x, y = torch.randn(5, 7), torch.randn(5, 7)
    z = head(x, y)
    assert not z.count_nonzero()
    z[:, 0, 1].sum().backward()
    assert head.net[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        head.net[-1].weight.normal_()
    joint = head(x, y)
    torch.testing.assert_close(joint, head(y, x).transpose(-1, -2))
    assert joint.mean(-1).abs().max() < 1e-5
    assert joint.mean(-2).abs().max() < 1e-5


def test_joint_vs_same_marginals():
    head = PairHead(4, 2)
    with torch.no_grad():
        head.net[-1].bias.copy_(torch.tensor([2., -2., -2., 2.]))
    graph = torch.tensor([[[0, 1], [1, 0]]])
    enc = (None, torch.zeros(1, 2, 2, 4), graph, None, None)
    scores, active = torch.zeros(5000, 2, 2), torch.ones(5000, 2, dtype=torch.bool)
    for mode, expected in [("joint", 0.982), ("marginal", 0.5)]:
        out = head.draw(scores, active, enc, torch.Generator().manual_seed(42), mode).view(-1, 2)
        assert abs((out[:, 0] == out[:, 1]).float().mean().item() - expected) < 0.035
        assert (out.float().mean(0) - 0.5).abs().max() < 0.035
    assert head.draw(scores, active & False, enc, torch.Generator(), "joint").numel() == 0


def test_v31_opt_in_parallel_draw(synthetic_record):
    model = build_tiny_v3_stage2().eval()
    feat = structure_to_feature_dict(synthetic_record, "cpu", include_ctx48=True)
    enc = model.encode(feat)
    mask = feat["mask"]
    active = mask.bool().clone()
    active[:, ::3] = False
    kw = dict(rounds=3, refine_rounds=1, samples=3, seed=17, fixed_tokens=feat["S"])
    ref = model.sample_v2(enc, mask, active, **kw)
    head = PairHead(64)
    with patch.object(model.base, "decode", wraps=model.base.decode) as forward:
        out = model.sample_v2(enc, mask, active, pair_head=head, **kw)
        assert forward.call_count == 4
    assert torch.equal(out[:, ::3], feat["S"][:, ::3].expand(3, -1))
    assert torch.equal(out, model.sample_v2(enc, mask, active, pair_head=head, **kw))
    assert torch.equal(ref, model.sample_v2(enc, mask, active, pair_head=None, **kw))
    assert out.min() >= 0 and out.max() < 20
