"""Unit tests for Stage-3 M5 post-training: GRPO, Schulman k3 KL, Pareto gate, QM-DPO, and freeze audit."""

import copy

import numpy as np
import torch

from ligandchorus.data import structure_to_feature_dict
from ligandchorus.models import verify_encoder_frozen
from ligandchorus.post_training import (
    GRPOConfig,
    QMDPOConfig,
    compute_group_advantages,
    compute_pocket_qm_dpo_loss,
    compute_thermompnn_hinge_gates,
    grpo_loss_for_group,
    k3_kl_divergence,
    pareto_accepts_pair,
    prepare_policy_for_grpo,
)
from tests.conftest import build_tiny_v3_stage2


def test_k3_kl_nonnegative_and_zero_at_identity():
    lp = torch.linspace(-8.0, -0.05, 64)
    assert torch.allclose(k3_kl_divergence(lp, lp), torch.zeros_like(lp), atol=1e-7)

    rng = torch.Generator().manual_seed(0)
    lp_a = -torch.rand(200, generator=rng) * 5.0
    lp_b = -torch.rand(200, generator=rng) * 5.0
    kl = k3_kl_divergence(lp_a, lp_b)
    assert bool((kl >= -1e-7).all())
    assert float(kl.mean()) > 0.0


def test_compute_group_advantages_zero_variance_guard():
    flat = compute_group_advantages([0.5, 0.5, 0.5, 0.5])
    assert torch.equal(flat, torch.zeros(4))

    adv = compute_group_advantages([0.1, 0.3, 0.7, 0.9])
    assert abs(float(adv.mean())) < 1e-6
    assert abs(float(adv.std(unbiased=False)) - 1.0) < 1e-4


def test_pareto_accepts_pair_boundaries():
    assert pareto_accepts_pair(2.0, -1.5, -0.25) is True
    assert pareto_accepts_pair(5.4, 0.2, 0.1) is True
    assert pareto_accepts_pair(1.99, 0.0, 0.0) is False
    assert pareto_accepts_pair(4.0, -1.51, 0.0) is False
    assert pareto_accepts_pair(4.0, 0.0, -0.26) is False


def test_thermompnn_hinge_gates_behavior():
    L = 12
    wt = np.zeros(L, dtype=np.int64)
    table = np.zeros((L, 20), dtype=np.float32)
    # Candidate 0..2 match WT (sum=0), Candidate 3 has strongly destabilizing mutations (sum=-8.0)
    table[:, 1] = -2.0  # 4 mutated positions -> sum(-ddG) = -8.0
    table[:, 2] = 1.0   # stabilizing mutations -> sum = +4.0

    cands = np.zeros((4, L), dtype=np.int64)
    cands[2, :4] = 2
    cands[3, :4] = 1

    gates = compute_thermompnn_hinge_gates(cands, wt, table, floor=-2.0, scale=3.0, min_gate=0.25)
    assert np.isclose(gates[0], 1.0)
    assert np.isclose(gates[1], 1.0)
    assert np.isclose(gates[2], 1.0)
    # median is 0.0; cand 3 has th_rel=-8.0, deficit=6.0 -> exp(-6/3)=exp(-2) ~= 0.135 -> clamped to 0.25
    assert np.isclose(gates[3], 0.25)


def test_m5_grpo_and_qm_dpo_gradient_flow_and_frozen_encoder(synthetic_record):
    device = torch.device("cpu")
    policy = build_tiny_v3_stage2(device)
    with torch.no_grad():
        policy.adapter.gate.fill_(0.15)
    enc_snap = {k: v.detach().cpu().clone() for k, v in policy.ligandmpnn.state_dict().items()}

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    mask = feat["mask"]
    valid = mask.bool() & feat["chain_mask"].bool()
    wt_S = feat["S"][0]
    L = int(wt_S.shape[0])

    gen = torch.Generator(device=device).manual_seed(77)
    with torch.no_grad():
        cands = policy.sample_v2(policy.encode(feat), mask, valid, samples=4, rounds=2, refine_rounds=1, seed=77)
    rewards = np.array([0.2, 0.4, 0.7, 0.95], dtype=np.float32)

    ad_params = policy.adapter_parameters()
    dec_params = policy.decoder_parameters()
    opt = torch.optim.AdamW(
        [{"params": ad_params, "lr": 1e-3}, {"params": dec_params, "lr": 1e-3}]
    )
    opt.zero_grad(set_to_none=True)

    # Branch A: GRPO loss on V3
    grpo_cfg = GRPOConfig(group_size=4, kl_beta=0.06, sft_anchor_weight=0.0, eval_mask_fraction=0.5)
    loss_rl, stats = grpo_loss_for_group(policy, ref_policy, feat, wt_S, valid[0], cands, rewards, grpo_cfg, generator=gen)
    assert torch.isfinite(loss_rl)
    assert stats["kl_k3"] >= -1e-6

    # Branch B: Pocket-masked QM-DPO loss on V3
    static_enc = policy.encode_static(feat)
    shell_positions = static_enc[4][0].nonzero(as_tuple=False).flatten().tolist()
    assert len(shell_positions) > 0
    y_w = wt_S.unsqueeze(0).clone()
    y_l = (wt_S.unsqueeze(0) + 1) % 20
    loss_qm = compute_pocket_qm_dpo_loss(
        policy,
        ref_policy,
        static_enc,
        mask,
        valid,
        y_w,
        y_l,
        shell_positions,
        dg_gain=12.0,
        cfg=QMDPOConfig(),
        generator=gen,
        X=feat["X"],
        ctx48=feat["_ctx48"],
    )
    assert loss_qm is not None and torch.isfinite(loss_qm)

    (loss_rl + 0.8 * loss_qm).backward()

    ad_gn = sum(float(p.grad.pow(2).sum().item()) for p in ad_params if p.grad is not None) ** 0.5
    dec_gn = sum(float(p.grad.pow(2).sum().item()) for p in dec_params if p.grad is not None) ** 0.5
    assert ad_gn > 0.0 and np.isfinite(ad_gn)
    assert dec_gn > 0.0 and np.isfinite(dec_gn)
    assert all(p.grad is None for p in policy.ligandmpnn.parameters())

    opt.step()
    assert verify_encoder_frozen(policy, enc_snap) is True
    assert L == synthetic_record["X"].shape[0]
