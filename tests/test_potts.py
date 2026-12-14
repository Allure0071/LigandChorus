"""Unit tests for Caliby-v5 GraphPottsHead, composite NLL loss, DLMC sampling, and Scheme E V3 integration."""

from unittest.mock import patch

import torch
import torch.nn.functional as F

from conftest import build_tiny_v3_stage2
from ligandchorus.data import structure_to_feature_dict
from ligandchorus.models import (
    CatalyticShellAdapter,
    GraphPottsHead,
    LigandChorusV3,
    build_v3_stage1_model,
    compute_potts_energy,
    load_checkpoint,
    potts_composite_loss,
    sample_potts_dlmc,
)
from ligandchorus.models.potts import symmetrize_potts_couplings


def test_symmetrize_potts_couplings_symmetry_and_short_chain():
    # L=4 < K=4, includes self edges, one directed-only edge (0->3 vs 3->0 missing), and masked node 2
    torch.manual_seed(3)
    J = torch.randn(1, 4, 4, 3, 3)
    edge_idx = torch.tensor(
        [
            [
                [0, 1, 3, 2],
                [1, 0, 2, 3],
                [2, 1, 0, 3],
                [3, 1, 2, 1],
            ]
        ],
        dtype=torch.long,
    )
    mask_i = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    J_sym, m_sym = symmetrize_potts_couplings(J, edge_idx, mask_i, None)

    assert float(m_sym[0, 0, 0]) == 0.0  # self edge zeroed
    assert float(m_sym[0, 0, 2]) == 0.0  # non-mutual 0->3 edge zeroed
    assert float(m_sym[0, 2].sum()) == 0.0  # masked node zeroed
    assert float(m_sym[0, 0, 1]) == 1.0 and float(m_sym[0, 1, 1]) == 1.0
    torch.testing.assert_close(J_sym[0, 0, 1], J_sym[0, 1, 1].T)
    torch.testing.assert_close(J_sym[0, 1, 3], J_sym[0, 3, 1].T)


def test_graph_potts_head_gauge_symmetry_grads_and_param_split():
    torch.manual_seed(11)
    head = GraphPottsHead(hidden_dim=32, edge_dim=24, num_states=5, k_potts=4, num_factors=6)
    h_V = torch.randn(2, 6, 32, requires_grad=True)
    h_E = torch.randn(2, 6, 8, 32, requires_grad=True)
    # Mutual ring graph (plus self at slot 0 and 2 more cyclic neighbors)
    idx = torch.arange(6)
    edge_idx = torch.stack(
        [idx, (idx + 1) % 6, (idx - 1) % 6, (idx + 2) % 6, (idx - 2) % 6, (idx + 3) % 6], dim=-1
    )[None, :, :4].expand(2, -1, -1)
    mask_i = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)

    out = head(h_V, h_E, edge_idx, mask_i)
    assert out["J"].shape == (2, 6, 4, 5, 5)
    assert out["h"].mean(-1).abs().max() < 1e-5
    assert out["J"].mean(-1).abs().max() < 1e-5
    assert out["J"].mean(-2).abs().max() < 1e-5

    # Mutual J_ij == J_ji^T check on sample 1 (fully valid ring)
    torch.testing.assert_close(out["J"][1, 0, 1], out["J"][1, 1, 2].transpose(-1, -2), atol=1e-5, rtol=1e-5)

    loss = out["h"].pow(2).sum() + out["J"].pow(2).sum()
    loss.backward()
    assert h_V.grad.abs().sum() > 0 and h_E.grad.abs().sum() > 0
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    base = build_v3_stage1_model("cpu", enc_dim=128, hidden_dim=32, num_decoder_layers=2, use_potts=True)
    dec_ids = {id(p) for p in base.decoder_parameters()}
    potts_ids = {id(p) for p in base.potts_parameters()}
    assert len(potts_ids) > 0 and dec_ids.isdisjoint(potts_ids)


def test_potts_composite_loss_matches_unary_ce_and_manual_formula():
    torch.manual_seed(5)
    b, l, c = 1, 6, 4
    idx = torch.arange(l)
    edge_idx = torch.stack([idx, (idx + 1) % l, (idx - 1) % l], dim=-1)[None]
    mask_i = torch.ones(b, l)
    J_zero = torch.zeros(b, l, 3, c, c)
    J_zero, mask_ij = symmetrize_potts_couplings(J_zero, edge_idx, mask_i)
    h = torch.randn(b, l, c, requires_grad=True)
    S = torch.randint(0, c, (b, l))

    # Zero-coupling case: composite NLL must equal average unary CE on (-h) over all edges.
    loss_zero = potts_composite_loss(
        S,
        {"h": h, "J": J_zero, "edge_idx": edge_idx, "mask_i": mask_i, "mask_ij": mask_ij},
        torch.ones(b, l, dtype=torch.bool),
        label_smoothing=0.0,
    )
    expected_ce = F.cross_entropy(-h[0], S[0], reduction="mean")
    torch.testing.assert_close(loss_zero, expected_ce, atol=1e-5, rtol=1e-5)

    # Revealed keep-keep edges must produce exact zero loss (no identity leakage).
    loss_none = potts_composite_loss(
        S,
        {"h": h, "J": torch.randn(b, l, 3, c, c), "edge_idx": edge_idx, "mask_i": mask_i, "mask_ij": mask_ij},
        torch.zeros(b, l, dtype=torch.bool),
        label_smoothing=0.1,
    )
    assert float(loss_none.detach()) == 0.0

    # Non-zero coupling manual cross-check over all mutual edges.
    raw_J = torch.randn(b, l, 3, c, c)
    J_sym, mask_sym = symmetrize_potts_couplings(raw_J, edge_idx, mask_i)
    loss_vec = potts_composite_loss(
        S,
        {"h": h, "J": J_sym, "edge_idx": edge_idx, "mask_i": mask_i, "mask_ij": mask_sym},
        torch.ones(b, l, dtype=torch.bool),
        label_smoothing=0.0,
    )
    manual_losses = []
    edge_np = edge_idx[0].tolist()
    for i in range(l):
        for ki in range(3):
            if mask_sym[0, i, ki] < 0.5:
                continue
            j = edge_np[i][ki]
            grid = torch.zeros(c, c)
            for a in range(c):
                for b_tok in range(c):
                    s_tmp = S[0].clone()
                    s_tmp[i] = a
                    s_tmp[j] = b_tok
                    u_tot, _ = compute_potts_energy(
                        s_tmp[None], h, J_sym, edge_idx, mask_i=mask_i, mask_ij=mask_sym
                    )
                    grid[a, b_tok] = u_tot[0]
            logp = F.log_softmax(-grid.flatten(), dim=-1).view(c, c)
            manual_losses.append(-0.5 * logp[S[0, i], S[0, j]])
    expected_manual = torch.stack(manual_losses).mean()
    torch.testing.assert_close(loss_vec, expected_manual, atol=1e-5, rtol=1e-5)


def test_dlmc_recovers_ferromagnetic_pairs_and_respects_fixed_tokens():
    # Two nodes (0, 1) with symmetric coupling favoring identical states (0,0) and (1,1).
    # One inactive/fixed node (2) decoupled or kept fixed.
    h = torch.zeros(1, 3, 2)
    J = torch.zeros(1, 3, 2, 2, 2)
    edge_idx = torch.tensor([[[1, 2], [0, 2], [0, 1]]], dtype=torch.long)
    mask_i = torch.ones(1, 3)
    pair_coup = torch.tensor([[-3.0, 3.0], [3.0, -3.0]])
    J[0, 0, 0] = pair_coup
    J[0, 1, 0] = pair_coup
    J, mask_ij = symmetrize_potts_couplings(J, edge_idx, mask_i)

    potts_aux = {"h": h, "J": J, "edge_idx": edge_idx, "mask_i": mask_i, "mask_ij": mask_ij}
    samples = 64
    gen = torch.Generator().manual_seed(17)
    S_init = torch.randint(0, 2, (samples, 3), generator=gen)
    S_init[:, 2] = 1
    mutable = torch.tensor([[True, True, False]]).expand(samples, -1)

    S_out, U_out = sample_potts_dlmc(
        potts_aux, S_init, mutable, temperature=0.2, num_sweeps=80, temperature_init=1.0, generator=gen
    )
    assert torch.equal(S_out[:, 2], torch.ones(samples, dtype=torch.long))
    agree = (S_out[:, 0] == S_out[:, 1]).float().mean().item()
    assert agree > 0.95 and torch.isfinite(U_out).all()


def test_v3_scheme_a_d_e_modes_and_checkpoint_roundtrip(synthetic_record, tmp_path):
    torch.manual_seed(7)
    base = build_v3_stage1_model(
        "cpu",
        encoder_weights_path=None,
        enc_dim=128,
        hidden_dim=64,
        num_decoder_layers=2,
        use_vcb=True,
        use_edge_update=True,
        use_potts=True,
        k_potts=8,
        potts_factors=6,
        potts_edge_dim=32,
    )
    adapter = CatalyticShellAdapter(hidden_dim=64, n_heads=4)
    model = LigandChorusV3(base, adapter).eval()
    assert model.has_potts

    feat = structure_to_feature_dict(synthetic_record, "cpu", include_ctx48=True)
    enc = model.encode(feat)
    mask = feat["mask"]
    design = mask.bool().clone()
    design[:, ::4] = False

    kw = dict(rounds=3, refine_rounds=1, samples=3, seed=17, fixed_tokens=feat["S"])
    with patch.object(model.base, "decode", wraps=model.base.decode) as dec_wrap:
        out_a = model.sample_v2(enc, mask, design, use_potts=False, **kw)
        assert dec_wrap.call_count == 4
    with patch.object(model.base, "decode", wraps=model.base.decode) as dec_wrap:
        out_e = model.sample_v2(enc, mask, design, use_potts=True, potts_sweeps=6, **kw)
        assert dec_wrap.call_count == 4
    with patch.object(model.base, "decode", wraps=model.base.decode) as dec_wrap:
        out_d = model.sample_potts_1shot(enc, mask, design, samples=3, num_sweeps=10, seed=17, fixed_tokens=feat["S"])
        assert dec_wrap.call_count == 1

    for out in (out_a, out_e, out_d):
        assert out.shape == (3, feat["S"].shape[1])
        assert torch.equal(out[:, ::4], feat["S"][:, ::4].expand(3, -1))
        assert out.min() >= 0 and out.max() < 20

    # Save & auto-load checkpoint roundtrip
    ckpt_path = model.save_checkpoint(tmp_path / "v3_potts_stage2.pt")
    loaded, kind = load_checkpoint(ckpt_path, "cpu")
    assert kind == "v3_stage2" and loaded.has_potts
    assert loaded.base.potts_config() == {"k_potts": 8, "num_factors": 6, "edge_dim": 32}
    torch.testing.assert_close(
        loaded.sample_v2(loaded.encode(feat), mask, design, use_potts=True, potts_sweeps=6, **kw),
        out_e,
    )

    # Backward compatibility check for non-Potts checkpoint
    plain = build_tiny_v3_stage2("cpu").eval()
    plain_ckpt = plain.save_checkpoint(tmp_path / "v3_plain_stage2.pt")
    loaded_plain, kind_plain = load_checkpoint(plain_ckpt, "cpu")
    assert kind_plain == "v3_stage2" and not loaded_plain.has_potts


def test_adapter_reuse_zero_init_batch_gradients_and_roundtrip(synthetic_record, empty_ligand_record, tmp_path):
    torch.manual_seed(13)
    base_plain = build_v3_stage1_model(
        "cpu", encoder_weights_path=None, enc_dim=128, hidden_dim=64, num_decoder_layers=2, use_vcb=True, use_edge_update=True, use_potts=True, k_potts=8, potts_factors=6, potts_edge_dim=32
    )
    ad_plain = CatalyticShellAdapter(hidden_dim=64, n_heads=4, reuse_layers=())
    m_plain = LigandChorusV3(base_plain, ad_plain).eval()

    torch.manual_seed(13)
    base_reuse = build_v3_stage1_model(
        "cpu", encoder_weights_path=None, enc_dim=128, hidden_dim=64, num_decoder_layers=2, use_vcb=True, use_edge_update=True, use_potts=True, k_potts=8, potts_factors=6, potts_edge_dim=32
    )
    ad_reuse = CatalyticShellAdapter(hidden_dim=64, n_heads=4, reuse_layers=(0, 1))
    m_reuse = LigandChorusV3(base_reuse, ad_reuse).eval()

    feat = structure_to_feature_dict(synthetic_record, "cpu", include_ctx48=True)
    enc_p = m_plain.encode(feat)
    enc_r = m_reuse.encode(feat)
    assert len(enc_p) == 5 and len(enc_r) == 6
    mask = feat["mask"]
    design = mask.bool().clone()
    design[:, ::4] = False

    # Step-0 zero-init reuse gates must match plain model bit-for-bit across batch and sample_v2.
    seq_b = feat["S"].expand(3, -1).clone()
    seq_b[:, :5] = m_reuse.mask_token
    enc_p_b = tuple(x.expand(3, *x.shape[1:]) if torch.is_tensor(x) else x for x in enc_p)
    enc_r_b = (*tuple(x.expand(3, *x.shape[1:]) if torch.is_tensor(x) else x for x in enc_r[:5]), enc_r[5])
    torch.testing.assert_close(
        m_reuse.decode(enc_r_b, mask.expand(3, -1), seq_b, torch.zeros(3)),
        m_plain.decode(enc_p_b, mask.expand(3, -1), seq_b, torch.zeros(3)),
    )
    kw = dict(rounds=3, refine_rounds=1, samples=3, seed=17, fixed_tokens=feat["S"])
    torch.testing.assert_close(m_reuse.sample_v2(enc_r, mask, design, use_potts=True, potts_sweeps=6, **kw), m_plain.sample_v2(enc_p, mask, design, use_potts=True, potts_sweeps=6, **kw))

    # Empty ligand safety with reuse_layers=(0, 1)
    feat_empty = structure_to_feature_dict(empty_ligand_record, "cpu", include_ctx48=True)
    enc_empty = m_reuse.encode(feat_empty)
    out_empty = m_reuse.sample_v2(enc_empty, feat_empty["mask"], feat_empty["mask"].bool(), samples=2, rounds=2, refine_rounds=1, seed=5)
    assert out_empty.shape == (2, feat_empty["S"].shape[1])

    # Non-zero reuse gate mutates only shell inside apply_from_cache and passes gradients through cache + norms
    with torch.no_grad():
        for g in ad_reuse.reuse_gates:
            g.fill_(0.5)
    m_reuse.train()
    enc_r_grad = m_reuse.encode(feat)
    cache = enc_r_grad[5]
    shell = enc_r_grad[4][0]
    hv_in = torch.randn(3, feat["S"].shape[1], 64)
    hv_tap = ad_reuse.apply_from_cache(hv_in, cache, tap_idx=1)
    torch.testing.assert_close(hv_tap[:, ~shell], hv_in[:, ~shell])
    assert (hv_tap[:, shell] - hv_in[:, shell]).abs().sum() > 0

    enc_r_grad_b = (*tuple(x.expand(3, *x.shape[1:]) if torch.is_tensor(x) else x for x in enc_r_grad[:5]), cache)
    logits, potts_aux = m_reuse.decode(enc_r_grad_b, mask.expand(3, -1), seq_b, torch.zeros(3), return_potts=True)
    loss = logits.pow(2).mean() + potts_aux["h"].pow(2).mean() + potts_aux["J"].pow(2).mean()
    loss.backward()
    for p in (*ad_reuse.reuse_gates, *ad_reuse.reuse_q_norms.parameters(), ad_reuse.q_proj.weight, ad_reuse.k_proj.weight, ad_reuse.v_proj.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    # Roundtrip checkpoint save/load preserves reuse_layers and exact Scheme E output
    m_reuse.eval()
    ckpt = m_reuse.save_checkpoint(tmp_path / "v3_potts_reuse.pt")
    loaded, kind = load_checkpoint(ckpt, "cpu")
    assert kind == "v3_stage2" and loaded.has_potts and loaded.adapter.config() == {"reuse_layers": [0, 1]}
    enc_l = loaded.encode(feat)
    torch.testing.assert_close(
        loaded.sample_v2(enc_l, mask, design, use_potts=True, potts_sweeps=6, **kw),
        m_reuse.sample_v2(m_reuse.encode(feat), mask, design, use_potts=True, potts_sweeps=6, **kw),
    )
    out_d = loaded.sample_potts_1shot(enc_l, mask, design, samples=3, num_sweeps=8, seed=17, fixed_tokens=feat["S"])
    assert torch.equal(out_d[:, ::4], feat["S"][:, ::4].expand(3, -1))
