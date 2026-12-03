"""Unit and integration tests for EnzyArena-grounded rewards and GRPO."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ligandchorus.features import structure_to_feature_dict
from ligandchorus.grpo import (
    GRPOConfig,
    build_grpo_eval_masks,
    candidate_token_logprobs,
    categorical_kl_divergence,
    compute_group_advantages,
    draw_group_candidates,
    grpo_loss_for_group,
    k3_kl_divergence,
    prepare_policy_for_grpo,
)
from ligandchorus.model import build_model
from ligandchorus.rl_rewards import (
    CatalyticSiteReward,
    CompositeEnzymeReward,
    ConsensusRankAggregator,
    RewardWeights,
    StabilityGate,
    WTMarginalCache,
    rank_percentiles,
    score_from_wt_marginal_table,
)
from ligandchorus.v2_model import build_v2_model


def make_synthetic_enzyme(length: int = 40, seed: int = 7):
    rng = np.random.RandomState(seed)
    t = np.linspace(0.0, 4.0 * np.pi, length, dtype=np.float32)
    ca = np.stack([3.8 * np.cos(t), 3.8 * np.sin(t), 1.5 * t], axis=-1)
    X = np.stack(
        [
            ca + np.array([-1.2, 0.2, -0.3], dtype=np.float32),
            ca,
            ca + np.array([1.2, -0.2, 0.3], dtype=np.float32),
            ca + np.array([1.4, 0.9, 0.4], dtype=np.float32),
        ],
        axis=1,
    )
    S = rng.randint(0, 20, size=(length,), dtype=np.int64)
    # Place catalytic residues H(7), D(2), S(15) near ligand
    S[10], S[11], S[12] = 7, 2, 15
    Y = ca[10:15] + np.array([2.5, 0.0, 0.0], dtype=np.float32)
    Y_t = np.array([6, 6, 7, 8, 6], dtype=np.int64)
    return {
        "X": X,
        "S": S,
        "Y": Y,
        "Y_t": Y_t,
        "residue_mask": np.ones(length, dtype=np.float32),
        "chain_labels": np.zeros(length, dtype=np.int64),
    }


class TestRLRewards(unittest.TestCase):
    def test_rank_percentiles_and_consensus(self):
        p = rank_percentiles([10.0, 30.0, 20.0, 20.0])
        np.testing.assert_allclose(p, [0.0, 1.0, 0.5, 0.5])

        agg = ConsensusRankAggregator({"esm1v": 0.6, "saprot": 0.4})
        out = agg.aggregate({"esm1v": [1.0, 2.0, 3.0], "saprot": [3.0, 2.0, 1.0]})
        # Candidate 2 wins under higher esm1v weight (0.6 vs 0.4)
        self.assertGreater(out[2], out[0])
        self.assertAlmostEqual(out[1], 0.5, places=6)

    def test_stability_gate_hinge(self):
        gate = StabilityGate(floor=-1.0, soft_scale=1.0, min_gate=0.05)
        vals = gate([-5.0, -2.0, -1.0, 0.0, 5.0])
        # Above or at floor: strictly clamped at 1.0 (no unbounded maximization)
        self.assertAlmostEqual(vals[2], 1.0)
        self.assertAlmostEqual(vals[3], 1.0)
        self.assertAlmostEqual(vals[4], 1.0)
        # Below floor: monotonic penalty
        self.assertLess(vals[0], vals[1])
        self.assertLess(vals[1], 1.0)
        self.assertGreaterEqual(vals[0], 0.05)

    def test_catalytic_site_and_metal_coordination_reward(self):
        rew = CatalyticSiteReward(catalytic_weight=0.7, pocket_weight=0.3)
        native = torch.tensor([0, 7, 2, 15, 1, 5, 6, 8], dtype=torch.long)
        cands = torch.stack([
            native.clone(),                                         # perfect
            torch.tensor([0, 7, 2, 0, 1, 5, 6, 8], dtype=torch.long),  # 1 catalytic mismatch
            torch.tensor([3, 0, 0, 0, 0, 0, 0, 0], dtype=torch.long),  # all wrong
        ])
        out = rew.score_group(cands, native, pocket_positions=[1, 2, 3, 4], catalytic_positions=[1, 2, 3])
        self.assertAlmostEqual(out["catalytic_retention"][0], 1.0)
        self.assertAlmostEqual(out["catalytic_retention"][1], 2.0 / 3.0)
        self.assertAlmostEqual(out["catalytic_retention"][2], 0.0)
        self.assertGreater(out["catalytic_score"][0], out["catalytic_score"][1])
        self.assertGreater(out["catalytic_score"][1], out["catalytic_score"][2])

        # Metal-site fallback tracks H(7)/C(1)/D(2)/E(3) preservation
        out_m = rew.score_group(cands, native, pocket_positions=[1, 2, 4], is_metal_site=True)
        self.assertAlmostEqual(out_m["catalytic_retention"][0], 1.0)
        self.assertAlmostEqual(out_m["catalytic_retention"][2], 0.0)

    def test_composite_reward_decomposition(self):
        native = torch.tensor([0, 7, 2, 15, 4, 5], dtype=torch.long)
        cands = torch.stack([native.clone(), torch.tensor([1, 7, 2, 15, 4, 5]), torch.zeros(6, dtype=torch.long)])
        target_mask = torch.ones(6, dtype=torch.bool)
        comp = CompositeEnzymeReward(
            weights=RewardWeights(zero_shot_consensus=0.5, catalytic_site=0.5, ligand_structure=0.0, microenv_penalty=0.1),
            stability_gate=StabilityGate(floor=-1.0, soft_scale=1.0),
        )
        bundle = comp.score_group(
            candidates=cands,
            native=native,
            target_mask=target_mask,
            pocket_positions=[1, 2, 3],
            catalytic_positions=[1, 2],
            precomputed_zero_shot={"esm1v": [2.0, 1.0, -3.0], "saprot": [1.5, 1.0, -2.0]},
            precomputed_stability=[0.0, -0.5, -4.0],
        )
        self.assertEqual(bundle.total.shape, (3,))
        self.assertIn("zs_consensus", bundle.components)
        self.assertIn("catalytic_retention", bundle.components)
        self.assertGreater(bundle.total[0], bundle.total[1])
        self.assertGreater(bundle.total[1], bundle.total[2])
        self.assertAlmostEqual(bundle.gate[0], 1.0)
        self.assertLess(bundle.gate[2], 0.2)

    def test_wt_marginal_table_and_disk_cache(self):
        rng = np.random.RandomState(123)
        wt = np.array([0, 5, 10, 15, 19], dtype=np.int64)
        tbl = rng.randn(5, 20).astype(np.float32)
        cands = np.stack([
            wt.copy(),                        # WT must score identically 0.0
            np.array([1, 5, 10, 15, 19]),     # 1 mutation at pos 0 -> 1
            np.array([1, 6, 10, 15, 19]),     # 2 mutations
        ])
        s = score_from_wt_marginal_table(tbl, wt, cands)
        self.assertAlmostEqual(s[0], 0.0, places=6)
        self.assertAlmostEqual(s[1], float(tbl[0, 1] - tbl[0, 0]), places=5)
        self.assertAlmostEqual(s[2], float((tbl[0, 1] - tbl[0, 0]) + (tbl[1, 6] - tbl[1, 5])), places=5)

        with tempfile.TemporaryDirectory() as td:
            np.savez_compressed(Path(td) / "1abc_1.npz", esm1v=tbl, thermompnn=-np.abs(tbl))
            cache = WTMarginalCache(td)
            zs, stab = cache.score_target_candidates("1abc_1", wt, cands)
            self.assertIn("esm1v", zs)
            self.assertIsNotNone(stab)
            np.testing.assert_allclose(zs["esm1v"], s, atol=1e-5)
            zs_miss, stab_miss = cache.score_target_candidates("missing_key", wt, cands)
            self.assertEqual(zs_miss, {})
            self.assertIsNone(stab_miss)


class TestGRPO(unittest.TestCase):
    def test_advantages_and_k3_kl_invariants(self):
        adv = compute_group_advantages([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(float(adv.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(adv.std(unbiased=False)), 1.0, places=4)
        # Zero-variance tie guard
        tie_adv = compute_group_advantages([2.5, 2.5, 2.5])
        self.assertTrue(torch.allclose(tie_adv, torch.zeros(3)))

        # Exact k3 KL is strictly non-negative and zero at equality
        lp = torch.tensor([-2.0, -0.5, -4.0, -1.2])
        self.assertTrue(torch.allclose(k3_kl_divergence(lp, lp), torch.zeros_like(lp), atol=1e-6))
        ref = torch.tensor([-1.0, -2.5, -0.3, -3.8])
        kl = k3_kl_divergence(lp, ref)
        self.assertTrue(bool((kl >= -1e-7).all()))
        self.assertGreater(float(kl.mean()), 0.0)

    def test_end_to_end_ligandchorus_grpo_step_and_grad_flow(self):
        torch.manual_seed(0)
        device = torch.device("cpu")
        rec = make_synthetic_enzyme(length=36)
        feat = structure_to_feature_dict(rec, device)
        native = feat["S"][0]
        target_mask = feat["mask"][0].bool()

        policy = build_model(device)
        policy.train()
        policy.ligandmpnn.eval()
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        cfg = GRPOConfig(group_size=4, clip_eps=0.2, kl_beta=0.05, sft_anchor_weight=0.1, sample_steps=4)
        gen = torch.Generator(device=device).manual_seed(42)

        cands = draw_group_candidates(policy, feat, native, target_mask, cfg, seed=11, catalytic_positions=[10, 11, 12])
        self.assertEqual(tuple(cands.shape), (4, 36))

        comp = CompositeEnzymeReward(
            weights=RewardWeights(zero_shot_consensus=0.4, catalytic_site=0.4, ligand_structure=0.2, microenv_penalty=0.0),
        )
        bundle = comp.score_group(
            candidates=cands,
            native=native,
            target_mask=target_mask,
            pocket_positions=[10, 11, 12, 13, 14],
            catalytic_positions=[10, 11, 12],
            ref_model=ref,
            feature_dict=feat,
            precomputed_zero_shot={"esm1v": [0.1, 0.5, -0.2, 0.9], "saprot": [0.2, 0.3, -0.4, 0.8]},
            precomputed_stability=[-0.5, -0.2, -3.0, 0.1],
        )

        eval_mask, ctx_keep = build_grpo_eval_masks(target_mask, cfg.group_size, 0.5, gen)
        with torch.no_grad():
            old_lp = candidate_token_logprobs(policy, feat, cands, eval_mask, ctx_keep).detach()

        loss, stats = grpo_loss_for_group(
            policy,
            ref,
            feat,
            native,
            target_mask,
            cands,
            bundle.total,
            cfg,
            generator=gen,
            old_logprobs=old_lp,
            eval_mask=eval_mask,
            context_keep=ctx_keep,
            catalytic_positions=[10, 11, 12],
        )
        self.assertTrue(torch.isfinite(loss))
        # Before first optimizer step, policy == ref so KL == 0 and ratio == 1
        self.assertAlmostEqual(stats["kl_k3"], 0.0, places=5)
        self.assertAlmostEqual(stats["ratio_mean"], 1.0, places=4)

        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-3)
        opt.zero_grad()
        loss.backward()

        # Verify frozen encoder receives NO grads and decoder receives finite non-zero grads
        enc_grads = [p.grad for p in policy.ligandmpnn.parameters() if p.grad is not None]
        self.assertEqual(len(enc_grads), 0)
        dec_grads = [p.grad for p in policy.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(dec_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in dec_grads))
        opt.step()

        # Second step with updated policy must produce strictly positive KL and shifted ratio
        loss2, stats2 = grpo_loss_for_group(
            policy,
            ref,
            feat,
            native,
            target_mask,
            cands,
            bundle.total,
            cfg,
            generator=gen,
            old_logprobs=old_lp,
            eval_mask=eval_mask,
            context_keep=ctx_keep,
            catalytic_positions=[10, 11, 12],
        )
        self.assertTrue(torch.isfinite(loss2))
        self.assertGreater(stats2["kl_k3"], 0.0)

    def test_end_to_end_v2_1_grpo_step_and_sft_anchor(self):
        torch.manual_seed(3)
        device = torch.device("cpu")
        rec = make_synthetic_enzyme(length=36, seed=19)
        feat = structure_to_feature_dict(rec, device)
        native = feat["S"][0]
        target_mask = feat["mask"][0].bool()

        policy = build_v2_model(
            device,
            num_decoder_layers=4,
            use_vcb=True,
            unfreeze_encoder=False,
            use_edge_update=True,
        )
        prepare_policy_for_grpo(policy)
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        cfg = GRPOConfig(
            group_size=4,
            clip_eps=0.2,
            kl_beta=0.04,
            sft_anchor_weight=0.1,
            v2_rounds=3,
            v2_refine_rounds=1,
            v2_shell_bonus=-0.15,
        )
        gen = torch.Generator(device=device).manual_seed(99)

        cands = draw_group_candidates(policy, feat, native, target_mask, cfg, seed=5, catalytic_positions=[10, 11, 12])
        self.assertEqual(tuple(cands.shape), (4, 36))

        comp = CompositeEnzymeReward(
            weights=RewardWeights(zero_shot_consensus=0.45, catalytic_site=0.35, ligand_structure=0.20, microenv_penalty=0.0),
        )
        bundle = comp.score_group(
            candidates=cands,
            native=native,
            target_mask=target_mask,
            pocket_positions=[10, 11, 12, 13, 14],
            catalytic_positions=[10, 11, 12],
            ref_model=ref,
            feature_dict=feat,
            precomputed_zero_shot={"esm1v": [0.3, -0.1, 0.8, -0.5], "saprot": [0.2, 0.1, 0.7, -0.4]},
            precomputed_stability=[-0.2, -0.8, 0.1, -3.5],
        )

        eval_mask, ctx_keep = build_grpo_eval_masks(target_mask, cfg.group_size, 0.5, gen)
        with torch.no_grad():
            old_lp = candidate_token_logprobs(policy, feat, cands, eval_mask, ctx_keep).detach()

        loss, stats = grpo_loss_for_group(
            policy,
            ref,
            feat,
            native,
            target_mask,
            cands,
            bundle.total,
            cfg,
            generator=gen,
            old_logprobs=old_lp,
            eval_mask=eval_mask,
            context_keep=ctx_keep,
            catalytic_positions=[10, 11, 12],
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(stats["sft_anchor"], 0.0)
        self.assertAlmostEqual(stats["kl_k3"], 0.0, places=5)

        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-3)
        opt.zero_grad()
        loss.backward()

        # Frozen LigandMPNN encoder gets 0 grads; V2.1 vcb_mlp + edge_updates + decoder get finite grads
        self.assertEqual(len([p.grad for p in policy.ligandmpnn.parameters() if p.grad is not None]), 0)
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.vcb_mlp.parameters()))
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.edge_updates.parameters()))
        opt.step()

        loss2, stats2 = grpo_loss_for_group(
            policy,
            ref,
            feat,
            native,
            target_mask,
            cands,
            bundle.total,
            cfg,
            generator=gen,
            old_logprobs=old_lp,
            eval_mask=eval_mask,
            context_keep=ctx_keep,
            catalytic_positions=[10, 11, 12],
        )
        self.assertTrue(torch.isfinite(loss2))
        self.assertGreater(stats2["kl_k3"], 0.0)

    def test_hybrid_token_sequence_grpo_v2_1(self):
        torch.manual_seed(11)
        device = torch.device("cpu")
        rec = make_synthetic_enzyme(length=32, seed=23)
        feat = structure_to_feature_dict(rec, device)
        native = feat["S"][0]
        target_mask = feat["mask"][0].bool()

        policy = build_v2_model(device, num_decoder_layers=4, use_vcb=True, unfreeze_encoder=False, use_edge_update=True)
        prepare_policy_for_grpo(policy)
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        cfg = GRPOConfig(group_size=4, kl_beta=0.05, sft_anchor_weight=0.0, token_adv_weight=0.7)
        gen = torch.Generator(device=device).manual_seed(77)
        cands = draw_group_candidates(policy, feat, native, target_mask, cfg, seed=17)
        tok_adv = torch.randn((4, 32), dtype=torch.float32)
        tok_adv = tok_adv - tok_adv.mean(dim=0, keepdim=True)

        eval_mask, ctx_keep = build_grpo_eval_masks(target_mask, 4, 0.5, gen)
        with torch.no_grad():
            old_lp = candidate_token_logprobs(policy, feat, cands, eval_mask, ctx_keep).detach()

        loss, stats = grpo_loss_for_group(
            policy, ref, feat, native, target_mask, cands, [0.1, 0.4, 0.8, 0.2], cfg,
            generator=gen, old_logprobs=old_lp, eval_mask=eval_mask, context_keep=ctx_keep,
            token_advantages=tok_adv,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(stats["kl_k3"], 0.0, places=5)
        self.assertAlmostEqual(stats["ratio_mean"], 1.0, places=4)
        loss.backward()
        self.assertEqual(len([p.grad for p in policy.ligandmpnn.parameters() if p.grad is not None]), 0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.decoder_layers.parameters()))

    def test_v2_2_clean_residual_checkpoint_and_grpo_grad_flow(self):
        from reproduction.enzyarena_rl.train_grpo import load_ligandchorus_checkpoint

        torch.manual_seed(31)
        device = torch.device("cpu")
        rec = make_synthetic_enzyme(length=32, seed=41)
        feat = structure_to_feature_dict(rec, device)
        native = feat["S"][0]
        target_mask = feat["mask"][0].bool()

        orig = build_v2_model(
            device,
            num_decoder_layers=4,
            use_vcb=True,
            unfreeze_encoder=False,
            use_edge_update=True,
            clean_residual=True,
            decoder_dropout=0.0,
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "v2_2_last.pt"
            torch.save(orig.state_dict(), ckpt)
            policy, arch, meta = load_ligandchorus_checkpoint(ckpt, device)
            self.assertEqual(arch, "v2")
            self.assertTrue(meta["clean_residual"])
            self.assertEqual(meta["decoder_dropout"], 0.0)
            self.assertIsNone(policy.self_seq_norm)
            self.assertIsNotNone(policy.vcb_gate)

        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        cfg = GRPOConfig(group_size=4, kl_beta=0.08, sft_anchor_weight=0.0, token_adv_weight=0.8, v2_shell_bonus=0.0)
        gen = torch.Generator(device=device).manual_seed(53)
        cands = draw_group_candidates(policy, feat, native, target_mask, cfg, seed=19)
        tok_adv = torch.randn((4, 32), dtype=torch.float32)
        tok_adv = tok_adv - tok_adv.mean(dim=0, keepdim=True)
        eval_mask, ctx_keep = build_grpo_eval_masks(target_mask, 4, 0.5, gen)
        with torch.no_grad():
            old_lp = candidate_token_logprobs(policy, feat, cands, eval_mask, ctx_keep).detach()

        loss, stats = grpo_loss_for_group(
            policy, ref, feat, native, target_mask, cands, [0.1, 0.5, 0.9, 0.2], cfg,
            generator=gen, old_logprobs=old_lp, eval_mask=eval_mask, context_keep=ctx_keep,
            token_advantages=tok_adv,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(stats["kl_k3"], 0.0, places=5)
        loss.backward()
        self.assertEqual(len([p.grad for p in policy.ligandmpnn.parameters() if p.grad is not None]), 0)
        self.assertIsNotNone(policy.vcb_gate.grad)
        self.assertTrue(torch.isfinite(policy.vcb_gate.grad).all())
        self.assertTrue(policy.edge_updates[0].gate.grad is not None and policy.edge_updates[0].gate.grad.abs().sum() > 0)

    def test_mode_b_block_masked_pll_common_random_numbers(self):
        from types import SimpleNamespace
        from ligandchorus.rl_rewards import AA_ALPHABET, ESMZeroShotScorer

        class DummyTok:
            cls_token_id = 0
            eos_token_id = 2
            unk_token_id = 3
            mask_token_id = 24

        class DummyMLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(30, 16)
                self.proj = torch.nn.Linear(16, 30)

            def forward(self, input_ids):
                # Context-dependent (pairwise neighbor interaction) logits to mimic epistasis
                h = self.emb(input_ids)
                ctx = 0.5 * h + 0.25 * torch.roll(h, 1, dims=1) + 0.25 * torch.roll(h, -1, dims=1)
                return SimpleNamespace(logits=self.proj(ctx))

        torch.manual_seed(7)
        sc = ESMZeroShotScorer.__new__(ESMZeroShotScorer)
        sc.model_name = "dummy-esm"
        sc.device = torch.device("cpu")
        sc.is_saprot = False
        sc.tokenizer = DummyTok()
        sc.model = DummyMLM().eval()
        sc.aa_token_ids = {aa: 4 + i for i, aa in enumerate(AA_ALPHABET)}
        sc._aa_id_list = [sc.aa_token_ids[aa] for aa in AA_ALPHABET]

        wt = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        cands = [wt, "WCDEFGHIKLMNPQRSTVWYACDEFGHIKL", wt]
        s1 = sc.score_mutants_masked_pll(wt, cands, pocket_positions=[0, 1, 2], num_blocks=4, mask_frac=0.2, seed=123)
        s2 = sc.score_mutants_masked_pll(wt, cands, pocket_positions=[0, 1, 2], num_blocks=4, mask_frac=0.2, seed=123)
        self.assertEqual(s1.shape, (3,))
        self.assertTrue(np.isfinite(s1).all())
        np.testing.assert_allclose(s1, s2, atol=1e-6)
        # Identical candidates evaluated on identical shared blocks produce identical scores
        self.assertAlmostEqual(float(s1[0]), float(s1[2]), places=6)
        self.assertNotAlmostEqual(float(s1[0]), float(s1[1]), places=5)

    def test_mode_b_native_per_token_advantages_full_coverage(self):
        from types import SimpleNamespace
        from ligandchorus.rl_rewards import AA_ALPHABET, ESMZeroShotScorer, combine_mode_b_token_advantages

        class DummyTok:
            cls_token_id = 0
            eos_token_id = 2
            unk_token_id = 3
            mask_token_id = 24

        class DummyMLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(30, 16)
                self.proj = torch.nn.Linear(16, 30)

            def forward(self, input_ids):
                h = self.emb(input_ids)
                ctx = 0.5 * h + 0.25 * torch.roll(h, 1, dims=1) + 0.25 * torch.roll(h, -1, dims=1)
                return SimpleNamespace(logits=self.proj(ctx))

        torch.manual_seed(19)
        sc = ESMZeroShotScorer.__new__(ESMZeroShotScorer)
        sc.model_name = "dummy-esm"
        sc.device = torch.device("cpu")
        sc.is_saprot = False
        sc.tokenizer = DummyTok()
        sc.model = DummyMLM().eval()
        sc.aa_token_ids = {aa: 4 + i for i, aa in enumerate(AA_ALPHABET)}
        sc._aa_id_list = [sc.aa_token_ids[aa] for aa in AA_ALPHABET]

        # Length 31 (not divisible by 4) verifies 4 * 0.25 still achieves 100% exact coverage
        wt = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLM"
        cands = [
            wt,
            "WCDEFGHIKLMNPQRSTVWYACDEFGHIKLM",
            "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLW",
            "AYDEFGHIKLMNPQRSTVWYACDEFGHIKLM",
        ]
        seq_s, tok_lp, tok_mask = sc.score_mutants_masked_pll(
            wt,
            cands,
            pocket_positions=[0, 1, 2],
            num_blocks=4,
            mask_frac=0.25,
            seed=99,
            return_per_token=True,
        )
        self.assertEqual(seq_s.shape, (4,))
        self.assertEqual(tok_lp.shape, (4, len(wt)))
        self.assertEqual(tok_mask.shape, (4, len(wt)))
        self.assertTrue(bool(tok_mask.all()))
        self.assertTrue(np.isfinite(tok_lp).all())
        np.testing.assert_allclose(tok_lp.mean(axis=1), seq_s, atol=1e-6)

        stab_delta = np.zeros((4, len(wt)), dtype=np.float64)
        stab_delta[1, 0] = -0.8
        stab_delta[2, -1] = 0.6  # capped at stability_cap=0.20
        adv = combine_mode_b_token_advantages(
            {"esm1v": tok_lp},
            {"esm1v": tok_mask},
            stab_delta=stab_delta,
            zs_weight=0.88,
            stability_weight=0.12,
            stability_cap=0.20,
        )
        self.assertEqual(adv.shape, (4, len(wt)))
        self.assertTrue(np.isfinite(adv).all())
        # Group standardization guarantees zero mean per residue column
        np.testing.assert_allclose(adv.mean(axis=0), 0.0, atol=1e-5)

    def test_full_mode_b_scheme2_cotraining_grpo_step(self):
        torch.manual_seed(43)
        device = torch.device("cpu")
        enz_rec = make_synthetic_enzyme(length=30, seed=51)
        gen_rec = make_synthetic_enzyme(length=26, seed=52)
        enz_feat = structure_to_feature_dict(enz_rec, device)
        gen_feat = structure_to_feature_dict(gen_rec, device)
        native = enz_feat["S"][0]
        target_mask = enz_feat["mask"][0].bool()

        policy = build_v2_model(
            device,
            num_decoder_layers=4,
            use_vcb=True,
            unfreeze_encoder=False,
            use_edge_update=True,
            clean_residual=True,
            decoder_dropout=0.0,
        )
        prepare_policy_for_grpo(policy)
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        cfg = GRPOConfig(group_size=4, kl_beta=0.06, sft_anchor_weight=0.12, token_adv_weight=0.75)
        gen = torch.Generator(device=device).manual_seed(61)
        cands = draw_group_candidates(policy, enz_feat, native, target_mask, cfg, seed=29)

        # Native Mode-B per-token advantage (zero WT cache!) + Scheme-2 general-pool SFT replay
        tok_adv = torch.randn((4, 30), dtype=torch.float32)
        tok_adv = tok_adv - tok_adv.mean(dim=0, keepdim=True)
        eval_mask, ctx_keep = build_grpo_eval_masks(target_mask, 4, 0.5, gen)
        with torch.no_grad():
            old_lp = candidate_token_logprobs(policy, enz_feat, cands, eval_mask, ctx_keep).detach()

        loss, stats = grpo_loss_for_group(
            policy,
            ref,
            enz_feat,
            native,
            target_mask,
            cands,
            [0.2, 0.8, 0.5, 0.1],
            cfg,
            generator=gen,
            old_logprobs=old_lp,
            eval_mask=eval_mask,
            context_keep=ctx_keep,
            token_advantages=tok_adv,
            sft_replay_batch=(gen_feat, gen_feat["S"][0], gen_feat["mask"][0].bool()),
            sft_replay_ratio=0.5,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(stats["kl_k3"], 0.0, places=5)
        self.assertGreater(stats["sft_anchor"], 0.0)
        self.assertIn("sft_general_replay", stats)
        self.assertGreater(stats["sft_general_replay"], 0.0)
        loss.backward()
        self.assertEqual(len([p.grad for p in policy.ligandmpnn.parameters() if p.grad is not None]), 0)
        self.assertIsNotNone(policy.vcb_gate.grad)
        self.assertTrue(torch.isfinite(policy.vcb_gate.grad).all())
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.decoder_layers.parameters()))

    def test_r2_same_weight_invariance_and_temperature_scaling(self):
        """R2 check: same-weight ratio==1, kl_k3==0, kl_categorical==0 across unit & non-unit temperatures."""
        torch.manual_seed(101)
        device = torch.device("cpu")
        rec = make_synthetic_enzyme(length=28, seed=77)
        feat = structure_to_feature_dict(rec, device)
        native = feat["S"][0]
        target_mask = feat["mask"][0].bool()

        policy = build_v2_model(
            device,
            num_decoder_layers=4,
            use_vcb=True,
            unfreeze_encoder=False,
            use_edge_update=True,
            clean_residual=True,
            decoder_dropout=0.0,
        )
        prepare_policy_for_grpo(policy)
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        cfg = GRPOConfig(group_size=4, kl_beta=0.04, sft_anchor_weight=0.0)
        gen = torch.Generator(device=device).manual_seed(13)
        cands = draw_group_candidates(policy, feat, native, target_mask, cfg, seed=17)
        eval_mask, ctx_keep = build_grpo_eval_masks(target_mask, 4, 0.5, gen)

        with torch.no_grad():
            lp_t1, logits_t1 = candidate_token_logprobs(
                policy, feat, cands, eval_mask, ctx_keep, temperature=1.0, return_logits=True
            )
            lp_t027, logits_t027 = candidate_token_logprobs(
                policy, feat, cands, eval_mask, ctx_keep, temperature=0.27, return_logits=True
            )
            lp_ref = candidate_token_logprobs(ref, feat, cands, eval_mask, ctx_keep, temperature=1.0)
        # Same weights -> identical logprobs & zero categorical KL
        self.assertTrue(torch.allclose(lp_t1, lp_ref, atol=1e-5))
        self.assertAlmostEqual(float(categorical_kl_divergence(logits_t1, logits_t1).max()), 0.0, places=6)
        # Non-unit temperature strictly sharpens log-probabilities and scales returned logits by 1/T
        self.assertFalse(torch.allclose(lp_t1[eval_mask], lp_t027[eval_mask], atol=1e-3))
        self.assertTrue(torch.allclose(logits_t1 / 0.27, logits_t027, atol=1e-4))

        loss, stats = grpo_loss_for_group(
            policy, ref, feat, native, target_mask, cands, [0.1, 0.4, 0.9, 0.2], cfg,
            generator=gen, old_logprobs=lp_t1, eval_mask=eval_mask, context_keep=ctx_keep,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(stats["ratio_mean"], 1.0, places=5)
        self.assertAlmostEqual(stats["kl_k3"], 0.0, places=6)
        self.assertAlmostEqual(stats["kl_categorical"], 0.0, places=6)

    def test_r2_enumerable_toy_policy_k3_vs_categorical_kl(self):
        """R2 check: on-policy E_{y~pi}[k3] == exact categorical D_KL, whereas off-policy/temp shift diverges."""
        rng = torch.Generator().manual_seed(2026)
        pi_logits = torch.randn((5, 20), generator=rng) * 1.2
        ref_logits = torch.randn((5, 20), generator=rng) * 1.2
        pi_lp = torch.log_softmax(pi_logits, dim=-1)
        ref_lp = torch.log_softmax(ref_logits, dim=-1)
        pi_p = pi_lp.exp()

        # Exact categorical KL D_KL(pi || ref)
        exact_kl = categorical_kl_divergence(pi_logits, ref_logits)
        # Enumerating all 20 actions weighted by on-policy pi_p reproduces exact_kl identically
        k3_all = k3_kl_divergence(pi_lp, ref_lp)  # [5, 20]
        on_policy_expected_k3 = (pi_p * k3_all).sum(dim=-1)
        self.assertTrue(torch.allclose(on_policy_expected_k3, exact_kl, atol=1e-5))

        # Off-policy sampling at sharpened temperature T=0.35 biases E_q[k3] away from D_KL(pi || ref)
        q_p = torch.softmax(pi_logits / 0.35, dim=-1)
        off_policy_expected_k3 = (q_p * k3_all).sum(dim=-1)
        self.assertGreater(float((off_policy_expected_k3 - exact_kl).abs().max()), 1e-2)

    def test_r1_saprot_explicit_3di_vs_masked_hash_and_provenance(self):
        """R1 check: SaProt explicit_3di (aa_given_3di & joint_vocab), #{3di} masking, length guard & metadata."""
        from ligandchorus.rl_rewards import AA_ALPHABET, ESMZeroShotScorer

        struct_letters = ("a", "c", "d", "v", "#")
        vocab = {"<cls>": 0, "<eos>": 1, "<mask>": 2, "<unk>": 3}
        idx = 4
        for st in struct_letters:
            vocab[f"#{st}"] = idx
            idx += 1
            for aa in AA_ALPHABET:
                vocab[f"{aa}{st}"] = idx
                idx += 1

        class _FakeSaProtTok:
            cls_token_id = 0
            eos_token_id = 1
            mask_token_id = 2
            unk_token_id = 3

            def convert_tokens_to_ids(self, tok: str) -> int:
                return vocab.get(tok, 3)

        class _FakeSaProtModel:
            def __call__(self, input_ids):
                # Deterministic logits that depend on input_ids so #{3di} vs <mask> and {aa}{3di} vs {aa}# differ
                b, l = input_ids.shape
                v = len(vocab)
                pos = torch.arange(v, dtype=torch.float32).view(1, 1, v)
                sig = (input_ids.float().unsqueeze(-1) * 0.13 + pos * 0.07).sin()
                return type("Out", (), {"logits": sig})()

        sc = ESMZeroShotScorer.__new__(ESMZeroShotScorer)
        sc.model_name = "mock/SaProt_650M_AF2"
        sc.device = torch.device("cpu")
        sc.is_saprot = True
        sc.tokenizer = _FakeSaProtTok()
        sc.model = _FakeSaProtModel()
        sc.aa_token_ids = {aa: vocab[f"{aa}#"] for aa in AA_ALPHABET}
        sc._aa_id_list = [sc.aa_token_ids[aa] for aa in AA_ALPHABET]

        wt = "ACDEFGHIKLMNPQRS"
        cands = [wt, "WCDEFGHIKLMNPQRS", "ACDEFGHIKLMNPQRW"]
        three_di = "acdvacdvacdvacdv"

        # Length mismatch in explicit_3di MUST raise ValueError (no silent truncation)
        with self.assertRaises(ValueError):
            sc.score_mutants_masked_pll(wt, cands, foldseek_3di=three_di[:-1], structure_mode="explicit_3di")

        s_hash = sc.score_mutants_masked_pll(wt, cands, structure_mode="masked_hash", seed=7)
        meta_hash = dict(sc.last_score_metadata)
        self.assertEqual(meta_hash["structure_mode"], "masked_hash")
        self.assertEqual(meta_hash["token_score_definition"], "joint_vocab")

        s_3di_cond, tok_lp, tok_m = sc.score_mutants_masked_pll(
            wt,
            cands,
            foldseek_3di=three_di,
            structure_mode="explicit_3di",
            token_score_definition="aa_given_3di",
            three_di_source="unit_test",
            residue_map_hash="deadbeef",
            seed=7,
            return_per_token=True,
        )
        meta_cond = dict(sc.last_score_metadata)
        self.assertEqual(meta_cond["structure_mode"], "explicit_3di")
        self.assertEqual(meta_cond["token_score_definition"], "aa_given_3di")
        self.assertEqual(meta_cond["mask_token_strategy"], "hash_plus_3di")
        self.assertAlmostEqual(meta_cond["valid_3di_fraction"], 1.0)
        self.assertTrue(bool(tok_m.all()))
        np.testing.assert_allclose(tok_lp.mean(axis=1), s_3di_cond, atol=1e-6)

        s_3di_joint = sc.score_mutants_masked_pll(
            wt,
            cands,
            foldseek_3di=three_di,
            structure_mode="explicit_3di",
            token_score_definition="joint_vocab",
            seed=7,
        )
        # Conditional over 20 aa tokens has strictly higher log-prob than full joint vocab
        self.assertTrue(bool((s_3di_cond > s_3di_joint).all()))
        self.assertFalse(np.allclose(s_hash, s_3di_joint))
        # Exact reproducibility under same seed
        s_3di_cond_2 = sc.score_mutants_masked_pll(
            wt, cands, foldseek_3di=three_di, structure_mode="explicit_3di", token_score_definition="aa_given_3di", seed=7
        )
        np.testing.assert_allclose(s_3di_cond, s_3di_cond_2, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
