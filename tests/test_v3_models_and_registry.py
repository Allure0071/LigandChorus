"""Architectural invariant tests for LigandChorus V3, CatalyticShellAdapter, and checkpoint registry."""

from pathlib import Path

import pytest
import torch

from ligandchorus.data import structure_to_feature_dict
from ligandchorus.model import build_model as build_v1_model
from ligandchorus.models import (
    BUILTIN_PRESETS,
    CatalyticShellAdapter,
    LigandChorusV3,
    build_v3_stage2_model,
    load_checkpoint,
    load_decoding_presets,
    verify_encoder_frozen,
)
from ligandchorus.v2_model import build_v2_model
from tests.conftest import build_tiny_v3_stage2


def test_v3_exact_paper_parameter_counts():
    model = build_v3_stage2_model("cpu", encoder_weights_path=None)
    dec_params = sum(p.numel() for p in model.decoder_parameters())
    ad_params = sum(p.numel() for p in model.adapter_parameters())
    enc_trainable = sum(p.numel() for p in model.ligandmpnn.parameters() if p.requires_grad)

    assert dec_params == 3_992_852
    assert ad_params == 306_240
    assert enc_trainable == 0

    # Putting V3 into train() must keep frozen encoder strictly in eval()
    model.train()
    assert model.ligandmpnn.training is False


def test_stage2_step0_bitwise_identical_to_stage1(synthetic_record):
    device = torch.device("cpu")
    v3_s2 = build_tiny_v3_stage2(device).eval()
    v3_s1 = LigandChorusV3(v3_s2.base, adapter=None).eval()

    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    enc_s1 = v3_s1.encode(feat)
    enc_s2 = v3_s2.encode(feat)
    assert torch.equal(enc_s1[0], enc_s2[0])

    noisy = torch.full_like(feat["S"], v3_s2.mask_token)
    clock = torch.zeros(1, device=device)
    logits_s1 = v3_s1.decode(enc_s1, feat["mask"], noisy, clock)
    logits_s2 = v3_s2.decode(enc_s2, feat["mask"], noisy, clock)
    assert torch.equal(logits_s1, logits_s2)


def test_catalytic_shell_adapter_zero_non_shell_leakage(synthetic_record):
    device = torch.device("cpu")
    v3 = build_tiny_v3_stage2(device).eval()
    # Open the gate so adapter actively injects 48-atom chemical context
    with torch.no_grad():
        v3.adapter.gate.fill_(0.5)

    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    static_enc = v3.encode_static(feat)
    h_V_base, _, _, _, shell = v3.base.apply_vcb(static_enc)
    Y48, Yt48, Ym48 = feat["_ctx48"]

    # Confirm fixture contains both active-shell and non-shell residues
    assert bool(shell.any()) and bool((~shell).any())

    out_orig = v3.adapter(h_V_base, feat["X"], Y48, Yt48, Ym48, shell)

    # Non-shell residues must have EXACT zero change from h_V_base
    assert torch.equal(out_orig[:, ~shell[0]], h_V_base[:, ~shell[0]])
    # Active-shell residues must be non-trivially updated and finite
    assert torch.isfinite(out_orig).all()
    assert not torch.allclose(out_orig[:, shell[0]], h_V_base[:, shell[0]])

    # Perturbing 48-atom features on non-shell residues cannot leak into ANY residue
    Y48_pert = Y48.clone()
    Yt48_pert = Yt48.clone()
    Y48_pert[:, ~shell[0]] += 100.0
    Yt48_pert[:, ~shell[0]] = 26
    out_pert = v3.adapter(h_V_base, feat["X"], Y48_pert, Yt48_pert, Ym48, shell)
    assert torch.equal(out_orig, out_pert)


def test_checkpoint_autodetect_and_roundtrip_all_generations(tmp_path: Path, synthetic_record):
    device = torch.device("cpu")
    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    noisy = torch.full_like(feat["S"], 20)
    clock = torch.zeros(1, device=device)

    # 1. V1
    v1 = build_v1_model(device).eval()
    p_v1 = tmp_path / "v1.pt"
    torch.save(v1.state_dict(), p_v1)
    loaded_v1, kind_v1 = load_checkpoint(p_v1, device)
    assert kind_v1 == "v1"
    with torch.no_grad():
        assert torch.allclose(
            v1.decode(v1.ligandmpnn.encode(feat), feat["mask"], noisy, clock),
            loaded_v1.decode(loaded_v1.ligandmpnn.encode(feat), feat["mask"], noisy, clock),
        )

    # 2. V2 (uses 128d encoder directly without projection)
    v2 = build_v2_model(device, hidden_dim=128, num_decoder_layers=2, clean_residual=True).eval()
    p_v2 = tmp_path / "v2.pt"
    torch.save(v2.state_dict(), p_v2)
    loaded_v2, kind_v2 = load_checkpoint(p_v2, device)
    assert kind_v2 == "v2"
    with torch.no_grad():
        assert torch.allclose(
            v2.decode(v2.encode(feat), feat["mask"], noisy, clock),
            loaded_v2.decode(loaded_v2.encode(feat), feat["mask"], noisy, clock),
        )

    # 3. V3 Stage 1
    v3_s2 = build_tiny_v3_stage2(device).eval()
    v3_s1 = LigandChorusV3(v3_s2.base, adapter=None).eval()
    p_s1 = v3_s1.save_checkpoint(tmp_path / "v3_s1.pt")
    loaded_s1, kind_s1 = load_checkpoint(p_s1, device)
    assert kind_s1 == "v3_stage1"
    assert not loaded_s1.has_adapter

    # 4. V3 Stage 2 / M5
    with torch.no_grad():
        v3_s2.adapter.gate.fill_(0.25)
    p_s2 = v3_s2.save_checkpoint(tmp_path / "v3_s2.pt")
    loaded_s2, kind_s2 = load_checkpoint(p_s2, device)
    assert kind_s2 == "v3_stage2"
    assert loaded_s2.has_adapter
    with torch.no_grad():
        assert torch.equal(
            v3_s2.decode(v3_s2.encode(feat), feat["mask"], noisy, clock),
            loaded_s2.decode(loaded_s2.encode(feat), feat["mask"], noisy, clock),
        )

    # Encoder freeze verifier detects 1-ULP tampering
    ref_enc = {k: v.detach().cpu().clone() for k, v in loaded_s2.ligandmpnn.state_dict().items()}
    assert verify_encoder_frozen(loaded_s2, ref_enc) is True
    with torch.no_grad():
        next(loaded_s2.ligandmpnn.parameters()).add_(1e-6)
    assert verify_encoder_frozen(loaded_s2, ref_enc) is False


def test_decoding_presets_json_matches_builtins():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "decoding_presets.json"
    loaded = load_decoding_presets(cfg_path)
    assert set(BUILTIN_PRESETS.keys()).issubset(loaded.keys())
    for name, preset in BUILTIN_PRESETS.items():
        assert loaded[name].inside == preset.inside
        assert loaded[name].outside == preset.outside
        assert loaded[name].rounds == preset.rounds
        assert loaded[name].refine_rounds == preset.refine_rounds
        assert loaded[name].shell_bonus == preset.shell_bonus
        assert loaded[name].use_bf16 == preset.use_bf16
        assert loaded[name].conf_mode == preset.conf_mode
        assert loaded[name].schedule == preset.schedule
        assert loaded[name].spatial_r_cut == preset.spatial_r_cut
        assert loaded[name].spatial_scope == preset.spatial_scope
        assert loaded[name].remask_mode == preset.remask_mode
        assert loaded[name].remask_no_repeat == preset.remask_no_repeat
        assert loaded[name].remask_spatial == preset.remask_spatial
        assert loaded[name].pocket_remask_bias == preset.pocket_remask_bias


def test_v3_sampling_determinism_and_optional_cuda_bf16(synthetic_record):
    device = torch.device("cpu")
    model = build_tiny_v3_stage2(device).eval()
    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    enc = model.encode(feat)
    design = feat["mask"].bool()

    s_a = model.sample_v2(enc, feat["mask"], design, samples=4, rounds=3, refine_rounds=1, seed=101)
    s_b = model.sample_v2(enc, feat["mask"], design, samples=4, rounds=3, refine_rounds=1, seed=101)
    s_c = model.sample_v2(enc, feat["mask"], design, samples=4, rounds=3, refine_rounds=1, seed=202)
    assert torch.equal(s_a, s_b)
    assert not torch.equal(s_a, s_c)
    assert int(s_a.min()) >= 0 and int(s_a.max()) < 20

    if torch.cuda.is_available():
        cu = torch.device("cuda")
        m_cu = build_tiny_v3_stage2(cu).eval()
        f_cu = structure_to_feature_dict(synthetic_record, cu, include_ctx48=True)
        out_bf16 = m_cu.sample_v2(
            m_cu.encode(f_cu), f_cu["mask"], f_cu["mask"].bool(), samples=4, rounds=3, refine_rounds=1, use_bf16=True
        )
        assert out_bf16.shape == (4, synthetic_record["X"].shape[0])
        assert int(out_bf16.min()) >= 0 and int(out_bf16.max()) < 20


def test_v3_fixed_tokens_inpainting_contract(synthetic_record):
    from ligandchorus.infer import infer_record
    from ligandchorus.models import DecodingPreset

    device = torch.device("cpu")
    model = build_tiny_v3_stage2(device).eval()
    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    enc = model.encode(feat)
    full_design = feat["mask"].bool()

    # 1. Backward compatibility: fixed_tokens=None must be bitwise identical to unconditional sampling
    uncond_a = model.sample_v2(enc, feat["mask"], full_design, samples=4, rounds=4, refine_rounds=1, seed=77)
    uncond_b = model.sample_v2(
        enc, feat["mask"], full_design, samples=4, rounds=4, refine_rounds=1, seed=77, fixed_tokens=None
    )
    assert torch.equal(uncond_a, uncond_b)

    # 2. Catalytic-site locking: fixed positions must remain 100% unchanged across all samples & refine rounds
    fixed_pos = [0, 3, 7]
    preset = DecodingPreset("test_inpaint", 0.25, 0.32, 4, 2, 0.25, -0.15, False)
    out = infer_record(
        model,
        "v3_stage2",
        synthetic_record,
        device,
        preset,
        samples=6,
        seed=123,
        fixed_positions=fixed_pos,
    )
    assert out.shape == (6, synthetic_record["X"].shape[0])
    assert int(out.min()) >= 0 and int(out.max()) < 20
    nat_s = torch.as_tensor(synthetic_record["S"], dtype=torch.long)
    for p in fixed_pos:
        assert torch.all(out[:, p] == nat_s[p])

    # 3. Changing fixed_tokens identity must change unlocked decoder logits (real conditioning, not post-hoc overwrite)
    alt_s = nat_s.clone()
    for p in fixed_pos:
        alt_s[p] = (nat_s[p] + 5) % 20
    state_nat = torch.full((1, len(nat_s)), model.mask_token, dtype=torch.long, device=device)
    state_alt = state_nat.clone()
    for p in fixed_pos:
        state_nat[0, p] = nat_s[p]
        state_alt[0, p] = alt_s[p]
    clock = torch.tensor([len(fixed_pos) / float(len(nat_s))], device=device)
    with torch.no_grad():
        logits_nat = model.decode(enc, feat["mask"], state_nat, clock)
        logits_alt = model.decode(enc, feat["mask"], state_alt, clock)
    unlocked = [i for i in range(len(nat_s)) if i not in fixed_pos]
    assert not torch.allclose(logits_nat[:, unlocked], logits_alt[:, unlocked])
    out_alt = infer_record(
        model,
        "v3_stage2",
        synthetic_record,
        device,
        preset,
        samples=6,
        seed=123,
        fixed_positions=fixed_pos,
        fixed_tokens=alt_s.unsqueeze(0),
    )
    for p in fixed_pos:
        assert torch.all(out_alt[:, p] == alt_s[p])


def test_v3_spatial_gibbs_remdm_decoding_and_inpainting(synthetic_record):
    from ligandchorus.infer import infer_record

    device = torch.device("cpu")
    model = build_tiny_v3_stage2(device).eval()
    feat = structure_to_feature_dict(synthetic_record, device, include_ctx48=True)
    enc = model.encode(feat)
    design = feat["mask"].bool()
    ca = feat["X"][:, :, 1, :]

    # 1. Default kwargs remain strictly backward-compatible and deterministic
    base_a = model.sample_v2(enc, feat["mask"], design, samples=4, rounds=4, refine_rounds=2, seed=55)
    base_b = model.sample_v2(
        enc, feat["mask"], design, samples=4, rounds=4, refine_rounds=2, seed=55,
        conf_mode="max_p", schedule="linear", spatial_r_cut=0.0,
        remask_mode="stale", remask_no_repeat=False, remask_spatial=False, ca_coords=ca,
    )
    assert torch.equal(base_a, base_b)

    # 2. Spatial-NMS unit invariant: touching residues (< 7A) are repelled when independent set fits quota
    score = torch.tensor([[1.0, 0.99, 0.50, 0.40]])
    eligible = torch.tensor([[True, True, True, True]])
    adj = torch.tensor([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    picked = model.base._select_spatial_nms(score, eligible, adj, quota=2, penalty=10.0)
    assert picked[0].tolist() == [True, False, True, False]

    # 3. Registered `v3_m5_sg_8p2` preset works end-to-end (unconditional + fixed-anchor inpainting)
    assert "v3_m5_sg_8p2" in BUILTIN_PRESETS
    sg_preset = BUILTIN_PRESETS["v3_m5_sg_8p2"]
    assert sg_preset.conf_mode == "margin"
    assert sg_preset.schedule == "ramp15"
    assert sg_preset.spatial_r_cut == 7.0
    assert sg_preset.remask_mode == "early_first"
    assert sg_preset.remask_no_repeat is True
    assert sg_preset.remask_spatial is True

    out_a = infer_record(model, "v3_stage2", synthetic_record, device, sg_preset, samples=4, seed=99)
    out_b = infer_record(model, "v3_stage2", synthetic_record, device, sg_preset, samples=4, seed=99)
    assert torch.equal(out_a, out_b)
    assert out_a.shape == (4, synthetic_record["X"].shape[0])
    assert int(out_a.min()) >= 0 and int(out_a.max()) < 20

    fixed_pos = [0, 4, 8]
    out_fix = infer_record(
        model, "v3_stage2", synthetic_record, device, sg_preset, samples=4, seed=99, fixed_positions=fixed_pos
    )
    nat_s = torch.as_tensor(synthetic_record["S"], dtype=torch.long)
    for p in fixed_pos:
        assert torch.all(out_fix[:, p] == nat_s[p])

    # 4. Registered `v3_m5_psg_8p2` (Pocket-Protected Spatial-Gibbs) works end-to-end & deterministically
    assert "v3_m5_psg_8p2" in BUILTIN_PRESETS
    psg_preset = BUILTIN_PRESETS["v3_m5_psg_8p2"]
    assert psg_preset.conf_mode == "hybrid_margin"
    assert psg_preset.spatial_scope == "scaffold_only"
    assert psg_preset.pocket_remask_bias == -0.25
    assert psg_preset.shell_bonus == -0.15

    psg_a = infer_record(model, "v3_stage2", synthetic_record, device, psg_preset, samples=4, seed=99)
    psg_b = infer_record(model, "v3_stage2", synthetic_record, device, psg_preset, samples=4, seed=99)
    assert torch.equal(psg_a, psg_b)
    assert psg_a.shape == (4, synthetic_record["X"].shape[0])
    assert int(psg_a.min()) >= 0 and int(psg_a.max()) < 20

    psg_fix = infer_record(
        model, "v3_stage2", synthetic_record, device, psg_preset, samples=4, seed=99, fixed_positions=fixed_pos
    )
    for p in fixed_pos:
        assert torch.all(psg_fix[:, p] == nat_s[p])
