# LigandChorus / LigandChorus-Q Unattended Audit & Ablation Summary
Generated UTC: `2026-12-03T13:25:27.126328+00:00`

> **59-family temporal blind test (`>= 2025-08-06`) status**: **100% SEALED (UNTOUCHED)**

## Q0 Read-Only Audit — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/Q0/family_comparison.json`
```json
{
  "per_model_sensitivity": {
    "v2_2_base": {
      "converged": "32/32",
      "all8_equal_weight_mean_dE": -9.79,
      "all8_family_median_dE": -25.33,
      "all8_delta_vs_base_mean": 0.0,
      "all8_delta_vs_base_median": 0.0,
      "all8_wins_vs_base": "0/8",
      "no_1yqj_7fam_mean_dE": -26.73,
      "no_1yqj_7fam_median_dE": -27.47,
      "no_1yqj_7fam_delta_vs_base_mean": 0.0,
      "no_1yqj_7fam_delta_vs_base_median": 0.0,
      "no_1yqj_7fam_wins_vs_base": "0/7",
      "1yqj_only_dE": 108.79,
      "1yqj_only_delta_vs_base": 0.0,
      "clash_rate_pct": 21.9,
      "140_80enz_med": 64.52,
      "140_80enz_macro": 63.23,
      "140_60nonenz_med": 60.34,
      "140_60nonenz_macro": 54.63
    },
    "linear_ep2": {
      "converged": "32/32",
      "all8_equal_weight_mean_dE": -2.15,
      "all8_family_median_dE": -20.36,
      "all8_delta_vs_base_mean": 7.64,
      "all8_delta_vs_base_median": 0.77,
      "all8_wins_vs_base": "2/8",
      "no_1yqj_7fam_mean_dE": -25.0,
      "no_1yqj_7fam_median_dE": -20.64,
      "no_1yqj_7fam_delta_vs_base_mean": 1.73,
      "no_1yqj_7fam_delta_vs_base_median": 0.55,
      "no_1yqj_7fam_wins_vs_base": "2/7",
      "1yqj_only_dE": 157.8,
      "1yqj_only_delta_vs_base": 49.01,
      "clash_rate_pct": 25.0,
      "140_80enz_med": 68.12,
      "140_80enz_macro": 62.9,
      "140_60nonenz_med": 59.78,
      "140_60nonenz_macro": 53.76
    },
    "linear_ep6": {
      "converged": "32/32",
      "all8_equal_weight_mean_dE": -8.47,
      "all8_family_median_dE": -23.79,
      "all8_delta_vs_base_mean": 1.32,
      "all8_delta_vs_base_median": 0.75,
      "all8_wins_vs_base": "3/8",
      "no_1yqj_7fam_mean_dE": -26.55,
      "no_1yqj_7fam_median_dE": -26.81,
      "no_1yqj_7fam_delta_vs_base_mean": 0.19,
      "no_1yqj_7fam_delta_vs_base_median": 0.66,
      "no_1yqj_7fam_wins_vs_base": "3/7",
      "1yqj_only_dE": 118.06,
      "1yqj_only_delta_vs_base": 9.27,
      "clash_rate_pct": 21.9,
      "140_80enz_med": 68.0,
      "140_80enz_macro": 61.78,
      "140_60nonenz_med": 58.46,
      "140_60nonenz_macro": 52.88
    },
    "hinge_ep2": {
      "converged": "31/32",
      "all8_equal_weight_mean_dE": -3.01,
      "all8_family_median_dE": -18.07,
      "all8_delta_vs_base_mean": 6.79,
      "all8_delta_vs_base_median": 3.77,
      "all8_wins_vs_base": "0/8",
      "no_1yqj_7fam_mean_dE": -20.42,
      "no_1yqj_7fam_median_dE": -21.81,
      "no_1yqj_7fam_delta_vs_base_mean": 6.31,
      "no_1yqj_7fam_delta_vs_base_median": 1.92,
      "no_1yqj_7fam_wins_vs_base": "0/7",
      "1yqj_only_dE": 118.87,
      "1yqj_only_delta_vs_base": 10.08,
      "clash_rate_pct": 32.3,
      "140_80enz_med": 66.53,
      "140_80enz_macro": 62.26,
      "140_60nonenz_med": 60.91,
      "140_60nonenz_macro": 54.86
    },
    "hinge_ep4": {
      "converged": "32/32",
      "all8_equal_weight_mean_dE": -10.24,
      "all8_family_median_dE": -22.03,
      "all8_delta_vs_base_mean": -0.45,
      "all8_delta_vs_base_median": 1.29,
      "all8_wins_vs_base": "2/8",
      "no_1yqj_7fam_mean_dE": -19.78,
      "no_1yqj_7fam_median_dE": -22.16,
      "no_1yqj_7fam_delta_vs_base_mean": 6.95,
      "no_1yqj_7fam_delta_vs_base_median": 1.31,
      "no_1yqj_7fam_wins_vs_base": "1/7",
      "1yqj_only_dE": 56.55,
      "1yqj_only_delta_vs_base": -52.24,
      "clash_rate_pct": 28.1,
      "140_80enz_med": 66.24,
      "140_80enz_macro": 62.47,
      "140_60nonenz_med": 61.17,
      "140_60nonenz_macro": 55.02
    }
  },
  
... (truncated; see full JSON)
```

## Q1 Replicate Noise Benchmark (216 confs) — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/Q1/q1_noise_and_ranking_report.json`
```json
{
  "run_id": "Q1_20261203",
  "created_utc": "2026-12-03T08:46:33.957791+00:00",
  "protocol": {
    "fixed_pocket_rule": "Native pocket_positions_global (1-based) strictly frozen per enzyme across all candidates and packing seeds",
    "cut_terminus_capping": "OpenBabel pH 7.4 + neutral removal of artificial backbone-cut -NH3+ proton",
    "qm_protocol": "GFN-FF(ALPB water, $fix backbone+ligand, maxcycle=80) -> GFN2-xTB 6.8.0 (ALPB water) 4 SP energies",
    "signed_dE_relax": "E_cpx_after - E_cpx_before (unclamped)",
    "packing_seeds": [
      101,
      202,
      303
    ],
    "cpu_budget": "12 workers x 4 OMP threads = 48/192 cores (nice -n 10)"
  },
  "timing": {
    "gpu_packing_sec": 37.8,
    "qm_parallel_sec": 689.4,
    "throughput_confs_per_min": 18.8,
    "total_elapsed_sec": 728.0
  },
  "qc_summary": {
    "total_conformations": 216,
    "numeric_converged": 216,
    "numeric_converged_pct": 100.0,
    "qc_pass_clean": 216,
    "qc_pass_pct": 100.0,
    "flag_gfn2_energy_increased": 0,
    "flag_bond_anomaly": 0,
    "flag_severe_clash_gt_50kcal": 22,
    "status_counts": {
      "ok": 216
    }
  },
  "replicate_noise_kcal": {
    "n_replicate_diffs": 216,
    "median_abs_diff": 0.362,
    "p75_abs_diff": 1.51,
    "p90_abs_diff": 5.158,
    "tau_noise_p95": 30.525,
    "max_abs_diff": 156.57,
    "mean_within_cand_sd": 3.725
  },
  "ranking_stability": {
    "all_pairs_3seed_consistent": "147/180 (81.7%)",
    "above_5kcal_3seed_consistent": "47/54 (87.0%)",
    "above_tau95_3seed_consistent": "18/22 (81.8%)",
    "pass_rate_above_tau95_pct": 10.0
  },
  "enzymes": [
    {
      "target_id": "6atr_1",
      "pdb_id": "6atr",
      "release_date": "2018-09-12",
      "ec1": "1",
      "size_bin": "small",
      "n_fixed_pocket_res": 10,
      "fixed_pocket_res_1based": [
        8,
        14,
        40,
        44,
        53,
        54,
        55,
        66,
        67,
        219
      ],
      "n_candidates": 6
    },
    {
      "target_id": "5lx6_1",
      "pdb_id": "5lx6",
      "release_date": "2017-01-11",
      "ec1": "2",
      "size_bin": "small",
      "n_fixed_pocket_res": 10,
      "fixed_pocket_res_1based": [
        71,
        91,
        95,
        96,
        103,
        105,
        110,
        111,
        116,
        171
      ],
      "n_candidates": 6
    },
    {
      "target_id": "2w39_1",
      "pdb_id": "2w39",
      "release_date": "2009-07-21",
      "ec1": "3",
      "size_bin": "small",
      "n_fixed_pocket_res": 12,
      "fixed_pocket_res_1based": [
        27,
        73,
        99,
        101,
        103,
        110,
        115,
        117,
        120,
        133,
        162,
        250
      ],
      "n_candidates": 6
    },
    {
      "target_id": "9fd9_1",
      "pdb_id": "9fd9",
      "release_date": "2025-03-12",
      "ec1": "4",
      "size_bin": "small",
      "n_fixed_pocket_res": 13,
      "fixed_pocket_res_1based": [
        16,
        17,
        40,
        41,
        42,
        66,
        69,
        95,
        132,
        160,
        165,
        194,
        196
      ],
      "n_candidates": 6
    },
    {
      "target_id": "4k39_1",
      "pdb_id": "4k39",
      "release_date": "2013-05-08",
      "ec1": "1",
      "size_bin": "med",
      "n_fixed_pocket_res": 17,
      "fixed_pocket_res_1based": [
        14,
        20,
        21,
        22,
        23,
        55,
        58,
        59,
        89,
        91,
        113,
   
... (truncated; see full JSON)
```

## Q2 Base vs Stage-B Independent QM (864 confs) — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/Q2/q2_paired_physical_report.json`
```json
{
  "run_id": "Q2_20261203",
  "created_utc": "2026-12-03T10:24:49.902755+00:00",
  "timing": {
    "gpu_packing_sec": 149.7,
    "qm_parallel_sec": 4834.5,
    "throughput_confs_per_min": 10.7,
    "total_elapsed_sec": 4985.4
  },
  "qc_by_model": {
    "v2_2_base": {
      "ok": 408,
      "qc_pass_clean": 403,
      "flag_gfn2_energy_increased": 5,
      "positive_dE_clash": 70,
      "flag_severe_clash_gt_50": 38,
      "gfnff_fail:rc_0": 5,
      "sp_fail:timeout/ok/ok": 16,
      "flag_bond_anomaly": 1,
      "sp_fail:ok/ok/rc_1": 2,
      "sp_fail:ok/ok/timeout": 1
    },
    "stageB_step800": {
      "ok": 417,
      "qc_pass_clean": 408,
      "positive_dE_clash": 69,
      "flag_severe_clash_gt_50": 31,
      "flag_gfn2_energy_increased": 8,
      "gfnff_fail:rc_0": 4,
      "sp_fail:timeout/ok/ok": 11,
      "flag_bond_anomaly": 1
    }
  },
  "paired_all_24": {
    "label": "all_24_validation_enzymes",
    "n_enzymes": 24,
    "base_enzyme_median_dE": -54.368,
    "stageB_enzyme_median_dE": -62.392,
    "base_enzyme_mean_dE": -69.895,
    "stageB_enzyme_mean_dE": -71.256,
    "paired_delta_med_median": -0.105,
    "paired_delta_med_iqr": [
      -3.579,
      1.67
    ],
    "paired_delta_med_boot95_ci": [
      -2.799,
      0.941
    ],
    "paired_delta_med_mean": -1.361,
    "paired_delta_med_mean_boot95_ci": [
      -9.777,
      6.597
    ],
    "stageB_win_rate_by_med": "13/24 (54.2%)",
    "paired_delta_mean_median": -1.046,
    "stageB_win_rate_by_mean": "14/24 (58.3%)"
  },
  "paired_no_severe_outlier": {
    "label": "exclude_med_dE_gt_50_outliers",
    "n_enzymes": 23,
    "base_enzyme_median_dE": -54.456,
    "stageB_enzyme_median_dE": -66.374,
    "base_enzyme_mean_dE": -76.57,
    "stageB_enzyme_mean_dE": -77.872,
    "paired_delta_med_median": -0.07,
    "paired_delta_med_iqr": [
      -3.763,
      1.987
    ],
    "paired_delta_med_boot95_ci": [
      -2.799,
      0.951
    ],
    "paired_delta_med_mean": -1.302,
    "paired_delta_med_mean_boot95_ci": [
      -10.103,
      7.172
    ],
    "stageB_win_rate_by_med": "12/23 (52.2%)",
    "paired_delta_mean_median": -0.479,
    "stageB_win_rate_by_mean": "13/23 (56.5%)"
  },
  "stratified_by_pocket_size": {
    "small": {
      "label": "size_small",
      "n_enzymes": 8,
      "base_enzyme_median_dE": -57.666,
      "stageB_enzyme_median_dE": -56.233,
      "base_enzyme_mean_dE": -73.808,
      "stageB_enzyme_mean_dE": -80.439,
      "paired_delta_med_median": -0.105,
      "paired_delta_med_iqr": [
        -1.085,
        0.419
      ],
      "paired_delta_med_boot95_ci": [
        -2.712,
        0.941
      ],
      "paired_delta_med_mean": -6.631,
      "paired_delta_med_mean_boot95_ci": [
        -20.338,
        0.796
      ],
      "stageB_win_rate_by_med": "5/8 (62.5%)",
      "paired_delta_mean_median": -4.889,
      "stageB_win_rate_by_mean": "5/8 (62.5%)"
    },
    "med": {
      "label": "size_med",
      "n_enzymes": 8,
      "base_enzyme_median_dE": -71.174,
      "stageB_enzyme_median_dE": -80.585,
      "base_enzyme_mean_dE": -80.111,
      "stageB_enzyme_mean_dE": -89.108,
      "paired_delta_med_median": -3.465,
      "paired_delta_med_iqr": [
        -9.059,
        0.285
      ],
      "paired_delta_med_boot95_ci": [
        -12.959,
        0.453
      ],
      "paired_delta_med_mean": -8.998,
      "paired_delta_med_mean_boot95_ci": [
        -21.419,
        -0.61
      ],
      "stageB_win_rate_by_med": "5/8 (62.5%)",
      "paired_
... (truncated; see full JSON)
```

## Q3 Controlled 4-Arm Equal-Budget Ablation — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/Q3/q3_4arm_controlled_report.json`
```json
{
  "timestamp_utc": "2026-12-03T11:41:13.940994+00:00",
  "elapsed_s": 4192.9,
  "q2_gate_context": {
    "q2_all_24": {
      "label": "all_24_validation_enzymes",
      "n_enzymes": 24,
      "base_enzyme_median_dE": -54.368,
      "stageB_enzyme_median_dE": -62.392,
      "base_enzyme_mean_dE": -69.895,
      "stageB_enzyme_mean_dE": -71.256,
      "paired_delta_med_median": -0.105,
      "paired_delta_med_iqr": [
        -3.579,
        1.67
      ],
      "paired_delta_med_boot95_ci": [
        -2.799,
        0.941
      ],
      "paired_delta_med_mean": -1.361,
      "paired_delta_med_mean_boot95_ci": [
        -9.777,
        6.597
      ],
      "stageB_win_rate_by_med": "13/24 (54.2%)",
      "paired_delta_mean_median": -1.046,
      "stageB_win_rate_by_mean": "14/24 (58.3%)"
    },
    "q2_no_severe_outlier": {
      "label": "exclude_med_dE_gt_50_outliers",
      "n_enzymes": 23,
      "base_enzyme_median_dE": -54.456,
      "stageB_enzyme_median_dE": -66.374,
      "base_enzyme_mean_dE": -76.57,
      "stageB_enzyme_mean_dE": -77.872,
      "paired_delta_med_median": -0.07,
      "paired_delta_med_iqr": [
        -3.763,
        1.987
      ],
      "paired_delta_med_boot95_ci": [
        -2.799,
        0.951
      ],
      "paired_delta_med_mean": -1.302,
      "paired_delta_med_mean_boot95_ci": [
        -10.103,
        7.172
      ],
      "stageB_win_rate_by_med": "12/23 (52.2%)",
      "paired_delta_mean_median": -0.479,
      "stageB_win_rate_by_mean": "13/23 (56.5%)"
    }
  },
  "pair_hygiene": {
    "pairs_file": "/data_raid2/yxhuang/qm_audit_20261203/Q3/q3_cleaned_pairs.jsonl",
    "pairs_sha256": "260760a0c56c843b53c70a0aa5f80f7c3c64776c1a5a3a211795a589713a3186",
    "n_raw_clusters": 550,
    "skipped_overlap_with_val_dev_sealed": 0,
    "total_distinct_seq_pairs_considered": 1269,
    "pairs_passed_filter": 332,
    "pass_rate_pct": 26.16,
    "n_unique_enzymes": 70,
    "filter_rule": "winner_dE_opt <= -8.0 AND dE_gain >= 5.0 kcal/mol (Q1 87%-stable margin) AND hinge_margin >= 5.0, cap 6/enzyme"
  },
  "equal_budget_verification": {
    "winner_sft_updates": 168,
    "qm_dpo_updates": 168,
    "ref_weights_sha256": "3635f943c18bc85ab24084bae4784fee27fe68ef122efb89bb90ec75e3a1281a"
  },
  "panel_140_4arm": {
    "v2_2_base": {
      "enzyme": {
        "pkt_med": 65.75,
        "pkt_macro": 63.34,
        "chn_med": 53.03,
        "chn_mean": 52.69,
        "pkt_div_med": 13.14,
        "chn_div_mean": 21.76
      },
      "nonenzyme": {
        "pkt_med": 59.35,
        "pkt_macro": 54.96,
        "chn_med": 48.35,
        "chn_mean": 49.01,
        "pkt_div_med": 13.63,
        "chn_div_mean": 24.59
      }
    },
    "stageB_step800": {
      "enzyme": {
        "pkt_med": 66.77,
        "pkt_macro": 63.86,
        "chn_med": 54.1,
        "chn_mean": 53.97,
        "pkt_div_med": 11.62,
        "chn_div_mean": 16.46
      },
      "nonenzyme": {
        "pkt_med": 58.33,
        "pkt_macro": 54.03,
        "chn_med": 47.52,
        "chn_mean": 49.38,
        "pkt_div_med": 10.08,
        "chn_div_mean": 18.84
      }
    },
    "winner_sft": {
      "enzyme": {
        "pkt_med": 65.98,
        "pkt_macro": 63.81,
        "chn_med": 52.16,
        "chn_mean": 52.0,
        "pkt_div_med": 10.74,
        "chn_div_mean": 17.88
      },
      "nonenzyme": {
        "pkt_med": 60.0,
        "pkt_macro": 53.51,
        "chn_med": 48.01,
        "chn_mean": 48.6,
        "pkt_div_med": 10.21,
        "chn_div_m
... (truncated; see full JSON)
```

## R0 Freeze & 24-Enzyme Handoff — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/R0_handoff/sampling_protocol.json`
```json
{
  "run_id": "R0_handoff_20261203",
  "created_utc": "2026-12-03T08:54:56.142361+00:00",
  "code_reference": "origin/main @ fe0ded4",
  "weights_sha256": {
    "v2_2_base": "3635f943c18bc85ab24084bae4784fee27fe68ef122efb89bb90ec75e3a1281a",
    "stageB_step800": "ddcde3934e4417b0f43bb0bfb9929ef5c7cb46db5e17b56fbc3581dfce7ccd25",
    "stageA_step1600": "c766739563db41c5d04eec069f3e5251a657d2f5035bb794b5b90abf11e7ecce",
    "official_ligandmpnn_encoder": "161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970"
  },
  "architecture": {
    "decoder_layers": 4,
    "use_vcb": true,
    "clean_residual": true,
    "use_edge_update": true,
    "shell_cb_cutoff": 6.5,
    "shell_cos_min": -0.1,
    "decoder_dropout": 0.0
  },
  "stageB_training_protocol": {
    "kind": "enzyarena_grpo_v2",
    "arch": "v2",
    "arch_meta": {
      "arch": "v2",
      "num_decoder_layers": 4,
      "use_vcb": true,
      "use_edge_update": true,
      "clean_residual": true,
      "decoder_dropout": 0.0
    },
    "dataset_v2": "/data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json",
    "init_weights": "/data_raid/lyzhao/enzyarena_grpo_v22_stageA/grpo_last.pt",
    "ref_weights": "/data_raid/lyzhao/enzyarena_grpo_v22_stageA/init_snapshot/v2_last.pt",
    "wt_marginal_cache": "/data_raid/lyzhao/rl_cache/wt_marginals",
    "pool_size": 5665,
    "strata": null,
    "max_release_date": "2025-07-31",
    "max_residues": 768,
    "zero_shot_models": [],
    "mode_b_models": [
      "esm1v=/data_raid/lyzhao/rl_scorers/esm1v_t33_650M_UR90S_1",
      "saprot=/data_raid/lyzhao/rl_scorers/SaProt_650M_AF2"
    ],
    "mode_b_blocks": 4,
    "mode_b_mask_frac": 0.15,
    "steps": 800,
    "group_size": 8,
    "grpo_epochs": 2,
    "grad_accum": 8,
    "lr": 8e-06,
    "cosine_lr": true,
    "kl_beta": 0.1,
    "clip_eps": 0.2,
    "sft_anchor": 0.0,
    "token_adv_weight": 0.55,
    "zs_token_weight": 0.88,
    "stab_token_weight": 0.12,
    "stab_token_cap": 0.2,
    "inside_temp": 0.27,
    "outside_temp": 0.41,
    "v2_rounds": 3,
    "v2_refine_rounds": 1,
    "v2_shell_bonus": 0.0,
    "seed": 2029,
    "smoke": false
  },
  "sampling_protocols": [
    {
      "model_tag": "v2_2_base",
      "weight_path": "/data_raid2/yxhuang/data_mirror/v2_2_formal125k/v2_last.pt",
      "weight_sha256": "3635f943c18bc85ab24084bae4784fee27fe68ef122efb89bb90ec75e3a1281a",
      "decode_protocol_id": "v2_2_4pass_3p1_T0.27_0.41",
      "inside": 0.27,
      "outside": 0.41,
      "rounds": 3,
      "refine_rounds": 1,
      "remask_frac": 0.2,
      "shell_bonus": 0.0,
      "schedule": "linear"
    },
    {
      "model_tag": "stageB_step800",
      "weight_path": "/data_raid2/lyzhao/enzyarena_grpo_v22_stageB_modeb/grpo_last.pt",
      "weight_sha256": "ddcde3934e4417b0f43bb0bfb9929ef5c7cb46db5e17b56fbc3581dfce7ccd25",
      "decode_protocol_id": "stageB_divmatched_4pass_3p1_T0.31_0.54",
      "inside": 0.31,
      "outside": 0.54,
      "rounds": 3,
      "refine_rounds": 1,
      "remask_frac": 0.2,
      "shell_bonus": 0.0,
      "schedule": "linear"
    }
  ],
  "val24_subset_metrics": {
    "v2_2_base": {
      "n_enzymes": 24,
      "n_total_candidates": 144,
      "n_unique_candidates": 144,
      "pocket_recovery_mean": 58.08,
      "pocket_recovery_median": 58.83,
      "chain_recovery_mean": 55.39,
      "pocket_diversity_mean": 13.85,
      "chain_diversity_mean": 18.62
    },
    "stageB_step800": {
      "n_enzymes": 24,
      "n_total_candid
... (truncated; see full JSON)
```

## R1 SaProt Explicit 3Di vs Masked Hash — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/R1_3di/r1_saprot_3di_comparison.json`
```json
{
  "timestamp_utc": "2026-12-03T10:32:03.622914+00:00",
  "elapsed_s": 26.8,
  "n_enzymes": 24,
  "n_candidates_total": 288,
  "three_di_sources": [
    "mini3di:0.2.1"
  ],
  "valid_3di_fraction_min": 1.0,
  "valid_3di_fraction_mean": 1.0,
  "rank_agreement_within_enzyme": {
    "masked_hash_vs_explicit_3di_cond_aa": {
      "mean_spearman": 0.3934,
      "median_spearman": 0.4441,
      "mean_kendall": 0.2891
    },
    "masked_hash_vs_explicit_3di_joint": {
      "mean_spearman": 0.3919,
      "median_spearman": 0.4441
    }
  },
  "mode_summaries": {
    "masked_hash_joint": {
      "provenance_sample": {
        "model_name": "/data_raid2/lyzhao/rl_scorers/SaProt_650M_AF2",
        "is_saprot": true,
        "structure_mode": "masked_hash",
        "token_score_definition": "joint_vocab",
        "three_di_source": "none",
        "three_di_hash": "",
        "residue_map_hash": "70c846ca1bfced6e",
        "valid_3di_fraction": 0.0,
        "mask_blocks": 4,
        "mask_frac": 0.25,
        "seed": 42,
        "mask_token_strategy": "mask_id"
      },
      "all_288_mean": -2.53359,
      "all_288_std": 0.22001,
      "all_288_p05_p50_p95": [
        -2.78015,
        -2.59992,
        -2.02967
      ],
      "paired_delta_mean": 0.04965,
      "paired_delta_median": 0.04761,
      "paired_delta_mean_boot95_ci": [
        0.03743,
        0.06312
      ],
      "stageB_win_rate": "24/24 (100.0%)"
    },
    "explicit_3di_cond_aa": {
      "provenance_sample": {
        "model_name": "/data_raid2/lyzhao/rl_scorers/SaProt_650M_AF2",
        "is_saprot": true,
        "structure_mode": "explicit_3di",
        "token_score_definition": "aa_given_3di",
        "three_di_source": "mini3di:0.2.1",
        "three_di_hash": "24f27c40e38c5bc1",
        "residue_map_hash": "70c846ca1bfced6e",
        "valid_3di_fraction": 1.0,
        "mask_blocks": 4,
        "mask_frac": 0.25,
        "seed": 42,
        "mask_token_strategy": "hash_plus_3di",
        "struct_mask_token_fraction": 1.0
      },
      "all_288_mean": -1.52086,
      "all_288_std": 0.11142,
      "all_288_p05_p50_p95": [
        -1.70791,
        -1.50839,
        -1.33988
      ],
      "paired_delta_mean": 0.02127,
      "paired_delta_median": 0.02052,
      "paired_delta_mean_boot95_ci": [
        0.012,
        0.03057
      ],
      "stageB_win_rate": "19/24 (79.2%)"
    },
    "explicit_3di_joint": {
      "provenance_sample": {
        "model_name": "/data_raid2/lyzhao/rl_scorers/SaProt_650M_AF2",
        "is_saprot": true,
        "structure_mode": "explicit_3di",
        "token_score_definition": "joint_vocab",
        "three_di_source": "mini3di:0.2.1",
        "three_di_hash": "24f27c40e38c5bc1",
        "residue_map_hash": "70c846ca1bfced6e",
        "valid_3di_fraction": 1.0,
        "mask_blocks": 4,
        "mask_frac": 0.25,
        "seed": 42,
        "mask_token_strategy": "hash_plus_3di",
        "struct_mask_token_fraction": 1.0
      },
      "all_288_mean": -1.5284,
      "all_288_std": 0.11178,
      "all_288_p05_p50_p95": [
        -1.71649,
        -1.52225,
        -1.34191
      ],
      "paired_delta_mean": 0.02109,
      "paired_delta_median": 0.02021,
      "paired_delta_mean_boot95_ci": [
        0.01192,
        0.03035
      ],
      "stageB_win_rate": "19/24 (79.2%)"
    }
  },
  "top_5_ranking_discrepancies": [
    {
      "target_id": "2zb4_1",
      "spearman_hash_vs_3di_cond": -0.1469,
      "delta_hash": 0.05033,
      "delta_3di_cond"
... (truncated; see full JSON)
```

## R2 GRPO KL & Temperature Audit — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/R2_audit/r2_grpo_kl_audit_report.json`
```json
{
  "timestamp_utc": "2026-12-03T10:31:36.805155+00:00",
  "unit_tests": {
    "tests_run": 16,
    "failures": 0,
    "errors": 0,
    "was_successful": true
  },
  "scope_statement": "Adopted Route 1 (R2): GRPO policy ratio and k3 KL are evaluated on a single-step masked conditional denoising surrogate (T=1.0 raw logits over random unmasking context), NOT the exact multi-round sampling trajectory density. Both kl_k3 and exact 20-class categorical KL D_KL(pi_theta || pi_ref) are now logged side-by-side.",
  "empirical_8_enzyme_stageB_vs_base": {
    "T=1.0": {
      "n_enzymes": 8,
      "same_weight_max_ratio_err": 0.0,
      "same_weight_max_k3_err": 0.0,
      "mean_kl_k3_stageB_vs_base": 0.016629,
      "mean_kl_categorical_stageB_vs_base": 0.02708,
      "ratio_k3_over_categorical": 0.6141
    },
    "T=0.27": {
      "n_enzymes": 8,
      "same_weight_max_ratio_err": 0.0,
      "same_weight_max_k3_err": 0.0,
      "mean_kl_k3_stageB_vs_base": 0.222335,
      "mean_kl_categorical_stageB_vs_base": 0.067758,
      "ratio_k3_over_categorical": 3.2813
    },
    "T=0.41": {
      "n_enzymes": 8,
      "same_weight_max_ratio_err": 0.0,
      "same_weight_max_k3_err": 0.0,
      "mean_kl_k3_stageB_vs_base": 0.066596,
      "mean_kl_categorical_stageB_vs_base": 0.049378,
      "ratio_k3_over_categorical": 1.3487
    }
  }
}
```

## R3/R4 D05 2x2 Ablation + NonEnzyme + ESMFold — `DONE`
- Path: `/data_raid2/yxhuang/qm_audit_20261203/R3_R4_d05/r3_r4_complete_report.json`
```json
{
  "timestamp_utc": "2026-12-03T13:25:25.035761+00:00",
  "elapsed_s": 5154.2,
  "sealed_59_family_temporal_test_touched": false,
  "saprot_structure_mode_locked": "masked_hash",
  "optimizer_updates_per_arm": 150,
  "arm_timings_s": {
    "armB_legacy_enzgen": 1081.8,
    "armC_modeb_enz": 520.9,
    "armD_modeb_enzgen_D05": 826.3
  },
  "weight_sha256": {
    "v2_2_base": "3635f943c18bc85ab24084bae4784fee27fe68ef122efb89bb90ec75e3a1281a",
    "stageB_step800": "ddcde3934e4417b0f43bb0bfb9929ef5c7cb46db5e17b56fbc3581dfce7ccd25",
    "armA_legacy_enz": "3edfbef40a03afb8dc051c36a04ef4f6931f80a8012a0b27453d0ce8d8909040",
    "armB_legacy_enzgen": "0a5ee648f6ec386768d033ff9de1686a42ad0328cbc87631cbb63d21a26a04cf",
    "armC_modeb_enz": "e52cabf9642b48f0dda55d160c5d0031966b0833eb0bc4f73686696da4b6f705",
    "armD_modeb_enzgen_D05": "2fde90f3deb9c225dd28721217d1154ea727e2a47e957c0291c271ee29c10c69"
  },
  "val128_2x2_summary": {
    "armA_legacy_enz": {
      "fixed_temp": {
        "chain_diversity": {
          "base_mean": 0.2045,
          "rl_mean": 0.19002,
          "delta_mean": -0.01448,
          "base_median": 0.195,
          "rl_median": 0.17969,
          "rl_win_rate": 0.1641
        },
        "pocket_diversity": {
          "base_mean": 0.15564,
          "rl_mean": 0.15468,
          "delta_mean": -0.00095,
          "base_median": 0.15152,
          "rl_median": 0.14936,
          "rl_win_rate": 0.4453
        },
        "chain_recovery": {
          "base_mean": 0.53985,
          "rl_mean": 0.54192,
          "delta_mean": 0.00208,
          "base_median": 0.54149,
          "rl_median": 0.54197,
          "rl_win_rate": 0.5781
        },
        "pocket_recovery": {
          "base_mean": 0.55011,
          "rl_mean": 0.54831,
          "delta_mean": -0.0018,
          "base_median": 0.5603,
          "rl_median": 0.55342,
          "rl_win_rate": 0.375
        },
        "esm1v_per_res": {
          "base_mean": -2.54465,
          "rl_mean": -2.51211,
          "delta_mean": 0.03255,
          "base_median": -2.42007,
          "rl_median": -2.37543,
          "rl_win_rate": 0.7109
        },
        "esm1v_modeb_pll": {
          "base_mean": -1.93052,
          "rl_mean": -1.90496,
          "delta_mean": 0.02556,
          "base_median": -1.91272,
          "rl_median": -1.87916,
          "rl_win_rate": 0.7188
        },
        "saprot_per_res": {
          "base_mean": -2.9057,
          "rl_mean": -2.86897,
          "delta_mean": 0.03673,
          "base_median": -2.84592,
          "rl_median": -2.81543,
          "rl_win_rate": 0.7031
        },
        "saprot_modeb_pll": {
          "base_mean": -2.51081,
          "rl_mean": -2.479,
          "delta_mean": 0.03181,
          "base_median": -2.5526,
          "rl_median": -2.50885,
          "rl_win_rate": 0.8281
        },
        "thermompnn_per_res": {
          "base_mean": -0.10319,
          "rl_mean": -0.09594,
          "delta_mean": 0.00726,
          "base_median": -0.10199,
          "rl_median": -0.09563,
          "rl_win_rate": 0.8359
        },
        "stab_pass_rate": {
          "base_mean": 0.69792,
          "rl_mean": 0.76042,
          "delta_mean": 0.0625,
          "base_median": 1.0,
          "rl_median": 1.0,
          "rl_win_rate": 0.25
        }
      },
      "matched_div_temp": {
        "chain_diversity": {
          "base_mean": 0.2045,
          "rl_mean": 0.23954,
          "delta_mean": 0.03504,
          "base_median":
... (truncated; see full JSON)
```

