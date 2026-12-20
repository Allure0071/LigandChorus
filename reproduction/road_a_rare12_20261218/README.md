# Road A Rare-12 WT refolding gate (2026-12-18)

## Outcome

**All 12 Rare-12 structures fold their wild-type sequence with Protenix-Mini-ISM v0.5.0 at scTM ≥ 0.80.**
Combined with the historical Dev-81 gate (62/81 passed), the new WT-foldable Road A three-dimensional subset is
**RoadA-WT74 = 62 Dev-81 + 12 Rare-12 = 74 of the 93 General-93 structures**. The historical 19 Dev-81 entries with
scTM < 0.80 remain excluded from this WT subset and remain part of General-93.

## Protocol

- Model: `protenix_mini_ism_v0.5.0`; True-Holo WT (native sequence + native ligands), zero MSA, zero templates.
- Exact inherited CLI flags: `-s 101 -e 1 -d bf16 --use_msa false --use_template false --trimul_kernel torch --triatt_kernel torch --use_default_params true`.
- Same `kabsch_align`, all-chain scTM formula, `scTM >= 0.80` gate and pocket/ligand metrics as the historical
  `enzbench_dev_boltz2_wt_audit_20261207/run_protenix_wt_audit.py` (read-only reference; unchanged).
- Historical Dev-81 ran on RTX 5090 (GPU 2); Rare-12 ran on GPU 1 (RTX 4090 D) while GPU 2 was occupied by V4.2 training.
  Model, precision and inference flags are identical; GPU architecture is the only environment difference.
- Run: 2026-12-18 23:29–23:31 Beijing time, elapsed 82.6 s for 12 structures, mean 6.88 s/structure, Protenix exit code 0.
- Panel: `enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_panel.jsonl`,
  references `test_v4_general_93_references.jsonl`; `test_subset == T1-RareSupplement-V4`.
- Native CA is the target chain from `target_chain_label` in `e18_input.npz`; target chain CA length equals `native_sequence` for all 12.
- Results: `road_a_rare12_wt_audit_20261218/protenix_mini_ism_v0.5.0_summary.json` and `preds/<pdb>/seed_101/predictions/`.

## Input preparation for the new panel

The historical script could not directly express all new records: `backbone.pdb` represents peptide ligands as generic `PEP` heavy atoms (not always preserving residue names), two peptide entries have blank/cofactor `lig_sig`, and `lig_sig` on some non-peptides lists stale extra cofactors. The model, score implementation and threshold are unchanged; only the Protenix input composition was restored from the native records.

| PDB | Modality in panel | Protenix ligand entity used | Basis |
|---|---|---|---|
| 1w2l | covalent | `CCD_HEC x1` | Native Y is 43-atom heme C (HEC already contains Fe); no extra Fe ion |
| 8wkd | short_peptide | peptide `ASKDPG` | HETATM topology; clipped 6-aa window inside RCSB chain B `RELASKDPGAVDAKPLVVEI` |
| 8bee | short_peptide | peptide `PVRYARR` | HETATM topology; `lig_sig` listed cofactors 8Q1/NDP, not the selected peptide |
| 4qbb | covalent | `CCD_E69 x1` | Native Y = E69, 43 heavy atoms |
| 4ntd | covalent | `FAD x1` | Native Y = FAD, 53 heavy atoms; stale GSH not added |
| 1cv8 | covalent | `CCD_E64 x1` | Native Y = E64, 25 heavy atoms |
| 1mfg | short_peptide | peptide `EYLGLDVPV` | `lig_sig`; agrees with HETATM topology and RCSB chain B |
| 2pie | short_peptide | peptide `ELKTERY` | RCSB chain B `ELKTERY`; TPO→T follows historical script's AA3 mapping (phosphate omitted as in that mapping) |
| 2w9r | short_peptide | peptide `LVKSKATNLLY` | HETATM topology; identical to RCSB chain B |
| 8bf3 | multi_ligand | `CCD_XYP x2` | Native Y has two XYP rings (C10O9, 19 heavy atoms; xylobiose); no explicit glycosidic bond in JSON |
| 4yzx | multi_ligand | `CCD_ADA x1`, `ION_CA x2` | Native Y has one ADA residue + two Ca; counts from Y/Boltz CCD |
| 3rl4 | multi_ligand | `CCD_5GP x1`, `ION_MN x2` | Native Y = 24-atom 5GP + two Mn; counts from Y/CCD |

The two glycan entries (8bf3/4yzx) and phosphopeptide 2pie are represented at the component-count level rather than explicit glycosidic/phosphoester bonds. Ligand-sensitive metrics (`lig_centroid_err`, `ipTM`, `n_holo_pass`) inherit those approximations; the WT gate itself is the historical target-chain `scTM >= 0.80`.

## Results (all 12 predictions succeeded)

| PDB | Modality | L | scTM ↑ | scRMSD Å ↓ | pktG Å ↓ | pktL Å ↓ | ligC Å ↓ | ipTM | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1w2l | covalent | 97 | 0.9885 | 0.395 | 0.358 | 0.335 | 0.178 | 0.9630 | ✅ |
| 8wkd | short_peptide | 192 | 0.8650 | 2.452 | 2.839 | 2.544 | 4.114 | 0.8446 | ✅ |
| 8bee | short_peptide | 385 | 0.9840 | 0.955 | 0.763 | 0.560 | 21.239 | 0.1749 | ✅ |
| 4qbb | covalent | 159 | 0.9576 | 1.236 | 0.431 | 0.396 | 0.738 | 0.8728 | ✅ |
| 4ntd | covalent | 318 | 0.9594 | 2.579 | 1.033 | 0.621 | 0.876 | 0.9789 | ✅ |
| 1cv8 | covalent | 173 | 0.9443 | 1.725 | 0.627 | 0.496 | 0.486 | 0.8771 | ✅ |
| 1mfg | short_peptide | 95 | 0.9883 | 0.391 | 0.319 | 0.231 | 0.412 | 0.8712 | ✅ |
| 2pie | short_peptide | 132 | 0.9538 | 1.657 | 0.695 | 0.620 | 8.181 | 0.2184 | ✅ |
| 2w9r | short_peptide | 97 | 0.8224 | 1.905 | 1.029 | 0.123 | 8.088 | 0.7620 | ✅ |
| 8bf3 | multi_ligand | 341 | 0.9340 | 2.457 | 0.916 | 0.515 | 10.806 | 0.5085 | ✅ |
| 4yzx | multi_ligand | 198 | 0.9723 | 1.423 | 0.387 | 0.267 | 4.271 | 0.9027 | ✅ |
| 3rl4 | multi_ligand | 275 | 0.9625 | 1.590 | 0.820 | 0.441 | 0.568 | 0.9736 | ✅ |

Mean scTM **0.9443**, median **0.9585**, range **0.8224–0.9885**, passed **12/12**.

## Files

- `run_rare12_wt_audit.py`: minimal fork of the historical WT audit with the new panel paths/target-chain lookup and restored Rare-12 ligand composition.
- `results/protenix_mini_ism_v0.5.0_summary.json`: raw new summary (all 12 per-enzyme metrics + `passed_keys`).
- `results/protenix_inputs.json`: exact model inputs (raw stdout/stderr `run.log` stays in archive `road_a_rare12_wt_audit_20261218/`).
- `results/historical_dev81_protenix_summary.json`: read-only copy of the historical 81-entry WT summary used to recover the original 62 passes.
- `results/road_a_wt74.tsv`: new **RoadA-WT74** subset manifest (`pdb_id, source, wt_scTM, wt_gate`).
- `results/road_a_wt74.json`: counts, historical exclusion list and summary SHA-256 provenance.
- `build_road_a_wt74.py`: regenerates the WT74 manifest from the two summaries and frozen General-93 source labels.

Server predictions (12 mmCIF + 12 confidence JSON, 2.3 MB total) remain in archive `road_a_rare12_wt_audit_20261218/`.
