[![LigandChorus](assets/ligandchorus-header.svg)](https://allure0071.github.io/LigandChorus/?lang=en)

<div align="center">

**English** · [简体中文](README_CN.md)

**[Project page](https://allure0071.github.io/LigandChorus/?lang=en)** · [Model card](MODEL_CARD.md) · [Results](RESULTS.md) · [Roadmap](ROADMAP.md) · [Docs](docs/README.md)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3068ba) ![PyTorch 2.5.1+](https://img.shields.io/badge/PyTorch-2.5.1%2B-b74629) [![Package 3.0.0](https://img.shields.io/badge/Package-3.0.0-13795e)](pyproject.toml)

[![Publication checks](https://github.com/Allure0071/LigandChorus/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/Allure0071/LigandChorus/actions/workflows/checks.yml) · [Contributing](CONTRIBUTING.md)

</div>

**LigandChorus** proposes amino acid sequences for a fixed protein backbone using the 3D positions of ligands in the pocket. Its parallel decoder predicts multiple residues at once.

| Paper showcase | Current research | Dataset | Package |
| --- | --- | --- | --- |
| [V3-M5](#v3-m5) | [V4.2 Base](#current) · Results pending | [V4.1](reproduction/dataset_v4_1/README.md) · Frozen | [3.0.0](pyproject.toml) |

**Latest release**　[V3-M5 code and documentation](https://github.com/Allure0071/LigandChorus/releases/tag/v3-m5-snapshot-20261218) · [`df13050`](https://github.com/Allure0071/LigandChorus/commit/df13050fae6652a92cb7991af4dd7dd9695911b6)

**2026-12-18**　[RoadA-WT74](RESULTS.md#wt74) wild-type checks are complete. Model scores are pending.

<a id="current"></a>
<a id="v42-base"></a>

## V4.2 Base

V4.2 Base retains the V4.1 Base architecture and training strategy on the [split frozen on 2026-12-18](reproduction/dataset_v4_1/README.md#splits).

- **Training · 100,122** records from 62,166 general and 37,956 enzyme structures.
- **Validation · 343** records from seen (186) and novel (157) families.
- **Primary evaluation · 158** records across General-93 and the sealed Blind-65 panel.

Clean-64 and the non-enzyme panel are reported separately. [Dataset coverage and overlap](reproduction/dataset_v4_1/README.md#panels) · [Model names and checkpoints](docs/MODEL_VERSIONS.md)

<a id="v3-m5"></a>

## V3-M5

V3-M5 combines a frozen LigandMPNN encoder with a parallel decoder and a local adapter. Its M5 post-training uses evolutionary and quantum chemistry signals.

![V3-M5 neural topology, gated residual, inference and training stages](assets/v3-overview-en.svg)

[Full-size figure](assets/v3-overview-en.svg) · [中文图](assets/v3-overview-zh.svg) · [Page 5 original](https://github.com/Allure0071/LigandChorus/blob/298316b64d2b88ba672fe5ce69c25e47b63761d6/docs/figures/fig_arch_topology_en.svg) · [Engineering guide](ARCHITECTURE.md)

### Historical benchmark

**EnzBench-Dev** · `v3_m5_warm_8p2`. Compared with LigandMPNN AR, V3-M5 localized ligands within 3 Å more often (+3.22 percentage points). Its HoloPass rate was 1.62 points lower.

[![V3-M5 vs AR on the historical panel](assets/enzbench-dev-v3-m5-en.svg)](RESULTS.md)

<details>
<summary>View values and sample sizes</summary>

| Metric | Sample | LigandMPNN (AR) | V3-M5 |
| --- | --- | ---: | ---: |
| Total inference time ↓ | 141 structures × 10 sequences | 149.3 s | 38.9 s |
| Mean pocket recovery ↑ | 81 enzymes | 56.48% | 56.90% |
| Median pocket recovery ↑ | 81 enzymes | 58.33% | 57.14% |
| Ligand placement (ligC ≤ 3 Å) ↑ | 62 enzymes, 124 predictions | 57.26% | 60.48% |
| HoloPass ↑ | 62 enzymes, 124 predictions | 62.10% | 60.48% |

</details>

[Full-size figure](assets/enzbench-dev-v3-m5-en.svg) · [中文结果图](assets/enzbench-dev-v3-m5-zh.svg) · [Full comparison](RESULTS.md)

[Ten-model comparison](reproduction/enzbench_dev/README.md#dev-comparison) · [M5 report](reproduction/2026-12-06/README.md) · [Evaluation protocol (Eval v4.0)](docs/EVALUATION_PROTOCOL.md)

<a id="docs"></a>

## Documentation and archives

| Topic | Resources |
| --- | --- |
| Access and support | [Availability](AVAILABILITY.md) · [Version and dataset map](assets/version-panels.svg) · [Security](SECURITY.md) |
| Engineering | [Architecture](ARCHITECTURE.md) · [Presets](configs/decoding_presets.json) |
| Provenance | [Version history](CHANGELOG.md) · [GitHub Releases](https://github.com/Allure0071/LigandChorus/releases) · [Project page source](https://github.com/Allure0071/LigandChorus/tree/showcase/paper-homepage-r2/docs) |
| Historical records | [Archive index](reproduction/README.md) · [EnzBench-Dev](reproduction/enzbench_dev/README.md) · [Legacy tables and input formats](https://github.com/Allure0071/LigandChorus/blob/0a135bd95264861c7ccb3391d7e3693eb37e8e5a/README.md) |

[Example requirements](AVAILABILITY.md) · The V3-M5 release includes source and documentation only. The example requires separate weights.

<details>
<summary>V3-M5 example</summary>

Inputs are `structure.npz` and `v3_stage2_m5_last.pt`.

```sh
python -m pip install -e ".[dev]"
python -m ligandchorus.infer \
  --input structure.npz --weights v3_stage2_m5_last.pt \
  --preset v3_m5_warm_8p2 --samples 10 \
  --output samples.npy --fasta samples.fasta
```

</details>
