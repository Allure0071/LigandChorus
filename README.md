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

**Research updates · 2026-12-18**　[RoadA-WT74](RESULTS.md#wt74) has wild-type coverage results. Model scores are pending. The [V4.1 split](reproduction/dataset_v4_1/README.md#splits) is frozen for V4.2 Base.

<a id="current"></a>
<a id="v42-base"></a>

## V4.2 Base

V4.2 Base retains the V4.1 Base architecture and training strategy for a new run on **dataset V4.1**, frozen on 2026-12-18. The older V4.1 Base and V4.1-M5 checkpoints predate this split.

- **Training · 100,122** records from 62,166 general and 37,956 enzyme structures.
- **Validation · 343** records from seen (186) and novel (157) families.
- **Primary evaluation · 158** records across General-93 and the sealed Blind-65 panel.

Clean-64 and the non-enzyme panel are reported separately. [Dataset coverage and overlap](reproduction/dataset_v4_1/README.md#panels) · [Model names and checkpoints](docs/MODEL_VERSIONS.md)

<a id="v3-m5"></a>

## V3-M5

V3-M5 combines a frozen LigandMPNN encoder with a parallel decoder and a local adapter. Its M5 post-training uses evolutionary and quantum chemistry signals.

### V3-M5 architecture

![V3-M5 neural topology, gated residual, inference and training stages](assets/v3-overview-en.svg)

[Full-size figure](assets/v3-overview-en.svg) · [中文图](assets/v3-overview-zh.svg) · [Page 5 original](https://github.com/Allure0071/LigandChorus/blob/298316b64d2b88ba672fe5ce69c25e47b63761d6/docs/figures/fig_arch_topology_en.svg) · [Engineering guide](ARCHITECTURE.md)

### Historical benchmark

**EnzBench-Dev** (retired) · `v3_m5_warm_8p2`. Compared with AR, ligand placement rose 3.22 percentage points and HoloPass fell 1.62 points.

[![V3-M5 vs AR on the historical panel](assets/dev-comparison.svg)](RESULTS.md)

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

The **3.84×** timing ratio on an RTX 5090 includes a precision difference (AR FP32, V3-M5 BF16). These computational results establish neither experimental activity nor V4.2 performance.

[Ten-model comparison](reproduction/enzbench_dev/README.md#dev-comparison) · [M5 report](reproduction/2026-12-06/README.md) · [Historical evaluation protocol](docs/EVALUATION_PROTOCOL.md)

<a id="docs"></a>

## Documentation and archives

| Topic | Resources |
| --- | --- |
| Access and support | [Availability](AVAILABILITY.md) · [Version and dataset map](assets/version-panels.svg) · [Security](SECURITY.md) |
| Engineering | [Architecture](ARCHITECTURE.md) · [Presets](configs/decoding_presets.json) |
| Provenance | [Version history](CHANGELOG.md) · [GitHub Releases](https://github.com/Allure0071/LigandChorus/releases) · [Project page source](https://github.com/Allure0071/LigandChorus/tree/showcase/paper-homepage-r2/docs) |
| Historical records | [Archive index](reproduction/README.md) · [EnzBench-Dev](reproduction/enzbench_dev/README.md) · [Legacy tables and input formats](https://github.com/Allure0071/LigandChorus/blob/0a135bd95264861c7ccb3391d7e3693eb37e8e5a/README.md) |

**Example prerequisites**　Current GitHub Releases do not include the V3-M5 checkpoint. [Check availability](AVAILABILITY.md)

<details>
<summary>V3-M5 example and prerequisites</summary>

The example runs from the repository root and requires a separate structure file `structure.npz` and V3-M5 checkpoint `v3_stage2_m5_last.pt`.

```sh
python -m pip install -e ".[dev]"
python -m ligandchorus.infer \
  --input structure.npz --weights v3_stage2_m5_last.pt \
  --preset v3_m5_warm_8p2 --samples 10 \
  --output samples.npy --fasta samples.fasta
```

</details>
