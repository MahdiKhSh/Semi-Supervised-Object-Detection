# CoRe-SSOD

**Conformal-inspired Risk Control for Semi-Supervised Road Object Detection**

Research implementation and experimental artifacts for 2D road-object detection on BDD100K. This is the selected, evaluated implementation; the repository contains the exact training source, comparison methods, reproducibility records, and downloadable checkpoints.

## Results

BDD100K legacy 2018 annotations, 10% nominal labeled training data, three seeds (42, 123, 2026), 10,000 validation images. All values below are percentages, averaged across three seeds (AP also includes sample standard deviation), measured at the final 12,000-step endpoint.

| Method | AP (50:95) | AP50 | AP75 | AP-S | AP-M | AP-L |
|---|---:|---:|---:|---:|---:|---:|
| Supervised | 16.736 ± 0.249 | 36.660 | 13.096 | 5.361 | 19.059 | 35.899 |
| Mean Teacher | 18.225 ± 0.166 | 38.718 | 14.695 | 5.842 | 21.048 | 38.340 |
| Soft Teacher | 17.912 ± 0.170 | 38.401 | 14.358 | 5.688 | 20.744 | 37.898 |
| Consistent Teacher | 18.849 ± 0.171 | **39.835** | 15.103 | 6.046 | 21.488 | 39.223 |
| **OURS (CoRe-SSOD)** | **19.022 ± 0.374** | 39.833 | **15.531** | **6.348** | **21.860** | **39.483** |

The proposed method improves mean AP by 2.286 percentage points over the supervised baseline and 0.173 points over Consistent Teacher in this implementation. It has the highest mean AP, not the highest AP for every seed or metric. These are controlled internal comparisons, not official external reproductions or a claim of global SOTA or statistical significance. The 5% study was stopped and is excluded from the primary comparison.

## Download and setup

```bash
git clone --depth 1 https://github.com/MahdiKhSh/Semi-Supervised-Object-Detection.git
cd Semi-Supervised-Object-Detection
```

- [Reproducibility and environment](docs/REPRODUCIBILITY.md)
- [Results, tables, figures and logs](paper_results/)
- [Checkpoint release](https://github.com/MahdiKhSh/Semi-Supervised-Object-Detection/releases/tag/core-ssod-v2-paper-weights)
- [Checkpoint manifest with SHA-256 checksums](paper_results/metadata/weights_manifest.json)

With Python and GitHub CLI installed, download the best final CoRe-SSOD checkpoint (seed 123, AP 19.439) without training:

```bash
python paper_results/tools/weights.py download --manifest paper_results/metadata/weights_manifest.json --destination best_weights --core-only --fraction 10
```

The downloader verifies file size and SHA-256. Download all completed 10% checkpoints with `--all --fraction 10` instead of `--core-only --fraction 10`. The release contains 57 archived files (24.17 GiB), including the exploratory 5% warmup. A normal Git clone does not download release assets.

## Repository layout

| Path | Contents |
|---|---|
| `ssod_research/` | Native training, risk control, pseudo-labeling, detection and baseline implementations |
| `scripts/` | Dataset conversion, training, evaluation and analysis |
| `configs/` | Optional MMDetection configurations |
| `tests/` | Unit and integration tests |
| `docs/` | Documentation and reproducibility notes |
| `paper_results/` | Frozen experimental evidence, logs, figures, tables and checkpoint tools |

The method uses photometric degradation cues, cross-view RoI probing, scale-aware localization consistency, conformal-inspired risk control and three-zone pseudo-label supervision. See the code and [protocol](docs/Q1_PAPER_PROTOCOL.md) for implementation details. Original baseline and shared utility code is retained for reproducibility. Obsolete pilot and full-matrix launchers have been removed from the delivery root. See the reproducibility guide before launching any experiment.

## Dataset and limitations

Obtain BDD100K from its [official website](https://www.bdd100k.com/) under its original terms. Images and original dataset annotations are not redistributed here. Results use legacy 2018 annotations converted to COCO format, not the revised 2020 annotations. Split and training records are included. Conformal risk-bound violations in degraded conditions are retained in the logs; no universal risk guarantee is claimed. Independent reproduction, comparison to external work and novelty assessment remain necessary.

**Training source:** `4f8ce523a0d83fa685534027e009d3e28909b158`. Historical identifiers in configuration, scripts and release URLs are retained to preserve checkpoint compatibility and provenance.
