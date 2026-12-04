# Reproducibility

This delivery uses the exact training-source implementation at commit `4f8ce523a0d83fa685534027e009d3e28909b158`. The original source directories, configurations and test files are preserved. The report contains the completed 10% protocol; 5% warmup and partial-run records are exploratory only.

## Environment

The reported experiments ran on Ubuntu 22.04, NVIDIA A100-SXM4-80GB, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128 and BF16. Install a compatible CUDA-enabled PyTorch and torchvision pair using the official PyTorch installation instructions, then from the repository root:

```bash
python -m pip install -e '.[native,dev]'
python -m pip check
python -m pytest -q
```

The packaging commands are setup guidance, not a new validation of the delivered environment. For a small synthetic CPU smoke test (not a research result), run `python scripts/run_suite.py --preset smoke --device cpu --max-side 128 --warmup-steps 1 --train-steps 1 --output work_dirs/delivery_smoke`.

## Dataset

Download BDD100K images and the legacy 2018 image labels. The training run used COCO-format converted labels, 70,000 training images and 10,000 validation images, with 10 detection classes. Use `python scripts/prepare_bdd100k.py --help` to inspect the conversion and split options. Match the recorded split manifests in [metadata/splits](../paper_results/metadata/splits/).

## Recorded protocol

| Setting | Value |
|---|---|
| Nominal labeled fraction | 10% |
| Seeds | 42, 123, 2026 |
| Detector | TorchVision Faster R-CNN ResNet-50 FPN v2 |
| Warmup / main steps | 3,000 / 12,000 |
| Microbatch / accumulation | 16 / 2 |
| Maximum input side | 800 |
| Learning rate | 0.01 |
| Precision | BF16 |
| EMA | 0.9985 |
| Unsupervised ramp | 1,000 steps |
| Pseudo threshold | 0.7 |
| Evaluation | 6,000 and 12,000 steps; full validation |
| CoRe calibration interval | 500 steps |

The actual server launcher and command plan are archived as [run_v2_paper.py](../paper_results/metadata/run_v2_paper.py) and [experiment_plan.json](../paper_results/metadata/experiment_plan.json). They contain original server-specific paths and the original larger experiment schedule. Do not run the archived launcher unchanged: it checks the original commit and also schedules 5% experiments. Use the source CLI help and recorded commands to reproduce the 10% runs with your own paths. The original CLI and configuration code is retained for source completeness. Old root-level training shortcuts have been removed to prevent accidental execution of the unfinished 5% matrix.

## Checkpoints and evaluation

See the [checkpoint guide](../paper_results/tools/README_SETUP.md). For an evaluation-only run inspect the native trainer CLI using `python -m ssod_research.native_training --help` and the archived evaluation commands and data paths. Do not use a training launcher just to test a checkpoint.

The published checkpoint archive is an immutable research record. The original script names, paths, hashes and release tag remain unchanged intentionally. No new training or GPU evaluation was run during delivery cleanup.
