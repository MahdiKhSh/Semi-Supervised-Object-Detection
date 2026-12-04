# Download checkpoints and inspect the archive

The repository is delivered on the default branch. Install Python 3 and [GitHub CLI](https://cli.github.com/), and authenticate with `gh auth login` if required.

From the repository root:

```bash
python paper_results/tools/weights.py download --manifest paper_results/metadata/weights_manifest.json --destination best_weights --core-only --fraction 10
```

This downloads the best completed CoRe-SSOD endpoint (seed 123). For best endpoints for all comparison methods use `--fraction 10` without `--core-only`. To download every archived 10% checkpoint use `--all --fraction 10`. The downloader verifies SHA-256 and file size. Keep the original manifest and release tag unchanged. Weights are not part of a standard clone.

The [release](https://github.com/MahdiKhSh/Semi-Supervised-Object-Detection/releases/tag/core-ssod-v2-paper-weights) contains 57 files, including the completed 5% warmup. Only the three completed 10% seeds are used for primary results.

`export_paper.py` and `publish.sh` are archived original research export utilities. They contain original server paths and branch names. Do not run the publisher for routine use: the final archive has already been published, and the historical publication workflow is not a training or evaluation entry point.
