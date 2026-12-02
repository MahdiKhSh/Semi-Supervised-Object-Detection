# CoRe-SSOD v2 research export and publication tools

This bundle operates on `/data/outputs/CORE_SSOD_V2_FULL_PAPER` and expects the original v2 commit `4f8ce523a0d83fa685534027e009d3e28909b158` in `/data/projects/SSOD-A100-V2`. It does not alter training code, checkpoints, active jobs or training dependencies. CPU and disk/network operations may still compete with training. Only share checkpoints and logs if authorized by your institution and dataset terms. Review the generated inventory and README before making the repository public.

## Server (Ubuntu)

```bash
sudo apt-get install -y gh python3-venv unzip
python3 -m venv /data/venvs/paper_export
/data/venvs/paper_export/bin/python -m pip install -r requirements.txt
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
gh auth status
```

Use an account with push and release permissions to `MahdiKhSh/Semi-Supervised-Object-Detection`; follow GitHub's browser/device authorization, never put a token in a script. Configure Git author locally in the separate publication clone if required (or set `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL` in the invoking shell). No GitHub secret is needed in the bundle.

## Export only (no network writes)

```bash
/data/venvs/paper_export/bin/python export_paper.py \
  --source /data/outputs/CORE_SSOD_V2_FULL_PAPER \
  --code /data/projects/SSOD-A100-V2 \
  --output /data/outputs/core_paper_preview_$(date +%Y%m%d_%H%M%S)
```

## Export and publish

```bash
bash publish.sh all
```

The default publishes light results to `paper/v2-results` first, then archives all existing checkpoint files from completed runs only as content-addressed assets of release `core-ssod-v2-paper-weights`. It prioritizes selected final checkpoints; other files are deferred if uploads fail. `bash publish.sh best` requests selected checkpoints only; `bash publish.sh none` publishes results without requesting uploads. Files larger than 1,800 MiB are split into parts and reassembled by the downloader. No force pushes, no deletion or overwriting release assets. Subsequent snapshots reuse assets by content-addressed name and size; local downloads verify SHA-256. Completed runs are assumed immutable. A fixed release supports at most 1,000 assets; if reached, archive more in another release manually. Existing source checkpoints that were removed by training retention cannot be recovered. Active-run checkpoints are deliberately excluded because they can be replaced while read; rerun after completion. The existing `best.pth` file, if any, is archived but is not assumed to correspond to a particular evaluation. Best for laptop means the highest valid final AP across completed seeds for each method/fraction, paired to `last.pth`; it is not a claim of best intermediate validation checkpoint.

The publisher requires Git credentials and author identity. It stops on a dirty publication clone or non-fast-forward conflict rather than overwriting other changes. If a Git push fails after a commit, inspect `git -C /data/projects/SSOD-V2-PAPER-PUBLISH status` and retry a normal push, then rerun. If interrupted during a weight upload, rerun; results were pushed before weights. Check the manifest for upload failures. Existing asset names include SHA-256, but the server-side skip checks size, not remote cryptographic content; downloader independently verifies full SHA-256. No guarantee of upload availability, permissions or quota is made.

## Laptop (Windows PowerShell)

```powershell
winget install --id GitHub.cli -e
# Reopen PowerShell after installation, if needed.
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
$dir = "$HOME\Desktop\CoRe-SSOD-Paper"
git clone --depth 1 --single-branch --branch paper/v2-results https://github.com/MahdiKhSh/Semi-Supervised-Object-Detection.git $dir
Set-Location $dir
python .\paper_results\tools\weights.py download --manifest .\paper_results\metadata\weights_manifest.json --destination .\best_weights
```

To download only the best CoRe-SSOD final checkpoint per available fraction, add `--core-only`; to restrict to 10%, add `--fraction 10`. To update later run `git pull --ff-only` and the same download command. Verified existing files are skipped. The downloader needs standard Python only and GitHub CLI; no Torch, no matplotlib. Do not use `--all` on a metered connection. Results-only clone does not download GitHub Release assets. If the branch contains other existing LFS pointers from original source, set `GIT_LFS_SKIP_SMUDGE=1` before clone.

## Interpretation

Figures are PNG 300 DPI, PDF and SVG, with CSV sources. Mean/SD uses only complete matched primary seeds. The paper README is an automatically generated English research snapshot, not a manuscript or a claim of publication. Missing class-level, PR, confusion and qualitative results cannot be reconstructed from aggregate AP; if saved by training, eligible artifacts are copied. See `run_file_inventory.csv` for files excluded by the size cap (15 MiB/file, 250 MiB combined) and `warnings.json` for skipped logs. The publication process may take disk/network time depending on checkpoint size. Review split fairness and degraded-regime risk-bound failures before any theoretical claim. Never delete the original server archive based solely on a successful push.
