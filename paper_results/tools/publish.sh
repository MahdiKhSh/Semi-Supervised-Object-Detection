#!/usr/bin/env bash
# Run in a separate publication clone, never edit the training worktree.
set -Eeuo pipefail
TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SSOD_OUTPUT:-/data/outputs/CORE_SSOD_V2_FULL_PAPER}"
CODE="${SSOD_CODE:-/data/projects/SSOD-A100-V2}"
PUB="${SSOD_PUBLISH:-/data/projects/SSOD-V2-PAPER-PUBLISH}"
PY="${PAPER_PYTHON:-/data/venvs/paper_export/bin/python}"
MODE="${1:-all}"
BRANCH=paper/v2-results
REPO=MahdiKhSh/Semi-Supervised-Object-Detection
REMOTE="https://github.com/$REPO.git"
case "$MODE" in all|best|none) ;; *) echo 'Usage: publish.sh [all|best|none]'; exit 2;; esac
[[ -x "$PY" && -d "$SRC/logs" && -d "$CODE" ]] || { echo 'Check source directories and PAPER_PYTHON'; exit 1; }
[[ "$(git -C "$CODE" rev-parse HEAD)" == 4f8ce523a0d83fa685534027e009d3e28909b158 ]] || { echo 'Training checkout is not expected original v2 commit; aborting'; exit 1; }
[[ "$(realpath -m "$PUB")" != "$(realpath "$CODE")" ]] || exit 1
mkdir -p /data/outputs/paper_export_tmp
exec 9>/data/outputs/paper_export_tmp/publish.lock
flock -n 9 || { echo 'Another publication job is active'; exit 1; }
export GIT_TERMINAL_PROMPT=0
export GIT_LFS_SKIP_SMUDGE=1
# Confirm credentials/network before starting; never prompt for a token in a script.
remote_ref=$(git ls-remote "$REMOTE" "refs/heads/$BRANCH")
if [[ ! -d "$PUB/.git" ]]; then
    [[ ! -e "$PUB" ]] || { echo "Publication directory exists but is not a Git clone: $PUB"; exit 1; }
    git clone --no-hardlinks --no-checkout "$CODE" "$PUB"
    git -C "$PUB" remote set-url origin "$REMOTE"
    if [[ -n "$remote_ref" ]]; then
        git -C "$PUB" fetch origin "refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"
        git -C "$PUB" switch -c "$BRANCH" --track "origin/$BRANCH"
    else
        git -C "$PUB" switch -c "$BRANCH" 4f8ce523a0d83fa685534027e009d3e28909b158
    fi
fi
cd "$PUB"
[[ "$(git remote get-url origin)" == "$REMOTE" && "$(git branch --show-current)" == "$BRANCH" ]] || { echo 'Wrong publication repository or branch'; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo 'Publication clone contains local changes; inspect before retrying'; git status --short; exit 1; }
if [[ -n "$remote_ref" ]]; then git fetch origin "refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"; git merge --ff-only "origin/$BRANCH"; fi
# No force push, no reset, no changes to the actual training tree.
git var GIT_AUTHOR_IDENT >/dev/null
STAGE=$(mktemp -d /data/outputs/paper_export_tmp/snapshot.XXXXXXXX)
trap 'echo "Publication staging directory: $STAGE"' EXIT
nice -n 15 "$PY" "$TOOLS/export_paper.py" --source "$SRC" --output "$STAGE/results" --code "$CODE"
mkdir -p "$STAGE/results/tools"
cp "$TOOLS"/{export_paper.py,weights.py,publish.sh,README_SETUP.md,requirements.txt} "$STAGE/results/tools/"
# Keep prior upload manifest if the new export is interrupted before weight upload.
if [[ -f paper_results/metadata/weights_manifest.json ]]; then cp paper_results/metadata/weights_manifest.json "$STAGE/results/metadata/previous_weights_manifest.json"; fi
if [[ -f README.md && ! -e README.original-v2.md ]]; then cp README.md README.original-v2.md; fi
# Preserve the previous tree as a local backup until the new snapshot is staged.
if [[ -d paper_results ]]; then mv paper_results "$STAGE/previous_results"; fi
mv "$STAGE/results" paper_results
# Complete root README, with working relative figure links.
{ echo 'Research archive branch. Original source README: [README.original-v2.md](README.original-v2.md). Paths in the report are relative to [paper_results/](paper_results/).'; echo; sed -E 's#\]\((figures|tables|metadata|logs|run_artifacts)/#](paper_results/\1/#g' paper_results/README.md; } > README.md
# Protect ordinary Git from oversized files and weight files.
if find paper_results -type f \( -size +90M -o -iname '*.pth' -o -iname '*.pt' -o -iname '*.ckpt' -o -iname '*.safetensors' -o -iname '*.bin' \) | grep -q .; then echo 'Unexpected weight or large file in Git tree; aborting'; exit 1; fi
git add -f -- paper_results README.md
[[ ! -f README.original-v2.md ]] || git add -- README.original-v2.md
if ! git diff --cached --quiet; then git commit -m "Paper snapshot $(date -u +%Y-%m-%dT%H:%M:%SZ)"; fi
git push -u origin "$BRANCH"
# Results have already reached Git before any multi-GB transfer.
WEIGHT_STATUS=0
nice -n 15 "$PY" "$TOOLS/weights.py" upload --source "$SRC" --snapshot "$PUB/paper_results" --repo "$REPO" --branch "$BRANCH" --mode "$MODE" --temp-dir /data/outputs/paper_export_tmp || WEIGHT_STATUS=$?
if [[ -f paper_results/metadata/weights_manifest.json ]]; then
    git add -f -- paper_results/metadata/weights_manifest.json
    if ! git diff --cached --quiet; then git commit -m "Record checkpoint archive status $(date -u +%Y-%m-%dT%H:%M:%SZ)"; fi
    git push origin "$BRANCH"
fi
# Only delete the temporary prior publication snapshot after successful pushes; source unaffected.
rm -rf -- "$STAGE/previous_results"
echo "Results: https://github.com/$REPO/tree/$BRANCH/paper_results"
echo "Weights: https://github.com/$REPO/releases/tag/core-ssod-v2-paper-weights"
if (( WEIGHT_STATUS != 0 )); then echo 'RESULTS PUSHED; weights incomplete. Inspect manifest, then rerun with best or all.'; exit "$WEIGHT_STATUS"; fi
echo 'Publication completed.'
