import os
import sys
import csv
import json
import shlex
import fcntl
import subprocess
from pathlib import Path

REPO = Path("/data/projects/SSOD-A100-V2")
OUT = Path("/data/outputs/CORE_SSOD_V2_FULL_PAPER")
PYTHON = "/data/venvs/ssod/bin/python"

OUT.mkdir(parents=True, exist_ok=True)
LOGS = OUT / "logs"
LOGS.mkdir(exist_ok=True)

lock = open(OUT / "training.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

os.chdir(REPO)

os.environ.update({
    "PYTHONPATH": str(REPO),
    "CUDA_VISIBLE_DEVICES": "0",
    "PYTHONUNBUFFERED": "1",
    "TORCH_HOME": "/data/cache/torch",
    "HF_HOME": "/data/cache/huggingface",
    "PIP_CACHE_DIR": "/data/cache/pip",
})

commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True
).strip()

assert commit.startswith("4f8ce52"), commit

# Prevent concurrent SSOD training.
processes = subprocess.check_output(
    ["ps", "-eo", "pid=,args="], text=True
)

for line in processes.splitlines():
    if (
        "-m ssod_research.native_training" in line
        or "python -u scripts/run_suite.py" in line
    ):
        raise SystemExit(
            "Another SSOD training is active:\n" + line
        )

print("COMMIT:", commit, flush=True)
print("OUTPUT:", OUT, flush=True)

# Generate official paper experiment plan.
plan_path = OUT / "experiment_plan.json"

if not plan_path.exists():
    cmd = [
        PYTHON, "scripts/run_suite.py",
        "--preset", "q1_paper",
        "--device", "cuda",
        "--amp", "bf16",
        "--batch-size", "16",
        "--grad-accum-steps", "2",
        "--max-side", "800",
        "--lr", "0.01",
        "--warmup-steps", "3000",
        "--train-steps", "12000",
        "--train-labels",
        "/data/datasets/BDD100K/legacy_2018_converted/labels_train.json",
        "--val-labels",
        "/data/datasets/BDD100K/legacy_2018_converted/labels_val.json",
        "--train-images",
        "/data/datasets/BDD100K/100k/train",
        "--val-images",
        "/data/datasets/BDD100K/100k/val",
        "--output", str(OUT),
        "--resume",
        "--dry-run",
    ]

    subprocess.run(cmd, check=True)

if not plan_path.exists():
    raise SystemExit(
        "Dry-run did not create experiment_plan.json. "
        "No training was started."
    )

plan = json.loads(plan_path.read_text())

def walk(obj):
    if isinstance(obj, dict):
        if "command" in obj:
            cmd = obj["command"]
            if isinstance(cmd, str):
                cmd = shlex.split(cmd)
            if isinstance(cmd, list):
                yield list(map(str, cmd))
        for val in obj.values():
            yield from walk(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from walk(val)

commands = list(walk(plan))

def get_arg(cmd, key):
    if key in cmd:
        return cmd[cmd.index(key) + 1]
    return None

def set_arg(cmd, key, value):
    if key in cmd:
        cmd[cmd.index(key) + 1] = str(value)
    else:
        cmd.extend([key, str(value)])

METHODS = [
    "warmup",
    "core_ssod",
    "supervised",
    "mean_teacher",
    "soft_teacher",
    "consistent_teacher",
]

GROUPS = [
    "10pct_s42",
    "10pct_s123",
    "10pct_s2026",
    "05pct_s42",
    "05pct_s123",
    "05pct_s2026",
]

jobs = {}

for cmd in commands:
    if "ssod_research.native_training" not in cmd:
        continue

    output = get_arg(cmd, "--output")

    if not output:
        continue

    dest = Path(output)

    if dest.name not in METHODS:
        continue

    group = dest.parent.name

    if group not in GROUPS:
        continue

    if not dest.resolve().is_relative_to(OUT.resolve()):
        raise SystemExit(f"Unexpected output: {dest}")

    jobs[(group, dest.name)] = list(cmd)

# Validate all jobs before expensive training.
prepare_jobs = {}

for group in GROUPS:
    for method in METHODS:
        if (group, method) not in jobs:
            raise SystemExit(
                f"Missing planned job: {group}/{method}"
            )

    root = Path(
        get_arg(jobs[(group, "warmup")], "--data-root")
    )

    if not root.resolve().is_relative_to(OUT.resolve()):
        raise SystemExit(f"Unexpected split path: {root}")

    for cmd in commands:
        if "ssod_research.native_training" in cmd:
            continue

        if str(root) in cmd and (
            any("prepare" in x.lower() for x in cmd)
            or "--train-labels" in cmd
        ):
            prepare_jobs[group] = list(cmd)
            break

    ready = all(
        (root / name).is_file()
        for name in [
            "labeled.json",
            "unlabeled.json",
            "val.json",
        ]
    )

    if not ready and group not in prepare_jobs:
        raise SystemExit(
            f"Cannot locate prepare command for {group}"
        )

def run_command(cmd, logfile):
    print("COMMAND:", shlex.join(cmd), flush=True)

    with logfile.open("a") as log:
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)

            if proc.wait() != 0:
                raise RuntimeError(
                    f"Stage failed: {logfile}"
                )

def read_final_eval(logfile, steps):
    if not logfile.exists():
        return None

    result = None

    for line in logfile.read_text(
        errors="replace"
    ).splitlines():
        if line.startswith("EVAL "):
            item = json.loads(line[5:])

            if (
                item.get("step") == steps
                and item.get("images") == 10000
                and item.get("complete") is True
                and item.get("partial_validation") is False
            ):
                result = item

    return result

def export_results():
    records = []

    for group in GROUPS:
        for method in METHODS:
            folder = OUT / "runs" / group / method

            if not (folder / "paper_complete.json").exists():
                continue

            path = LOGS / f"{group}_{method}.log"
            steps = 3000 if method == "warmup" else 12000
            result = read_final_eval(path, steps)

            if result:
                records.append({
                    "experiment": f"{group}/{method}",
                    "method": method,
                    **result,
                })

    if not records:
        return

    fields = [
        "experiment", "method", "step",
        "AP", "AP50", "AP75",
        "AP_small", "AP_medium", "AP_large",
        "images", "partial_validation",
        "seconds", "complete", "eval_key",
    ]

    with (OUT / "results_paper.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)

for group in GROUPS:

    print("\n========== SPLIT:", group, "==========",
          flush=True)

    root = Path(
        get_arg(jobs[(group, "warmup")], "--data-root")
    )

    if not all(
        (root / name).is_file()
        for name in [
            "labeled.json",
            "unlabeled.json",
            "val.json",
        ]
    ):
        run_command(
            prepare_jobs[group],
            LOGS / f"{group}_prepare.log",
        )

    for method in METHODS:

        cmd = list(jobs[(group, method)])
        cmd[0] = PYTHON

        dest = Path(get_arg(cmd, "--output"))
        steps = 3000 if method == "warmup" else 12000

        set_arg(cmd, "--steps", steps)
        set_arg(cmd, "--eval-max-images", 0)
        set_arg(
            cmd, "--eval-every",
            3000 if method == "warmup" else 6000
        )
        set_arg(cmd, "--save-every", 500)

        if "--no-resume" in cmd:
            cmd.remove("--no-resume")

        if "--resume" not in cmd:
            cmd.append("--resume")

        logfile = LOGS / f"{group}_{method}.log"
        marker = dest / "paper_complete.json"

        if (
            marker.exists()
            and (dest / "last.pth").exists()
            and read_final_eval(logfile, steps)
        ):
            print(
                f"SKIP COMPLETED: {group}/{method}",
                flush=True
            )
            continue

        print(f"\nSTART: {group}/{method}", flush=True)

        run_command(cmd, logfile)

        result = read_final_eval(logfile, steps)

        if result is None:
            raise RuntimeError(
                f"Missing full validation: {group}/{method}"
            )

        if not (dest / "last.pth").exists():
            raise RuntimeError(
                f"Missing checkpoint: {dest}"
            )

        marker.write_text(json.dumps(result, indent=2))

        export_results()

        print(f"COMPLETE: {group}/{method}", flush=True)

export_results()

print("\nALL PAPER MAIN EXPERIMENTS COMPLETED",
      flush=True)
