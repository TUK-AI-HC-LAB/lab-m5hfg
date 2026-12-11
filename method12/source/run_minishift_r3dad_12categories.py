"""Run the public R3D-AD trainer on every MiniShift category, sequentially.

The adapter only supplies MiniShift points/masks and compatibility guards.
Checkpoints/logs stay outside Git; compact metrics go to source/results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = Path("/home/test/data/MiniShift")
ORIGINAL_ROOT = HERE / "results/minishift_r3dad_12categories_20261210"
ORIGINAL_LOG_ROOT = Path("/home/test/r3d-minishift-12categories-20261210")
RUNNER = HERE / "run_minishift_r3dad_adapter.sh"
METRIC = re.compile(
    r"\[Val\] Iter 40000 \| ROC_i_(cdist|nn) ([0-9.]+) \| ROC_p_\1 ([0-9.]+) "
    r"\| AP_i_\1 ([0-9.]+) \| AP_p_\1 ([0-9.]+)"
)


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--center", action="store_true",
                        help="Center each full-resolution cloud before 8k sampling and shape-unit scaling")
    args = parser.parse_args()
    root = (HERE / "results/minishift_r3dad_centered_12categories_20261211") if args.center else ORIGINAL_ROOT
    log_root = Path("/home/test/r3d-minishift-centered-12categories-20261211") if args.center else ORIGINAL_LOG_ROOT
    categories = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    assert len(categories) == 12, categories
    if args.center:
        # The formerly failing category goes first, so a remaining problem is
        # detected before spending time on the other eleven categories.
        categories = ["toothbrush"] + [c for c in categories if c != "toothbrush"]
    if root.exists() and not args.resume:
        raise RuntimeError(f"Existing result folder preserved: {root}; use --resume")
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "protocol.json").exists():
        save(root / "protocol.json", dict(
            method="R3D-AD public-code MiniShift port", categories=categories,
            points=8192, sampling="seeded uniform random", seed=42,
            full_cloud_centering=args.center,
            normal_augmentations=2048, iterations=40000, validation_frequency=40000,
            train_batch_size=2, scale_mode="shape_unit",
            caveat="This does not establish exact Simple3D Table 2 R3D-AD protocol equivalence",
            upstream="https://github.com/zhouzheyuan/r3d-ad/tree/7b1d989f9f8ce55b67bb9aecf4eefd8c221c3fa7",
            adapter_sha256=hashlib.sha256((HERE / "run_minishift_r3dad_adapter.py").read_bytes()).hexdigest()))
    done = []
    for index, category in enumerate(categories, 1):
        result = root / category / "summary.json"
        if result.exists():
            done.append(json.loads(result.read_text(encoding="utf-8")))
            continue
        state = dict(status="running", job=index, total=len(categories),
                     category=category, completed=len(done), updated=time.time())
        save(root / "progress.json", state)
        log_root.mkdir(parents=True, exist_ok=True)
        command = ["bash", str(RUNNER), "--dataset", "MiniShiftAD", "--dataset_path", str(DATA),
                   "--category", category, "--num_points", "8192", "--num_aug", "2048",
                   "--train_batch_size", "2", "--val_batch_size", "1", "--scale_mode", "shape_unit",
                   "--max_iters", "40000", "--val_freq", "40000", "--logging", "True",
                   "--log_root", str(log_root), "--seed", "42"]
        stdout_path = log_root / f"{category}.stdout.log"
        start = time.perf_counter()
        env = os.environ.copy()
        if args.center:
            env["MINISHIFT_R3D_CENTER"] = "1"
        with stdout_path.open("w", encoding="utf-8") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                  cwd="/mnt/c/Users/test/Desktop/Codex/Project/r3d-ad", env=env)
        elapsed = time.perf_counter() - start
        if proc.returncode:
            save(root / "progress.json", {**state, "status": "failed",
                                          "exit_code": proc.returncode, "log": str(stdout_path)})
            raise RuntimeError(f"R3D-AD {category} failed: {stdout_path}")
        log_dirs = sorted((p for p in log_root.glob(f"{category}_*") if p.is_dir()),
                          key=lambda p: p.stat().st_mtime)
        if not log_dirs:
            raise FileNotFoundError(f"R3D-AD log directory missing: {category}")
        log_text = (log_dirs[-1] / "log.txt").read_text(encoding="utf-8")
        metrics = {}
        for variant, roc_i, roc_p, ap_i, ap_p in METRIC.findall(log_text):
            metrics[variant] = dict(image_auroc=float(roc_i), point_auroc=float(roc_p),
                                    image_aupr=float(ap_i), point_aupr=float(ap_p))
        if set(metrics) != {"cdist", "nn"}:
            raise RuntimeError(f"Final 40k metrics missing for {category}: {log_dirs[-1]}")
        row = dict(category=category, wall_s=elapsed, metrics=metrics,
                   checkpoint_dir=str(log_dirs[-1]), stdout_log=str(stdout_path))
        save(result, row)
        done.append(row)
        save(root / "completed.json", done)
        print(f"{index}/{len(categories)} {category} complete", flush=True)
    save(root / "progress.json", dict(status="complete", completed=len(done), total=len(categories)))


if __name__ == "__main__":
    main()
