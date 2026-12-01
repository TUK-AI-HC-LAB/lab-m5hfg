"""Resume-safe Anomaly-ShapeNet controller for paired score-postprocessing tests."""

import csv
import hashlib
import json
import statistics
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench


HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/shapenet_score_postprocess_pair_20261201"
BASE = HERE / "results/official_vs_gpu_kdtree_20261104/gpu_kdtree/shapenet"
WORKER = HERE / "measure_simple3d_shapenet_score_postprocess_pair.py"
ARMS = ("first_interpolation_only", "second_interpolation_without_12nn_average")
METRICS = ("object_auroc", "point_auroc", "point_ap")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify(category):
    baseline_path = BASE / category
    trial_path = ROOT / "gpu_kdtree/shapenet" / category
    baseline = load(baseline_path / "summary.json")
    trial = load(trial_path / "summary.json")
    env = load(trial_path / "environment.json")
    if trial["status"] != "complete" or trial["test_count"] != baseline["test_count"]:
        raise AssertionError(f"Incomplete result: {category}")
    if load(trial_path / "manifest.json") != load(baseline_path / "manifest.json"):
        raise AssertionError(f"Dataset manifest differs: {category}")
    bank = Path(baseline["raw_assets"]) / "memory_bank.pt"
    if env["memory_bank"]["path"] != str(bank) or env["memory_bank"]["sha256"] != digest(bank):
        raise AssertionError(f"Memory bank differs: {category}")
    with (trial_path / "test_timings.csv").open(newline="") as stream:
        if len(list(csv.DictReader(stream))) != trial["test_count"]:
            raise AssertionError(f"Test row count differs: {category}")
    with (trial_path / "stage_summary.csv").open(newline="") as stream:
        stages = [row for row in csv.DictReader(stream) if row["phase"] == "test"]
    n = trial["test_count"]
    if sum(int(row["calls"]) for row in stages if row["stage"] == "fps") != 2 * n:
        raise AssertionError(f"Expected feature and smoothing FPS calls: {category}")
    if sum(int(row["calls"]) for row in stages if row["stage"] == "point_score_interpolation") != 2 * n:
        raise AssertionError(f"Expected two point-score interpolations: {category}")
    for arm in ARMS:
        if len(list((Path(trial["raw_assets"]) / arm).glob("*.npz"))) != n:
            raise AssertionError(f"Point-score files incomplete: {category}, {arm}")
    if {(row["arm"], row["level"]) for row in trial["metrics"]} != {(arm, "ALL") for arm in ARMS}:
        raise AssertionError(f"Metrics incomplete: {category}")
    return baseline, trial


def record(category, baseline, trial):
    original = next(row for row in baseline["metrics"] if row["level"] == "ALL")
    first = next(row for row in trial["metrics"] if row["arm"] == ARMS[0])
    second = next(row for row in trial["metrics"] if row["arm"] == ARMS[1])
    row = dict(category=category, train_count=baseline["train_count"], test_count=baseline["test_count"])
    for metric in METRICS:
        row[f"baseline_{metric}_pct"] = 100 * original[metric]
        row[f"first_only_{metric}_pct"] = 100 * first[metric]
        row[f"second_only_{metric}_pct"] = 100 * second[metric]
        row[f"first_delta_{metric}_pp"] = 100 * (first[metric] - original[metric])
        row[f"second_delta_{metric}_pp"] = 100 * (second[metric] - original[metric])
    row["baseline_inference_ms"] = baseline["inference_mean_ms"]
    row["first_only_inference_ms"] = trial["first_inference_mean_ms"]
    row["second_only_inference_ms"] = trial["second_inference_mean_ms"]
    return row


def publish(categories):
    comparison = [record(category, *verify(category)) for category in categories]
    bench.writecsv(ROOT / "category_comparison.csv", comparison)
    macro = dict(categories=len(comparison), test_samples=sum(row["test_count"] for row in comparison))
    for key in comparison[0]:
        if key.endswith(("_pct", "_pp", "_ms")):
            macro[key] = statistics.mean(row[key] for row in comparison)
    bench.atomic(ROOT / "macro_summary.json", macro)


def main():
    bench.ROOT = ROOT
    categories = sorted(path.name for path in BASE.iterdir() if path.is_dir())
    if len(categories) != 40:
        raise AssertionError(f"Expected 40 Anomaly-ShapeNet categories, found {len(categories)}")
    source_paths = [Path(__file__), WORKER,
                    HERE / "measure_simple3d_minishift_score_postprocess_pair.py",
                    HERE / "simple3d_gpu_kdtree.py",
                    HERE / "measure_simple3d_capsule_flashfps.py"]
    hashes = {path.name: digest(path) for path in source_paths}
    plan_path = ROOT / "plan.json"
    completed = list((ROOT / "gpu_kdtree/shapenet").glob("*/summary.json"))
    if plan_path.exists() and completed:
        if load(plan_path)["source_sha256"] != hashes:
            raise RuntimeError("Code changed since partial run; preserve results for inspection")
    else:
        bench.atomic(plan_path, dict(
            categories=categories, source_sha256=hashes,
            arms=list(ARMS), reference="2026-11-04 GPU KD-tree saved memory banks",
            conditions="Shared features and first interpolation; change only score postprocessing",
        ))
    preflight = ROOT / "preflight/gpu_kdtree/shapenet/ashtray0"
    if not (preflight / "summary.json").exists():
        bench.state(status="preflight", category="ashtray0", completed=0, total=40)
        bench.run(dict(mode="gpu_kdtree", dataset="shapenet", category="ashtray0"),
                  smoke=True, worker=WORKER)
    smoke = load(preflight / "summary.json")
    if smoke["status"] != "passed_smoke" or smoke["test_count"] != 2:
        raise AssertionError("Preflight failed")
    for arm in ARMS:
        for index in range(2):
            import numpy as np
            with np.load(Path(smoke["raw_assets"]) / arm / f"{index:05d}.npz") as saved:
                if len(saved["scores"]) != len(saved["labels"]) or not np.isfinite(saved["scores"]).all():
                    raise AssertionError(f"Preflight score map invalid: {arm}, {index}")
    done = []
    for category in categories:
        folder = ROOT / "gpu_kdtree/shapenet" / category
        if (folder / "summary.json").exists():
            verify(category)
        elif folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f"Partial output preserved for inspection: {folder}")
        else:
            bench.state(status="running", category=category, completed=len(done), total=40)
            bench.run(dict(mode="gpu_kdtree", dataset="shapenet", category=category), worker=WORKER)
            verify(category)
        done.append(category)
        publish(done)
        bench.state(status="running", category=category, completed=len(done), total=40)
        print(f"VERIFIED {len(done)}/40 {category}", flush=True)
    bench.state(status="complete", completed=40, total=40)
    print("ALL 40 ANOMALY-SHAPENET CATEGORIES COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        bench.state(status="failed", error=traceback.format_exc())
        raise
