"""Resume-safe controller for both score-postprocessing ablations on MiniShift."""

import csv
import hashlib
import json
import statistics
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench


HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/minishift_score_postprocess_pair_20261201"
BASE = HERE / "results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift"
WORKER = HERE / "measure_simple3d_minishift_score_postprocess_pair.py"
CAPSULE_FIRST = HERE / "results/capsule_gpu_kdtree_no_smoothing_20261201/gpu_kdtree/minishift/capsule"
CAPSULE_SECOND = HERE / "results/capsule_gpu_kdtree_no_12nn_smoothing_20261201/gpu_kdtree/minishift/capsule"
ARMS = ("first_interpolation_only", "second_interpolation_without_12nn_average")
METRICS = ("object_auroc", "point_auroc", "point_ap")


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def metrics_for(summary, arm, level="ALL"):
    return next(record for record in summary["metrics"]
                if record["level"] == level and record.get("arm", arm) == arm)


def verify(category):
    baseline = load(BASE / category / "summary.json")
    trial_path = ROOT / "gpu_kdtree/minishift" / category
    trial = load(trial_path / "summary.json")
    environment = load(trial_path / "environment.json")
    if trial["status"] != "complete" or trial["test_count"] != baseline["test_count"]:
        raise AssertionError(f"Incomplete category: {category}")
    if load(trial_path / "manifest.json") != load(BASE / category / "manifest.json"):
        raise AssertionError(f"Manifest differs: {category}")
    bank = Path(baseline["raw_assets"]) / "memory_bank.pt"
    if environment["memory_bank"]["path"] != str(bank) or environment["memory_bank"]["sha256"] != digest(bank):
        raise AssertionError(f"Memory bank differs: {category}")
    with (trial_path / "stage_summary.csv").open(newline="") as stream:
        stages = [r for r in csv.DictReader(stream) if r["phase"] == "test"]
    n = trial["test_count"]
    fps = [r for r in stages if r["stage"] == "fps"]
    interpolation = [r for r in stages if r["stage"] == "point_score_interpolation"]
    if (sum(int(r["calls"]) for r in fps) != 2 * n or
            {int(r["detail"].split("output_count=")[-1]) for r in fps} != {4096, 1024} or
            sum(int(r["calls"]) for r in interpolation) != 2 * n or
            any("k=12;" in r["detail"] for r in stages)):
        raise AssertionError(f"Scoring stages differ: {category}")
    if len(rows(trial_path / "test_timings.csv")) != n:
        raise AssertionError(f"Test row count differs: {category}")
    for arm in ARMS:
        if len(list((Path(trial["raw_assets"]) / arm).glob("*.npz"))) != n:
            raise AssertionError(f"Point score files incomplete: {category} {arm}")
    if {r["level"] for r in trial["metrics"]} != {"easy", "medium", "hard", "ALL"}:
        raise AssertionError(f"Difficulty metrics incomplete: {category}")
    return baseline, trial


def record(category, baseline, first, second):
    a = metrics_for(baseline, "baseline")
    b = metrics_for(first, ARMS[0])
    c = metrics_for(second, ARMS[1])
    result = dict(category=category, train_count=baseline["train_count"],
                  test_count=baseline["test_count"])
    for key in METRICS:
        result[f"baseline_{key}_pct"] = 100 * a[key]
        result[f"first_only_{key}_pct"] = 100 * b[key]
        result[f"second_only_{key}_pct"] = 100 * c[key]
        result[f"first_delta_{key}_pp"] = 100 * (b[key] - a[key])
        result[f"second_delta_{key}_pp"] = 100 * (c[key] - a[key])
    result["baseline_inference_ms"] = baseline["inference_mean_ms"]
    result["first_only_inference_ms"] = first.get("first_inference_mean_ms", first.get("inference_mean_ms"))
    result["second_only_inference_ms"] = second.get("second_inference_mean_ms", second.get("inference_mean_ms"))
    return result


def publish(categories):
    full = []
    for category in sorted(categories):
        baseline, paired = verify(category)
        # The paired run stores both arms in one summary. Capsule came from
        # the two completed, independently validated runs on the same bank.
        full.append(record(category, baseline, paired, paired))
    capsule_base = load(BASE / "capsule/summary.json")
    capsule_first = load(CAPSULE_FIRST / "summary.json")
    capsule_second = load(CAPSULE_SECOND / "summary.json")
    full.append(record("capsule", capsule_base, capsule_first, capsule_second))
    full.sort(key=lambda row: row["category"])
    bench.writecsv(ROOT / "category_comparison.csv", full)
    macro = dict(categories=len(full), test_samples=sum(r["test_count"] for r in full))
    for key in full[0]:
        if key.endswith(("_pct", "_pp")):
            macro[key] = statistics.mean(row[key] for row in full)
    bench.atomic(ROOT / "macro_summary.json", macro)


def main():
    bench.ROOT = ROOT
    categories = sorted(path.name for path in BASE.iterdir() if path.is_dir() and path.name != "capsule")
    if len(categories) != 11:
        raise AssertionError(f"Expected 11 other MiniShift categories, got {categories}")
    sources = [Path(__file__), WORKER, HERE / "simple3d_gpu_kdtree.py",
               HERE / "measure_simple3d_capsule_flashfps.py"]
    hashes = {path.name: digest(path) for path in sources}
    plan_path = ROOT / "plan.json"
    completed_results = list((ROOT / "gpu_kdtree/minishift").glob("*/summary.json"))
    if plan_path.exists() and completed_results:
        if load(plan_path)["source_sha256"] != hashes:
            raise RuntimeError("Code changed since the run started; existing results preserved")
    else:
        bench.atomic(plan_path, dict(
            categories=categories, source_sha256=hashes,
            conditions="same W46 GPU KD-tree baseline bank and native FPS; both arms share feature extraction and first interpolation",
            arms=list(ARMS), capsule="reuse independently verified 2026-12-01 ablations",
        ))
    preflight = ROOT / "preflight/gpu_kdtree/minishift/capsule"
    if not (preflight / "summary.json").exists():
        bench.state(status="preflight", category="capsule", completed=0, total=11)
        bench.run(dict(mode="gpu_kdtree", dataset="minishift", category="capsule"),
                  smoke=True, worker=WORKER)
    if load(preflight / "summary.json")["status"] != "passed_smoke":
        raise AssertionError("Preflight failed")
    import numpy as np
    preflight_assets = Path(load(preflight / "summary.json")["raw_assets"])
    previous = ((ARMS[0], Path(load(CAPSULE_FIRST / "summary.json")["raw_assets"])),
                (ARMS[1], Path(load(CAPSULE_SECOND / "summary.json")["raw_assets"])))
    for arm, old_assets in previous:
        for index in range(2):
            name = f"{index:05d}.npz"
            with np.load(preflight_assets / arm / name) as new, np.load(old_assets / name) as old:
                if not np.array_equal(new["labels"], old["labels"]):
                    raise AssertionError(f"Preflight label mismatch: {arm} {index}")
                gap = float(np.max(np.abs(new["scores"] - old["scores"])))
                if gap > 1e-4:
                    raise AssertionError(f"Preflight score mismatch: {arm} {index} max={gap}")
    completed = []
    for category in categories:
        folder = ROOT / "gpu_kdtree/minishift" / category
        if (folder / "summary.json").exists():
            verify(category)
        elif folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f"Partial output preserved for inspection: {folder}")
        else:
            bench.state(status="running", category=category, completed=len(completed), total=11)
            bench.run(dict(mode="gpu_kdtree", dataset="minishift", category=category),
                      worker=WORKER)
            verify(category)
        completed.append(category)
        publish(completed)
        bench.state(status="running", category=category, completed=len(completed), total=11)
        print(f"VERIFIED {len(completed)}/11 {category}", flush=True)
    bench.state(status="complete", completed=11, total=11)
    print("ALL 11 OTHER MINISHIFT CATEGORIES COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        bench.state(status="failed", error=traceback.format_exc())
        raise
