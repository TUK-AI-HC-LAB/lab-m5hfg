"""Run preflight and full MiniShift capsule evaluation without score smoothing."""

import csv
import hashlib
import json
from pathlib import Path

import run_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/capsule_gpu_kdtree_no_smoothing_20261201"
WORKER = bench.HERE / "measure_simple3d_capsule_no_smoothing.py"
BASE = bench.HERE / "results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule"
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="capsule")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    bench.ROOT = ROOT
    if ROOT.exists():
        raise RuntimeError(f"Existing result directory preserved: {ROOT}")
    ROOT.mkdir(parents=True)
    bench.atomic(ROOT / "plan.json", dict(
        question="Effect of removing score smoothing and second interpolation only",
        fixed="GPU KD-tree FPFH, native PointNet2 FPS(4096), 128-neighbor aggregation, fresh 5% bank, first interpolation, top-80 image score, same MiniShift capsule split",
        removed="FPS(1024), 12-neighbor score mean, second interpolation",
        worker=str(WORKER),
        source_sha256={p.name: digest(p) for p in (
            WORKER, Path(__file__), bench.HERE / "simple3d_gpu_kdtree.py",
            bench.REPO / "feature_extractors/features.py",
        )},
    ))

    bench.run(ITEM, smoke=True, worker=WORKER)
    result = bench.run(ITEM, worker=WORKER)
    trial = ROOT / ITEM["mode"] / ITEM["dataset"] / ITEM["category"]
    if result["train_count"] != 54 or result["test_count"] != 130:
        raise AssertionError("Unexpected train/test sample count")
    if bench.load(trial / "manifest.json") != bench.load(BASE / "manifest.json"):
        raise AssertionError("Input manifest differs from GPU KD-tree baseline")

    with (trial / "stage_summary.csv").open(newline="") as stream:
        stages = [r for r in csv.DictReader(stream) if r["phase"] == "test"]
    fps = [r for r in stages if r["stage"] == "fps"]
    interp = [r for r in stages if r["stage"] == "point_score_interpolation"]
    if sum(int(r["calls"]) for r in fps) != 130 or any("output_count=1024" in r["detail"] for r in fps):
        raise AssertionError("Smoothing FPS unexpectedly called")
    if sum(int(r["calls"]) for r in interp) != 130:
        raise AssertionError("Expected exactly one interpolation per test sample")
    if any("k=12;" in r["detail"] for r in stages):
        raise AssertionError("Smoothing 12-NN unexpectedly called")

    baseline = bench.load(BASE / "summary.json")
    old = next(r for r in baseline["metrics"] if r["level"] == "ALL")
    new = next(r for r in result["metrics"] if r["level"] == "ALL")
    old_bank = Path(baseline["raw_assets"]) / "memory_bank.pt"
    new_bank = Path(result["raw_assets"]) / "memory_bank.pt"
    bank_equal = old_bank.exists() and new_bank.exists() and digest(old_bank) == digest(new_bank)
    comparison = dict(
        status="complete_verified", baseline=str(BASE), trial=str(trial),
        manifest_equal=True, memory_bank_sha256_equal=bank_equal,
        bank_hash_available=old_bank.exists() and new_bank.exists(),
        baseline_inference_ms=baseline["inference_mean_ms"],
        no_smoothing_inference_ms=result["inference_mean_ms"],
        metrics={key: dict(baseline=old[key], no_smoothing=new[key],
                           delta=new[key] - old[key])
                 for key in ("object_auroc", "point_auroc", "point_ap")},
        caveat="Baseline and ablation ran on different dates; timing delta is not a controlled A/B speedup.",
    )
    bench.atomic(ROOT / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
