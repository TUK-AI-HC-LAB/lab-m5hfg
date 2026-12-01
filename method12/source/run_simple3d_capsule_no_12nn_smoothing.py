"""Full capsule evaluation with second interpolation but no 12-NN smoothing."""

import csv
import hashlib
import json
from pathlib import Path

import run_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/capsule_gpu_kdtree_no_12nn_smoothing_20261201"
WORKER = bench.HERE / "measure_simple3d_capsule_no_12nn_smoothing.py"
BASE = bench.HERE / "results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule"
NO_SMOOTH = bench.HERE / "results/capsule_gpu_kdtree_no_smoothing_20261201/gpu_kdtree/minishift/capsule"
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
        raise RuntimeError(f"Existing results preserved: {ROOT}")
    ROOT.mkdir(parents=True)
    bench.atomic(ROOT / "plan.json", dict(
        question="What is the effect of omitting only 12-NN score averaging?",
        fixed="GPU KD-tree FPFH, PointNet2 FPS(4096 and 1024), 128-neighbor feature aggregation, fresh 5% bank, first/second 3-NN interpolation, top-80 image score",
        removed="12-NN score averaging at 1,024 smoothing centers",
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
    if sum(int(r["calls"]) for r in fps) != 260:
        raise AssertionError("Expected 4,096- and 1,024-point FPS for every sample")
    if {int(r["detail"].split("output_count=")[-1]) for r in fps} != {4096, 1024}:
        raise AssertionError("FPS center counts differ")
    if sum(int(r["calls"]) for r in interp) != 260:
        raise AssertionError("Expected two interpolations per sample")
    if any("k=12;" in r["detail"] for r in stages):
        raise AssertionError("12-NN smoothing unexpectedly called")

    baseline = bench.load(BASE / "summary.json")
    no_smoothing = bench.load(NO_SMOOTH / "summary.json")
    trial_bank = Path(result["raw_assets"]) / "memory_bank.pt"
    base_bank = Path(baseline["raw_assets"]) / "memory_bank.pt"
    if not trial_bank.exists() or not base_bank.exists() or digest(trial_bank) != digest(base_bank):
        raise AssertionError("Normal memory bank is not identical to baseline")
    def overall(summary):
        return next(r for r in summary["metrics"] if r["level"] == "ALL")
    comparison = dict(
        status="complete_verified", manifest_equal=True, memory_bank_sha256_equal=True,
        sample_count=130,
        variants={
            name: dict(inference_mean_ms=item["inference_mean_ms"],
                       **{key: overall(item)[key] for key in ("object_auroc", "point_auroc", "point_ap")})
            for name, item in (("baseline", baseline), ("no_smoothing_or_second_interpolation", no_smoothing),
                               ("no_12nn_average_but_second_interpolation", result))
        },
        caveat="Runs were made at different times; inference-time differences are not a controlled A/B effect.",
    )
    bench.atomic(ROOT / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
