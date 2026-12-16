"""Spring-pad ablation: keep STEP+Morton+AABB+Cache+skip128, disable P only."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import run_simple3d_capsule_15way_ablation as ablation
import run_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/simple3d_spring_pad_no_p_20261216"
ASSETS = Path("/home/test/simple3d-spring-pad-no-p-20261216")
ARM = "aabb_cache_skip128_no_prune"
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="spring_pad")
LEAF = Path(ARM) / "gpu_kdtree/minishift/spring_pad"
SOURCES = (
    "run_simple3d_spring_pad_no_p.py",
    "run_simple3d_capsule_15way_ablation.py",
    "measure_simple3d_capsule_flashfps.py",
    "simple3d_step_index.cu",
    "simple3d_morton_groups.py",
    "pilot_simple3d_morton_aabb.py",
    "simple3d_shapenet_hybrid_fps.py",
    "pilot_simple3d_fps_skip_updates.py",
    "pilot_simple3d_fps_skip_updates.cu",
)


def hashes():
    return {name: hashlib.sha256((bench.HERE / name).read_bytes()).hexdigest()
            for name in SOURCES}


def worker():
    import measure_simple3d_capsule_flashfps as measure

    ablation.ROOT = ROOT
    ablation.ASSETS = ASSETS
    os.environ["SIMPLE3D_ABLATION_ARM"] = ARM
    measure.ROOT = ROOT / ARM
    measure.ASSETS = ASSETS / ARM
    ablation.install_index("aabb", measure)
    measure.main(lambda native: ablation.install_fps(native, False, True, True))
    folder = (measure.ROOT / "preflight" if "--smoke" in sys.argv else measure.ROOT)
    bench.atomic(folder / "gpu_kdtree/minishift/spring_pad/variant.json", dict(
        name=ARM, index_mode="aabb", fps_prune=False, fps_cache=True,
        skip128=True, only_change_from_six="disable FPS-Prune"))


def result(folder):
    summary = bench.load(folder / "summary.json")
    metric = next(row for row in summary["metrics"] if row["level"] == "ALL")
    with (folder / "test_timings.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    return dict(object_auroc_pct=100 * metric["object_auroc"],
                point_auroc_pct=100 * metric["point_auroc"],
                point_ap_pct=100 * metric["point_ap"],
                inference_mean_ms=summary["inference_mean_ms"],
                train_count=summary["train_count"], test_count=len(samples))


def controller():
    if ROOT.exists():
        raise RuntimeError(f"Existing results preserved; inspect before rerunning: {ROOT}")
    ROOT.mkdir(parents=True)
    initial = hashes()
    bench.atomic(ROOT / "plan.json", dict(item=ITEM, arm=ARM, source_sha256=initial,
        comparison="six changes except P versus six changes", fresh_fit=True))
    previous_root = bench.ROOT
    bench.ROOT = ROOT / ARM
    try:
        bench.run(ITEM, smoke=True, worker=Path(__file__).resolve())
        bench.run(ITEM, worker=Path(__file__).resolve())
    finally:
        bench.ROOT = previous_root
    if hashes() != initial:
        raise RuntimeError("Source changed during experiment")
    new_dir = ROOT / LEAF
    old_dir = bench.HERE / "results/simple3d_all_step_morton_aabb_pck_20261215/13_aabb_all_fps/gpu_kdtree/minishift/spring_pad"
    new_env, old_env = bench.load(new_dir / "environment.json"), bench.load(old_dir / "environment.json")
    if bench.load(new_dir / "manifest.json") != bench.load(old_dir / "manifest.json"):
        raise RuntimeError("Train/test manifests differ")
    for env, expected in ((new_env, False), (old_env, True)):
        fps = env["fps"]
        assert (fps["ablation_prune"], fps["ablation_cache"], fps["ablation_skip128"]) == (expected, True, True)
    old, new = result(old_dir), result(new_dir)
    assert (old["train_count"], old["test_count"]) == (new["train_count"], new["test_count"])
    bench.atomic(ROOT / "comparison.json", dict(six_changes=old, without_p=new,
        delta_no_p_minus_six={key: new[key] - old[key] for key in
            ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        same_manifest=True, source_sha256=initial))
    print(json.dumps(bench.load(ROOT / "comparison.json"), indent=2), flush=True)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        worker()
    else:
        controller()
