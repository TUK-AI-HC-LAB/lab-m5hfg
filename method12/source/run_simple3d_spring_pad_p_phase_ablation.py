"""Separate the training-bank and test-query effects of FPS-Prune on spring_pad.

S/M/A/C/K and all Simple3D settings stay fixed. Only the phase in which P is
used for the 4,096 feature centers changes. Existing both-on/both-off results
are read only; the two missing cross arms get fresh fits and full tests.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import run_simple3d_capsule_15way_ablation as ablation
import run_simple3d_capsule_flashfps as bench
import run_simple3d_spring_pad_no_p as previous


ROOT = bench.HERE / "results/simple3d_spring_pad_p_phase_ablation_20261217"
ASSETS = Path("/home/test/simple3d-spring-pad-p-phase-20261217")
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="spring_pad")
ARMS = (("train_p_only", True, False), ("test_p_only", False, True))
SOURCES = (
    "run_simple3d_spring_pad_p_phase_ablation.py",
    *previous.SOURCES,
)


def hashes():
    return {name: hashlib.sha256((bench.HERE / name).read_bytes()).hexdigest()
            for name in SOURCES}


def leaf(root, arm):
    return root / arm / "gpu_kdtree/minishift/spring_pad"


def worker():
    import measure_simple3d_capsule_flashfps as measure
    from pointnet2_ops import pointnet2_utils as ops

    arm = os.environ["SIMPLE3D_P_PHASE_ARM"]
    train_p, test_p = next((tr, te) for name, tr, te in ARMS if name == arm)
    ablation.ROOT, ablation.ASSETS = ROOT, ASSETS
    os.environ["SIMPLE3D_ABLATION_ARM"] = arm
    measure.ROOT, measure.ASSETS = ROOT / arm, ASSETS / arm
    ablation.install_index("aabb", measure)

    def install(native):
        train_sample, train_meta = ablation.install_fps(native, train_p, True, True)
        test_sample, test_meta = ablation.install_fps(native, test_p, True, True)

        def sample(xyz, count):
            phase = measure.CONTEXT["phase"]
            if phase in ("warmup", "fit"):
                return train_sample(xyz, count)
            if phase == "test":
                return test_sample(xyz, count)
            raise RuntimeError(f"Unexpected FPS call during {phase}")

        return sample, dict(phase_split=True, train_p=train_p, test_p=test_p,
                            train_recipe=train_meta, test_recipe=test_meta)

    measure.main(install)
    folder = (measure.ROOT / "preflight" if "--smoke" in sys.argv else measure.ROOT)
    bench.atomic(folder / "gpu_kdtree/minishift/spring_pad/variant.json", dict(
        name=arm, train_p=train_p, test_p=test_p, index_mode="aabb",
        fps_cache=True, skip128=True, fixed="S/M/A/C/K and official options"))


def controller():
    if ROOT.exists():
        raise RuntimeError(f"Existing results preserved: {ROOT}")
    ROOT.mkdir(parents=True)
    initial = hashes()
    bench.atomic(ROOT / "plan.json", dict(item=ITEM, arms=[dict(name=n, train_p=tr,
        test_p=te) for n, tr, te in ARMS], source_sha256=initial,
        comparison="train-only versus test-only P; S/M/A/C/K fixed"))
    prior_root = bench.ROOT
    try:
        for index, (arm, train_p, test_p) in enumerate(ARMS):
            os.environ["SIMPLE3D_P_PHASE_ARM"] = arm
            bench.ROOT = ROOT / arm
            bench.atomic(ROOT / "progress.json", dict(status="running", arm=arm,
                completed=index, total=len(ARMS)))
            bench.run(ITEM, smoke=True, worker=Path(__file__).resolve())
            bench.run(ITEM, worker=Path(__file__).resolve())
            if hashes() != initial:
                raise RuntimeError("Source changed during experiment")
            bench.atomic(ROOT / "progress.json", dict(status="running", arm=arm,
                completed=index + 1, total=len(ARMS)))
    finally:
        bench.ROOT = prior_root

    old_on = bench.HERE / "results/simple3d_all_step_morton_aabb_pck_20261215/13_aabb_all_fps/gpu_kdtree/minishift/spring_pad"
    old_off = leaf(bench.HERE / "results/simple3d_spring_pad_no_p_20261216",
                   "aabb_cache_skip128_no_prune")
    manifest = bench.load(old_off / "manifest.json")
    source = bench.load(old_off / "environment.json")["source_sha256"]
    folders = dict(both_on=old_on, train_p_only=leaf(ROOT, "train_p_only"),
                   test_p_only=leaf(ROOT, "test_p_only"), both_off=old_off)
    results = {}
    for name, folder in folders.items():
        env = bench.load(folder / "environment.json")
        if bench.load(folder / "manifest.json") != manifest:
            raise RuntimeError(f"Dataset/split mismatch: {name}")
        if env["source_sha256"] != source:
            raise RuntimeError(f"Official source mismatch: {name}")
        if env["args"] != bench.load(old_off / "environment.json")["args"]:
            raise RuntimeError(f"Options mismatch: {name}")
        results[name] = previous.result(folder)
    bench.atomic(ROOT / "comparison.json", dict(results=results,
        delta_train_p_at_test_off={key: results["train_p_only"][key] - results["both_off"][key]
            for key in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        delta_test_p_at_train_off={key: results["test_p_only"][key] - results["both_off"][key]
            for key in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        same_manifest=True, same_official_source=True, same_options=True,
        source_sha256=initial))
    bench.atomic(ROOT / "progress.json", dict(status="complete", completed=2, total=2))
    print(json.dumps(bench.load(ROOT / "comparison.json"), indent=2), flush=True)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        worker()
    else:
        controller()
