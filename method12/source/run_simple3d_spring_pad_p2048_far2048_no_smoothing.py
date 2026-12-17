"""Remove score smoothing only from the spring_pad P2048+Far2048 test arm.

The first interpolation and all feature/normal-bank/test-center choices are
identical to the smoothed arm. No official Simple3D source is edited.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import measure_simple3d_capsule_flashfps as measure
import measure_simple3d_capsule_no_smoothing as no_smooth
import run_simple3d_capsule_flashfps as bench
import run_simple3d_spring_pad_no_p as baseline
import run_simple3d_spring_pad_p2048_far2048_test as previous


ROOT = bench.HERE / "results/simple3d_spring_pad_p2048_far2048_no_smoothing_20261217"
ASSETS = Path("/home/test/simple3d-spring-pad-p2048-far2048-no-smoothing-20261217")
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="spring_pad")
LEAF = Path("gpu_kdtree/minishift/spring_pad")
OLD = bench.HERE / "results/simple3d_spring_pad_p2048_far2048_test_20261217_v2" / LEAF
OLD_ASSET = Path("/home/test/simple3d-spring-pad-p2048-far2048-20261217-v2") / LEAF
SOURCES = ("run_simple3d_spring_pad_p2048_far2048_no_smoothing.py",
           "measure_simple3d_capsule_no_smoothing.py", *previous.SOURCES)


def hashes():
    return {name: hashlib.sha256((bench.HERE / name).read_bytes()).hexdigest()
            for name in SOURCES}


def worker():
    previous.ROOT, previous.ASSETS = ROOT, ASSETS
    measure.features_module.Features.compute_anomay_scores = no_smooth.score_without_smoothing
    previous.worker()
    folder = (ROOT / "preflight" if "--smoke" in sys.argv else ROOT) / LEAF
    env = bench.load(folder / "environment.json")
    env["fps"]["test_smoothing"] = "none"
    env["score_postprocess"] = "first interpolation only; omit 1024 FPS, 12-NN mean, second interpolation"
    bench.atomic(folder / "environment.json", env)
    selection = bench.load(folder / "selection_meta.json")
    selection["test_smoothing"] = "none"
    bench.atomic(folder / "selection_meta.json", selection)


def controller():
    if ROOT.exists():
        raise RuntimeError(f"Existing results preserved: {ROOT}")
    ROOT.mkdir(parents=True)
    initial = hashes()
    bench.atomic(ROOT / "plan.json", dict(item=ITEM, source_sha256=initial,
        sole_change="remove score smoothing and second interpolation; retain first interpolation"))
    prior_root = bench.ROOT
    bench.ROOT = ROOT
    try:
        bench.run(ITEM, smoke=True, worker=Path(__file__).resolve())
        bench.run(ITEM, worker=Path(__file__).resolve())
    finally:
        bench.ROOT = prior_root
    if hashes() != initial:
        raise RuntimeError("Source changed during experiment")
    new = ROOT / LEAF
    env_old, env_new = bench.load(OLD / "environment.json"), bench.load(new / "environment.json")
    if bench.load(OLD / "manifest.json") != bench.load(new / "manifest.json"):
        raise RuntimeError("Train/test manifests differ")
    if env_old["source_sha256"] != env_new["source_sha256"] or env_old["args"] != env_new["args"]:
        raise RuntimeError("Official source or options differ")
    bank_old = OLD_ASSET / "memory_bank.pt"
    bank_new = ASSETS / LEAF / "memory_bank.pt"
    digest_old, digest_new = (hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (bank_old, bank_new))
    if digest_old != digest_new:
        raise RuntimeError("Normal memory banks differ")
    with np.load(OLD_ASSET / "selected_test_indices.npz") as old_ids, \
         np.load(ASSETS / LEAF / "selected_test_indices.npz") as new_ids:
        for key in ("indices", "p_indices", "far_indices"):
            if not np.array_equal(old_ids[key], new_ids[key]):
                raise RuntimeError(f"Test selection differs: {key}")
    old, fresh = baseline.result(OLD), baseline.result(new)
    bench.atomic(ROOT / "comparison.json", dict(with_smoothing=old, without_smoothing=fresh,
        delta_without_minus_with={key: fresh[key] - old[key] for key in
            ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        same_manifest=True, same_official_source=True, same_options=True,
        same_normal_bank_sha256=digest_old, same_test_center_indices=True,
        source_sha256=initial))
    print(json.dumps(bench.load(ROOT / "comparison.json"), indent=2), flush=True)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        worker()
    else:
        controller()
