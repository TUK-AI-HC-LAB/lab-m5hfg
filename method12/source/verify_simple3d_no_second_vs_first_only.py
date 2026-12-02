"""Verify that skipping only interpolation 2 outputs the saved first map."""

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NEW = HERE / "results/capsule_gpu_kdtree_no_second_interpolation_20261202_retry/gpu_kdtree/minishift/capsule"
OLD = HERE / "results/capsule_gpu_kdtree_no_smoothing_20261201/gpu_kdtree/minishift/capsule"


def main():
    new = json.loads((NEW / "summary.json").read_text())
    old = json.loads((OLD / "summary.json").read_text())
    assert new["status"] == old["status"] == "complete"
    assert new["test_count"] == old["test_count"] == 130
    assert new["metrics"] == old["metrics"]
    max_abs = 0.0
    exact = 0
    for index in range(new["test_count"]):
        filename = f"{index:05d}.npz"
        with (np.load(Path(new["raw_assets"]) / filename) as a,
              np.load(Path(old["raw_assets"]) / filename) as b):
            assert np.array_equal(a["labels"], b["labels"])
            gap = float(np.max(np.abs(a["scores"] - b["scores"])))
            max_abs = max(max_abs, gap)
            exact += int(np.array_equal(a["scores"], b["scores"]))
    report = dict(
        dataset="minishift", category="capsule", samples=new["test_count"],
        equal_metric_records=True, exactly_equal_score_maps=exact,
        max_abs_score_difference=max_abs,
        new_inference_mean_ms=new["inference_mean_ms"],
        first_only_inference_mean_ms=old["inference_mean_ms"],
        timing_caveat="Separate runs; difference is not isolated causal cost.",
    )
    (NEW / "verification_vs_first_only.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))
    assert exact == new["test_count"]


if __name__ == "__main__":
    main()
