"""Analyze P/Far selection using saved indices and the earlier FPS audit."""

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/simple3d_spring_pad_p2048_far2048_test_20261217_v2"
LEAF = ROOT / "gpu_kdtree/minishift/spring_pad"
ASSET = Path("/home/test/simple3d-spring-pad-p2048-far2048-20261217-v2/gpu_kdtree/minishift/spring_pad/selected_test_indices.npz")
PRIOR = HERE / "results/simple3d_spring_pad_farthest4096_test_20261217/coverage_analysis.csv"


def occupancy(xyz, ids, bins=10):
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    grid = np.floor((xyz - lo) / np.maximum(hi - lo, 1e-8) * bins).astype(np.int16)
    grid = np.clip(grid, 0, bins - 1)
    code = (grid[:, 0] * bins + grid[:, 1]) * bins + grid[:, 2]
    return len(np.unique(code[ids])) / len(np.unique(code))


def main():
    manifest = json.loads((LEAF / "manifest.json").read_text())
    with np.load(ASSET) as saved:
        selected = saved["indices"]
        p_ids = saved["p_indices"]
        far_ids = saved["far_indices"]
    with PRIOR.open(newline="") as file:
        prior = list(csv.DictReader(file))
    if len(selected) != len(prior) or len(selected) != len(manifest["test"]):
        raise RuntimeError("Manifest, selection, and previous FPS audit lengths differ")
    rows = []
    for i, sample in enumerate(manifest["test"]):
        path = Path(sample["path"])
        if prior[i]["path"] != str(path):
            raise RuntimeError(f"Order mismatch: {i}")
        xyz = np.loadtxt(path, dtype=np.float32)
        xyz -= xyz.mean(axis=0, keepdims=True)
        ids, p, far = selected[i], p_ids[i], far_ids[i]
        if len(np.unique(ids)) != 4096 or len(np.unique(p)) != 2048 or len(np.unique(far)) != 2048:
            raise RuntimeError(f"Duplicate selected index at {i}")
        if not np.array_equal(ids, np.concatenate((p, far))):
            raise RuntimeError(f"P/far selection mismatch at {i}")
        gt_path = Path(str(path).replace("/spring_pad/test/", "/spring_pad/gt/"))
        gt = np.loadtxt(gt_path).reshape(-1) > 0.5 if sample["label"] else np.zeros(len(xyz), dtype=bool)
        if len(gt) != len(xyz):
            raise RuntimeError(f"GT length mismatch: {i}")
        rows.append(dict(index=i, path=str(path), label=sample["label"], defect_points=int(gt.sum()),
                         fps_defect_selected=int(prior[i]["fps_defect_selected"]),
                         p_defect_selected=int(gt[p].sum()), far_defect_selected=int(gt[far].sum()),
                         combined_defect_selected=int(gt[ids].sum()),
                         fps_grid10_occupancy=float(prior[i]["fps_grid10_occupancy"]),
                         p_grid10_occupancy=occupancy(xyz, p),
                         far_grid10_occupancy=occupancy(xyz, far),
                         combined_grid10_occupancy=occupancy(xyz, ids)))
        if (i + 1) % 10 == 0:
            print(f"analyzed {i + 1}/{len(selected)}", flush=True)
    with (ROOT / "coverage_analysis.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if r["label"]]
    keys = ("defect_points", "fps_defect_selected", "p_defect_selected", "far_defect_selected",
            "combined_defect_selected", "fps_grid10_occupancy", "p_grid10_occupancy",
            "far_grid10_occupancy", "combined_grid10_occupancy")
    summary = dict(samples=len(rows), anomalies=len(bad),
                   means_on_anomalies={key: float(np.mean([r[key] for r in bad])) for key in keys},
                   grid="10x10x10 bins over per-sample bounding box; occupied selected bins / occupied input bins",
                   note="Previous baseline FPS audit was reused after path-order verification; GT used only for analysis")
    (ROOT / "coverage_analysis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
