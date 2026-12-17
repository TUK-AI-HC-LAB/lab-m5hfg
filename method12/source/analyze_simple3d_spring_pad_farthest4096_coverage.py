"""Compare defect-point retention and coarse spatial coverage against native FPS."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/c/Users/test/Desktop/Codex/Project/Simple3D-official-compatible-20261104")
from pointnet2_ops import pointnet2_utils


HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/simple3d_spring_pad_farthest4096_test_20261217"
LEAF = ROOT / "gpu_kdtree/minishift/spring_pad"
ASSET = Path("/home/test/simple3d-spring-pad-farthest4096-20261217/gpu_kdtree/minishift/spring_pad/selected_test_indices.npz")


def occupancy(xyz, ids, bins=10):
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    grid = np.floor((xyz - lo) / np.maximum(hi - lo, 1e-8) * bins).astype(np.int16)
    grid = np.clip(grid, 0, bins - 1)
    code = (grid[:, 0] * bins + grid[:, 1]) * bins + grid[:, 2]
    return len(np.unique(code[ids])) / len(np.unique(code))


def main():
    manifest = json.loads((LEAF / "manifest.json").read_text())
    with np.load(ASSET) as saved:
        far_ids = saved["indices"]
    if len(far_ids) != len(manifest["test"]):
        raise RuntimeError("Selected-index count does not match test manifest")
    rows = []
    torch.cuda.init()
    for i, sample in enumerate(manifest["test"]):
        path = Path(sample["path"])
        xyz = np.loadtxt(path, dtype=np.float32)
        xyz -= xyz.mean(axis=0, keepdims=True)
        with torch.inference_mode():
            tensor = torch.from_numpy(xyz).unsqueeze(0).cuda().contiguous()
            fps_ids = pointnet2_utils.furthest_point_sample(tensor, 4096)[0].cpu().numpy()
        chosen = far_ids[i].astype(np.int64)
        if len(chosen) != 4096 or len(np.unique(chosen)) != 4096:
            raise RuntimeError(f"Invalid chosen indices at {i}")
        gt_path = Path(str(path).replace("/spring_pad/test/", "/spring_pad/gt/"))
        gt = np.loadtxt(gt_path).reshape(-1) > 0.5 if sample["label"] else np.zeros(len(xyz), dtype=bool)
        if len(gt) != len(xyz):
            raise RuntimeError(f"Ground-truth length mismatch: {path}")
        defect_total = int(gt.sum())
        row = dict(index=i, path=str(path), label=sample["label"], defect_points=defect_total,
                   fps_defect_selected=int(gt[fps_ids].sum()), far_defect_selected=int(gt[chosen].sum()),
                   fps_grid10_occupancy=occupancy(xyz, fps_ids),
                   far_grid10_occupancy=occupancy(xyz, chosen))
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"analyzed {i + 1}/{len(far_ids)}", flush=True)
    path = ROOT / "coverage_analysis.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if r["label"]]
    def mean(field):
        return float(np.mean([r[field] for r in bad]))
    summary = dict(samples=len(rows), anomalies=len(bad),
                   mean_fps_defect_selected=mean("fps_defect_selected"),
                   mean_far_defect_selected=mean("far_defect_selected"),
                   mean_fps_grid10_occupancy=mean("fps_grid10_occupancy"),
                   mean_far_grid10_occupancy=mean("far_grid10_occupancy"),
                   grid="10x10x10 bins over per-sample bounding box; occupied selected bins / occupied input bins",
                   note="Native FPS indices recomputed from the same centered input; skip128 was smoke-tested equal to native FPS")
    (ROOT / "coverage_analysis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
