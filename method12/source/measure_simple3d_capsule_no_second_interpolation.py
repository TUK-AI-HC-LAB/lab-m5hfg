"""Capsule ablation: keep the official 1024-point average, omit only interpolation 2.

The dense first-interpolation map is retained as the output because the new
1024 averaged values otherwise have no route to all original point labels.
The official checkout is not modified.
"""

from pathlib import Path

import torch

import measure_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/capsule_gpu_kdtree_no_second_interpolation_20261202_retry"
ASSETS = Path("/home/test/simple3d-capsule-no-second-interpolation-20261202-retry")


def score_without_second(
    self, patch, mask, label, path, unorganized_pc, unorganized_pc_no_zeros, center
):
    if self.args.dataset != "minishift" or not self.args.use_LFSA or self.args.vis_save:
        raise ValueError("Scoped to MiniShift, LFSA, and no visualization")

    distances = torch.cdist(patch, self.patch_lib)
    center_scores = torch.min(distances, dim=1).values.reshape(1, 1, patch.shape[0])
    first = bench.features_module.interpolating_points_chunked(
        unorganized_pc_no_zeros.permute(0, 2, 1).to(self.args.device),
        center.permute(0, 2, 1).to(self.args.device),
        center_scores.to(self.args.device),
    ).permute(0, 2, 1)
    first_map = torch.Tensor(self.unorganized_data_to_organized(unorganized_pc, [first])[0])

    # Keep the official FPS(1024) and 12-NN mean exactly. These 1024 new scores
    # cannot change the dense output once the second interpolation is removed.
    num_group, group_size = 1024, 12
    batch_size, num_points, _ = unorganized_pc_no_zeros.shape
    smooth_centers, _ = bench.features_module.fps(
        unorganized_pc_no_zeros.contiguous(), num_group
    )
    knn = bench.features_module.KNN(k=group_size, transpose_mode=True)
    _, idx = knn(unorganized_pc_no_zeros, smooth_centers)
    idx_base = torch.arange(
        batch_size, device=unorganized_pc_no_zeros.device
    ).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).reshape(-1)
    neighborhood = first_map.reshape(batch_size * num_points, -1)[
        idx.to(first_map.device), :
    ]
    averaged = neighborhood.reshape(batch_size, num_group, group_size, -1).mean(-2)
    if averaged.shape != (batch_size, num_group, 1):
        raise AssertionError(f"Unexpected mean shape: {averaged.shape}")

    # No second interpolation: scores/labels remain aligned at every input point.
    score_map = first_map.squeeze(0)
    image_score = torch.mean(torch.topk(score_map, 80).values)
    self.image_preds.append(image_score.cpu().numpy())
    self.image_labels.append(label)
    self.pixel_preds.extend(score_map.cpu().flatten().numpy())
    self.pixel_labels.extend(mask.flatten().numpy())
    self.predictions.append(score_map.squeeze().detach().cpu().numpy())
    self.gts.append(mask.squeeze().detach().cpu().numpy())


def native_fps(native):
    return native, {
        "implementation": "native PointNet2 FPS",
        "feature_centers": 4096,
        "smoothing_centers": 1024,
        "score_path": "first interpolation -> FPS1024 -> 12-NN mean; no second interpolation; output first map",
    }


if __name__ == "__main__":
    bench.ROOT = ROOT
    bench.ASSETS = ASSETS
    bench.features_module.Features.compute_anomay_scores = score_without_second
    bench.main(fps_install=native_fps)
