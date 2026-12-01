"""GPU KD-tree capsule ablation: keep first interpolation, remove score smoothing.

The official Simple3D source is left unchanged. Only its scoring method is
overridden in this worker; feature extraction, normal bank, and metrics use
the existing measured GPU KD-tree harness.
"""

from pathlib import Path

import torch

import measure_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/capsule_gpu_kdtree_no_smoothing_20261201"
ASSETS = Path("/home/test/simple3d-capsule-no-smoothing-20261201")


def score_without_smoothing(
    self, patch, mask, label, path, unorganized_pc, unorganized_pc_no_zeros, center
):
    """Use the official memory-bank distance and first 3-NN interpolation only."""
    if self.args.dataset != "minishift" or not self.args.use_LFSA or self.args.vis_save:
        raise ValueError("This ablation is scoped to MiniShift with LFSA and no visualization")

    # Each of the 4,096 feature centers receives its nearest normal-bank score.
    distances = torch.cdist(patch, self.patch_lib)
    center_scores = torch.min(distances, dim=1).values.reshape(1, 1, patch.shape[0])

    # Keep the official first interpolation: 4,096 scores -> every original point.
    dense_scores = bench.features_module.interpolating_points_chunked(
        unorganized_pc_no_zeros.permute(0, 2, 1).to(self.args.device),
        center.permute(0, 2, 1).to(self.args.device),
        center_scores.to(self.args.device),
    ).permute(0, 2, 1)
    score_map = torch.Tensor(self.unorganized_data_to_organized(unorganized_pc, [dense_scores])[0])
    score_map = score_map.squeeze(0)

    # Deliberately omit FPS(1,024), 12-NN averaging, and second interpolation.
    # Retain the official MiniShift image-score rule: mean of top 80 points.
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
        "smoothing_centers": 0,
        "score_path": "first interpolation only; no 1024 FPS, 12-NN average, or second interpolation",
    }


if __name__ == "__main__":
    bench.ROOT = ROOT
    bench.ASSETS = ASSETS
    bench.features_module.Features.compute_anomay_scores = score_without_smoothing
    bench.main(fps_install=native_fps)
