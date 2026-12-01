"""GPU KD-tree capsule: remove 12-NN score averaging, keep both interpolations.

Keep the official feature extractor and memory-bank scoring untouched. The
second interpolation uses the first-interpolated scores at 1,024 FPS centers.
"""

from pathlib import Path

import torch

import measure_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/capsule_gpu_kdtree_no_12nn_smoothing_20261201"
ASSETS = Path("/home/test/simple3d-capsule-no-12nn-smoothing-20261201")


def score_without_12nn_average(
    self, patch, mask, label, path, unorganized_pc, unorganized_pc_no_zeros, center
):
    if self.args.dataset != "minishift" or not self.args.use_LFSA or self.args.vis_save:
        raise ValueError("This ablation is scoped to MiniShift LFSA without visualization")

    # Official normal-bank score for each of the 4,096 feature centers.
    distances = torch.cdist(patch, self.patch_lib)
    center_scores = torch.min(distances, dim=1).values.reshape(1, 1, patch.shape[0])

    # Official first interpolation: feature centers -> all original points.
    dense_first = bench.features_module.interpolating_points_chunked(
        unorganized_pc_no_zeros.permute(0, 2, 1).to(self.args.device),
        center.permute(0, 2, 1).to(self.args.device),
        center_scores.to(self.args.device),
    ).permute(0, 2, 1)

    # Keep native FPS(1,024). Use the first-interpolated score at each selected
    # center directly, instead of averaging its 12 neighboring point scores.
    smooth_centers, center_idx = bench.features_module.fps(
        unorganized_pc_no_zeros.contiguous(), 1024
    )
    selected_scores = torch.gather(
        dense_first.squeeze(-1), 1, center_idx.long()
    ).unsqueeze(1)

    # Official second 3-NN interpolation: 1,024 selected scores -> dense map.
    dense_second = bench.features_module.interpolating_points_chunked(
        unorganized_pc_no_zeros.permute(0, 2, 1).to(self.args.device),
        smooth_centers.permute(0, 2, 1).to(self.args.device),
        selected_scores.to(self.args.device),
    ).permute(0, 2, 1)
    score_map = torch.Tensor(
        self.unorganized_data_to_organized(unorganized_pc, [dense_second])[0]
    ).squeeze(0)

    # Keep the official MiniShift object score: mean of the highest 80 points.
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
        "second_interpolation_centers": 1024,
        "score_path": "first interpolation -> FPS(1024) -> direct score gather -> second interpolation; no 12-NN mean",
    }


if __name__ == "__main__":
    bench.ROOT = ROOT
    bench.ASSETS = ASSETS
    bench.features_module.Features.compute_anomay_scores = score_without_12nn_average
    bench.main(fps_install=native_fps)
