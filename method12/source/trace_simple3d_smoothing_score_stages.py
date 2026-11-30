"""Replay three capsule cases to isolate smoothing-center score changes.

Uses the exact saved bank and original scoring operations, without modifying the
official checkout. Verifies replayed final maps against both saved evaluations.
"""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = Path('/mnt/c/Users/test/Desktop/Codex/Project/Simple3D-official-compatible-20261104')
sys.path[:0] = [str(HERE), str(REPO)]

import numpy as np
import torch
from pointnet2_ops import pointnet2_utils as ops
import feature_extractors.features as features_module
import measure_simple3d_capsule_flashfps_smooth_original as worker
from patchcore_runner import PatchCore
from simple3d_flashfps_smoothing_random_fill import install as random_install
from simple3d_smoothing_voxel_fill import install as voxel_install

ROOT = HERE/'results'
RANDOM = ROOT/'capsule_smoothing_repeated_ab_20261128/round1/random/gpu_kdtree/minishift/capsule'
VOXEL = ROOT/'capsule_smoothing_voxel_fill_20261128/gpu_kdtree/minishift/capsule'
OUT = ROOT/'capsule_smoothing_stage_trace_20261128'
CASES = (4, 125, 129)


def read_rows(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def stats(values, labels):
    values = values.flatten()
    top = np.argpartition(values, -80)[-80:]
    result = dict(mean=float(values.mean()), maximum=float(values.max()),
                  top80_mean=float(values[top].mean()),
                  top80_defect=int(labels[top].sum()))
    if labels.any():
        result.update(defect_mean=float(values[labels].mean()),
                      defect_p95=float(np.percentile(values[labels], 95)),
                      normal_mean=float(values[~labels].mean()),
                      normal_p95=float(np.percentile(values[~labels], 95)))
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args = SimpleNamespace(dataset='minishift', device='cuda:0', num_group=4096,
                           group_size=128, max_nn=40, use_LFSA=True,
                           use_MSND=True, num_MSND=2, feature='FPFH',
                           level='ALL', vis_save=False)
    model = PatchCore(args=args)
    loader = model.get_dataloader('minishift', 'test', 'capsule', 'ALL')
    random_rows, voxel_rows = read_rows(RANDOM/'test_timings.csv'), read_rows(VOXEL/'test_timings.csv')
    random_assets = Path(json.loads((RANDOM/'summary.json').read_text())['raw_assets'])
    voxel_assets = Path(json.loads((VOXEL/'summary.json').read_text())['raw_assets'])
    original_fps = ops.furthest_point_sample
    random_select, _ = random_install(original_fps)
    voxel_select, _ = voxel_install(original_fps)
    worker.observed = lambda _name, function, _device, _detail: function()
    worker.retain_fps_neighbors = False
    import simple3d_gpu_kdtree as backend
    backend.install(worker)
    model.method.patch_lib = torch.load(worker.BANK, map_location='cuda:0', weights_only=True)
    findings = []
    with torch.inference_mode():
        for case in CASES:
            point_cloud, ground_truth, label, path = loader.dataset[case]
            assert path == random_rows[case]['path'] == voxel_rows[case]['path']
            points = torch.from_numpy(point_cloud)[None]
            labels = ground_truth.flatten().numpy().astype(bool)
            feature_select = random_select
            ops.furthest_point_sample = lambda xyz, count: feature_select(xyz, count)
            features, raw, dense, centers = model.method.get_features(points)
            sparse_distance = torch.cdist(features, model.method.patch_lib).min(dim=1).values
            first = features_module.interpolating_points_chunked(
                dense.permute(0, 2, 1).to('cuda:0'), centers.permute(0, 2, 1).to('cuda:0'),
                sparse_distance.reshape(1, 1, -1)).permute(0, 2, 1)
            first_cpu = torch.Tensor(model.method.unorganized_data_to_organized(raw, [first])[0])
            first_values = first_cpu.flatten().numpy().copy()
            for variant, select, assets, row in (
                    ('random', random_select, random_assets, random_rows[case]),
                    ('voxel', voxel_select, voxel_assets, voxel_rows[case])):
                ops.furthest_point_sample = lambda xyz, count: select(xyz, count)
                smooth_centers, center_idx = features_module.fps(dense.contiguous(), 1024)
                knn = features_module.KNN(k=12, transpose_mode=True)
                _, neighbor_idx = knn(dense, smooth_centers)
                gathered = first_cpu.reshape(-1, 1)[neighbor_idx.flatten().to(first_cpu.device)]
                neighborhood = gathered.reshape(1, 1024, 12, 1)
                aggregated = neighborhood.mean(dim=-2).reshape(1, 1, -1)
                second = features_module.interpolating_points_chunked(
                    dense.permute(0, 2, 1).cuda(), smooth_centers.permute(0, 2, 1).cuda(),
                    aggregated.cuda()).permute(0, 2, 1)
                final = torch.Tensor(model.method.unorganized_data_to_organized(raw, [second])[0]).flatten().numpy()
                with np.load(assets/f'{case:05d}.npz') as saved:
                    match = float(np.max(np.abs(saved['scores'] - final)))
                if match > 1e-4:
                    raise AssertionError(f'{case} {variant}: replay mismatch {match}')
                aggregate_values = aggregated.flatten().numpy()
                center_indices = center_idx.flatten().cpu().numpy()
                result = dict(case=case, label=int(label), path=path, variant=variant,
                    replay_max_abs_error=match,
                    object_score=float(final[np.argpartition(final, -80)[-80:]].mean()),
                    original_object_score=float(row['object_score']),
                    center_prefix_sha256=__import__('hashlib').sha256(center_indices[:256].tobytes()).hexdigest(),
                    selected_center_first_score_mean=float(first_values[center_indices].mean()),
                    selected_center_first_score_p95=float(np.percentile(first_values[center_indices],95)),
                    smooth_aggregate_mean=float(aggregate_values.mean()),
                    smooth_aggregate_p95=float(np.percentile(aggregate_values,95)),
                    smooth_aggregate_max=float(aggregate_values.max()),
                    first=stats(first_values,labels), final=stats(final,labels))
                if abs(result['object_score'] - result['original_object_score']) > 1e-4:
                    raise AssertionError(f'{case} {variant}: object score mismatch')
                findings.append(result)
                print(f'{case} {variant}: score={result["object_score"]:.4f} replay_error={match:.6g}',flush=True)
    ops.furthest_point_sample = original_fps
    (OUT/'trace.json').write_text(json.dumps(findings, indent=2))


if __name__ == '__main__':
    main()
