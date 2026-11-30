"""Isolated CUDA pilot; no changes to the Simple3D runner or model."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import median

import cupy as cp
import numpy as np
import torch
from pointnet2_ops import pointnet2_utils

from simple3d_morton_groups import spread

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'pilot_simple3d_fps_far_pruning.cu'
MANIFEST = HERE / ('results/capsule_flashfps_fill_ab_20261123/ordered/'
                   'gpu_kdtree/minishift/capsule/manifest.json')
MODULE = cp.RawModule(code=SOURCE.read_text(), options=('--std=c++17',))


def prepare(x, groups):
    lo, hi = x.min(axis=0), x.max(axis=0)
    q = cp.clip((x-lo)/cp.maximum(hi-lo, cp.float32(1e-20))*1023, 0, 1023).astype(cp.uint32)
    order = cp.argsort(spread(q[:,0]) | spread(q[:,1])<<1 | spread(q[:,2])<<2, kind='stable').astype(cp.int32)
    offsets = (cp.arange(groups+1, dtype=cp.int64)*len(x)//groups).astype(cp.int32)
    ordered = cp.ascontiguousarray(x[order])
    boxes = cp.empty((groups,6), cp.float32)
    MODULE.get_function('far_fps_boxes')((groups,), (128,), (ordered, offsets, np.int32(groups), boxes))
    return ordered, order, offsets, boxes


def choose(x, index, count):
    groups = index[3].shape[0]
    nearest, out = cp.empty(len(x), cp.float32), cp.empty(count, cp.int32)
    work, visits = cp.empty(groups, cp.uint64), cp.empty(groups, cp.int32)
    nt = min(512, 1 << (len(x).bit_length()-1))
    MODULE.get_function('far_fps')((1,), (512,), (*index, x, np.int32(groups), np.int32(len(x)), np.int32(count),
                                                np.int32(nt), nearest, out, work, visits))
    return out, work, visits


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, 1000*(time.perf_counter()-start)


def test(x_torch, n_chosen, groups, repeats):
    x_torch = x_torch.contiguous()
    x = cp.from_dlpack(x_torch[0])
    native = lambda: pointnet2_utils.furthest_point_sample(x_torch, n_chosen)
    ref = native().cpu().numpy()[0]
    index = prepare(x, groups)
    first = choose(x, index, n_chosen)[0].get()
    bad = np.flatnonzero(ref != first)
    if len(bad):
        return dict(groups=groups, same_order=False, first_difference=int(bad[0]),
                    mismatch_count=len(bad), native_at_difference=int(ref[bad[0]]),
                    candidate_at_difference=int(first[bad[0]]))
    measurements = []
    eligible = int((cp.sum(x*x, axis=1)>1e-3).sum())
    for i in range(repeats):
        def original():
            return timed(native)
        def proposed():
            ix, build = timed(lambda: prepare(x, groups))
            output, query = timed(lambda: choose(x, ix, n_chosen))
            return output, build, query
        if i%2:
            output, build, query = proposed()
            run, baseline = original()
        else:
            run, baseline = original()
            output, build, query = proposed()
        out, work, visits = output
        assert np.array_equal(run.cpu().numpy()[0], out.get())
        checks, visited = int(work.sum()), int(visits.sum())
        assert checks <= eligible*(n_chosen-1)
        measurements.append(dict(native_ms=baseline, preparation_ms=build, query_ms=query,
                                 total_ms=build+query, distance_checks=checks,
                                 skipped_group_visits=groups*(n_chosen-1)-visited))
    return dict(groups=groups, same_order=True, eligible_points=eligible,
                native_distance_checks=eligible*(n_chosen-1),
                medians={k:median(row[k] for row in measurements) for k in measurements[0]},
                repeats=measurements)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample', type=int, nargs='+', default=(0,65,129))
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = np.random.default_rng(4)
    # An integer lattice tests tie handling, including the native origin mask.
    lattice = np.indices((8,8,8)).reshape(3,-1).T.astype(np.float32)
    synthetic = [test(torch.from_numpy(a).cuda()[None], 64, 16, 1) for a in
                 (rng.normal(size=(2048,3)).astype(np.float32), lattice)]
    print('synthetic', synthetic, flush=True)
    if not all(row['same_order'] for row in synthetic):
        raise RuntimeError('Synthetic FPS order mismatch')
    paths = json.loads(MANIFEST.read_text())['test']
    results = []
    for i in args.sample:
        points = np.loadtxt(paths[i]['path'], dtype=np.float32)
        for axis in range(3):
            points[:,axis] -= np.mean(points[:,axis])
        assert points.shape == (500000,3)
        generator = torch.Generator(device='cuda').manual_seed(42)
        ids = torch.randperm(len(points), generator=generator, device='cuda')[:len(points)//4].sort().values
        candidates = torch.from_numpy(points).cuda().index_select(0, ids).contiguous()[None]
        result = dict(sample_index=i, candidates=int(candidates.shape[1]), selected=2048, variations=[])
        for g in (128,512):
            row = test(candidates, 2048, g, args.repeats)
            result['variations'].append(row)
            print('sample', i, g, row, flush=True)
        results.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_sha = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (Path(__file__), SOURCE, HERE/'simple3d_morton_groups.py')}
    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),
        synthetic=synthetic, samples=results, source_sha256=source_sha), indent=2)+'\n')


if __name__ == '__main__':
    main()
