"""Pilot exact FPS with permanent skip of provably redundant distance updates."""
import argparse
import hashlib
import json
from statistics import median
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from pointnet2_ops import pointnet2_utils

from pilot_simple3d_fps_far_pruning import HERE, MANIFEST, prepare, timed

SOURCE = HERE / 'pilot_simple3d_fps_skip_updates.cu'
KERNEL = cp.RawKernel(SOURCE.read_text(), 'fps_skip_updates', options=('--std=c++17',))


def choose(x, index, count):
    groups = index[3].shape[0]
    nearest = cp.empty(len(x), cp.float32)
    out = cp.empty(count, cp.int32)
    updates = cp.empty(groups, cp.int32)
    nt = min(512, 1 << (len(x).bit_length()-1))
    KERNEL((1,), (512,), (*index, x, np.int32(groups), np.int32(len(x)), np.int32(count),
                         np.int32(nt), nearest, out, updates))
    return out, updates


def compare(x_torch, count, groups, repeats):
    x_torch = x_torch.contiguous()
    x = cp.from_dlpack(x_torch[0])
    native = lambda: pointnet2_utils.furthest_point_sample(x_torch, count)
    reference = native().cpu().numpy()[0]
    index = prepare(x, groups)
    candidate = choose(x, index, count)[0].get()
    if not np.array_equal(candidate, reference):
        mismatch = np.flatnonzero(candidate != reference)
        return dict(groups=groups, same_order=False, first_difference=int(mismatch[0]),
                    mismatch_count=len(mismatch))
    rows = []
    def measured_candidate():
        ix, setup = timed(lambda: prepare(x, groups))
        result, query = timed(lambda: choose(x, ix, count))
        return result, setup, query
    for i in range(repeats):
        if i % 2:
            result, setup, query = measured_candidate()
            baseline, original = timed(native)
        else:
            baseline, original = timed(native)
            result, setup, query = measured_candidate()
        out, updates = result
        assert np.array_equal(out.get(), baseline.cpu().numpy()[0])
        # Count the kernel's eligible distances per group, outside timed regions.
        p = index[0]
        eligible = (p[:,0]*p[:,0]+p[:,1]*p[:,1]+p[:,2]*p[:,2]) > 1e-3
        summed = cp.concatenate((cp.zeros(1, cp.int64), cp.cumsum(eligible, dtype=cp.int64)))
        pop = cp.diff(summed[index[2]])
        native_checks = int(pop.sum())*(count-1)
        checks = int((pop*updates).sum())
        skips = groups*(count-1)-int(updates.sum())
        assert 0 <= checks <= native_checks and skips >= 0
        rows.append(dict(native_ms=original, preparation_ms=setup, query_ms=query,
                         total_ms=setup+query, native_distance_checks=native_checks,
                         distance_checks=checks, skipped_group_updates=skips))
    return dict(groups=groups, same_order=True,
                medians={k:median(row[k] for row in rows) for k in rows[0]}, repeats=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = np.random.default_rng(4)
    lattice = np.indices((8,8,8)).reshape(3,-1).T.astype(np.float32)
    synthetic = [compare(torch.from_numpy(a).cuda()[None],64,16,2) for a in
                 (rng.normal(size=(2048,3)).astype(np.float32), lattice)]
    assert all(s['same_order'] for s in synthetic), synthetic
    print('Synthetic (random and tied lattice) passed.', flush=True)
    paths = json.loads(MANIFEST.read_text())['test']
    results = []
    for i in (0,65,129):
        points = np.loadtxt(paths[i]['path'], dtype=np.float32)
        for axis in range(3):
            points[:,axis] -= np.mean(points[:,axis])
        assert points.shape == (500000,3)
        gen = torch.Generator(device='cuda').manual_seed(42)
        ids = torch.randperm(len(points), generator=gen, device='cuda')[:len(points)//4].sort().values
        candidates = torch.from_numpy(points).cuda().index_select(0, ids).contiguous()[None]
        variations = []
        for g in (32,128,512):
            row = compare(candidates,2048,g,args.repeats)
            variations.append(row)
            print(i, g, row.get('medians', row), flush=True)
        results.append(dict(sample_index=i,candidates=int(candidates.shape[1]),
                            selected=2048,variations=variations))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (Path(__file__), SOURCE, HERE/'pilot_simple3d_fps_far_pruning.py',
               HERE/'pilot_simple3d_fps_far_pruning.cu', HERE/'simple3d_morton_groups.py',
               HERE/'run_simple3d_fps_skip_updates_pilot.sh')}
    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), synthetic=synthetic,
        samples=results, source_sha256=hashes), indent=2)+'\n')


if __name__ == '__main__':
    main()
