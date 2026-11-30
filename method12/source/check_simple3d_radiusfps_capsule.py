"""Check RadiusFPS pilot against native PointNet2 on real MiniShift capsule clouds."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from pointnet2_ops import pointnet2_utils

from simple3d_radiusfps import radius_fps


HERE = Path(__file__).resolve().parent
ROOT = HERE / 'results/radiusfps_capsule_pilot_20261130'
DATA = Path('/home/test/data/MiniShift/capsule/test/good')


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    source_hash = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (Path(__file__), HERE/'simple3d_radiusfps.py', HERE/'simple3d_radiusfps.cu')}
    rows = []
    for name in ('0.txt', '1.txt'):
        path = DATA/name
        cloud = torch.from_numpy(np.loadtxt(path, dtype=np.float32)).unsqueeze(0).cuda().contiguous()
        assert cloud.shape[2] == 3
        for count in (64, 256, 1024):
            native, native_ms = timed(lambda: pointnet2_utils.furthest_point_sample(cloud, count))
            candidate, candidate_ms = timed(lambda: radius_fps(cloud, count))
            first_diff = torch.nonzero(native != candidate)
            row = dict(file=name, points=cloud.shape[1], count=count,
                       native_ms=native_ms, radius_ms=candidate_ms,
                       identical=not bool(first_diff.numel()),
                       first_mismatch=(int(first_diff[0,1]) if first_diff.numel() else None),
                       same_selected_set=bool(torch.equal(native.sort().values,
                                                          candidate.sort().values)))
            rows.append(row)
            print(json.dumps(row), flush=True)
    output = dict(status='complete', data_root=str(DATA), source_sha256=source_hash,
                  device=torch.cuda.get_device_name(),
                  implementation='paper-derived pilot, not official RadiusFPS-G', rows=rows)
    dest = ROOT/'equivalence_timing.json'
    if dest.exists():
        raise RuntimeError(f'Result exists: {dest}')
    dest.write_text(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
