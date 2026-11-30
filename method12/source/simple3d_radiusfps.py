"""Isolated paper-derived RadiusFPS pilot for Simple3D smoothing FPS (1024).

This is NOT the unpublished authors' RadiusFPS-G implementation. It uses the
paper's spherical voxel bound and coordinate skip with a simple two-kernel
per-iteration CUDA schedule. It is an experimental alternative, not a replacement
for the repository's native FPS unless the caller explicitly installs it.
"""
from pathlib import Path
import math

import cupy as cp
import torch

SOURCE = Path(__file__).with_suffix('.cu')
MODULE = cp.RawModule(code=SOURCE.read_text(), options=('--std=c++17', '--fmad=false'))
UPDATE = MODULE.get_function('update_voxels')
SELECT = MODULE.get_function('select_point')


def radius_fps(xyz, count, resolution=16):
    if xyz.ndim != 3 or xyz.shape[0] != 1 or xyz.shape[2] != 3:
        raise ValueError(f'Expected [1,N,3], got {xyz.shape}')
    if not xyz.is_cuda or xyz.dtype != torch.float32 or not xyz.is_contiguous():
        raise ValueError('Expected contiguous CUDA float32 point cloud')
    points = cp.from_dlpack(xyz[0])
    n = points.shape[0]
    low = cp.min(points, axis=0)
    extent = cp.max(points, axis=0) - low
    side = float(cp.max(extent).get()) * (1.0 + 1.0e-4) / resolution
    if side <= 0:
        raise ValueError('Degenerate cloud')
    coordinate = cp.clip(cp.floor((points-low)/side).astype(cp.int32), 0, resolution-1)
    key = coordinate[:, 2]*resolution*resolution + coordinate[:, 1]*resolution + coordinate[:, 0]
    order = cp.argsort(key).astype(cp.int32)
    active, starts, counts = cp.unique(key[order], return_index=True, return_counts=True)
    k = active.size
    starts = starts.astype(cp.int32)
    counts = counts.astype(cp.int32)
    centers = cp.stack((
        low[0] + (active % resolution + 0.5)*side,
        low[1] + ((active//resolution) % resolution + 0.5)*side,
        low[2] + (active//(resolution*resolution) + 0.5)*side,
    ), axis=1).astype(cp.float32).ravel()
    d2 = cp.full(n, cp.inf, dtype=cp.float32)
    vmax = cp.zeros(k, dtype=cp.float32)
    chosen = cp.empty(count, dtype=cp.int32)
    chosen[0] = 0
    radius = cp.float32(math.sqrt(3.0)*side/2.0)
    flat = points.ravel()
    grid = (int(k),)
    block = (256,)
    for j in range(count):
        if j:
            SELECT((1,), block, (d2, vmax, order, starts, counts, cp.int32(k), chosen, cp.int32(j)))
        if j+1 < count:
            UPDATE(grid, block, (flat, order, starts, counts, centers, d2, vmax,
                                 chosen, cp.int32(j), cp.int32(k), radius, cp.int32(j == 0)))
    return torch.utils.dlpack.from_dlpack(chosen)[None].contiguous()


def install(native_fps):
    from simple3d_shapenet_hybrid_fps import install as install_hybrid
    hybrid, metadata = install_hybrid(native_fps, 'hybrid')
    def sample(xyz, count):
        if count == 1024:
            return radius_fps(xyz, count)
        return hybrid(xyz, count)
    metadata.update(implementation='paper-derived pilot, not official RadiusFPS-G',
                    voxel_resolution=16,
                    smoothing_sampler='RadiusFPS spherical voxel pruning plus point skip')
    return sample, metadata
