"""Keep the same 256 FPS centers and fill empty 3D grid cells first."""
import torch

from simple3d_flashfps_random25_feature50 import install as install_reference

GRID = 12
CANDIDATE_SEED = 42
CELL_SEED = 43
FALLBACK_SEED = 44


def install(native_fps):
    reference, metadata = install_reference(native_fps)
    cache = {}

    def select(xyz, count):
        ordered = reference(xyz, count)
        if count == 4096:
            return ordered
        if count != 1024 or xyz.shape != (1, 500000, 3):
            raise RuntimeError(f'Unexpected smoothing FPS input: {xyz.shape}, {count}')
        key = (xyz.device, xyz.shape[1])
        if key not in cache:
            generator = torch.Generator(device=xyz.device).manual_seed(CANDIDATE_SEED)
            candidates = torch.randperm(xyz.shape[1], device=xyz.device, generator=generator)[:xyz.shape[1]//4].sort().values
            cache[key] = candidates
        candidates = cache[key]
        direct = ordered[:, :256].long()
        used = torch.zeros(candidates.numel(), dtype=torch.bool, device=xyz.device)
        positions = torch.searchsorted(candidates, direct[0])
        assert torch.equal(candidates[positions], direct[0])
        used[positions] = True

        points = xyz[0]
        low, high = points.amin(0), points.amax(0)
        def bins(indices):
            coord = torch.floor((points[indices]-low)/(high-low).clamp_min(1e-12)*GRID).long().clamp(0,GRID-1)
            return (coord[:,0]*GRID+coord[:,1])*GRID+coord[:,2]
        candidate_bins = bins(candidates)
        occupied = torch.zeros(GRID**3, dtype=torch.bool, device=xyz.device)
        occupied[bins(direct[0])] = True
        eligible = ~used & ~occupied[candidate_bins]
        eligible_pos = torch.nonzero(eligible).flatten()
        eligible_bins = candidate_bins[eligible_pos]
        generator = torch.Generator(device=xyz.device).manual_seed(CELL_SEED)
        shuffled = eligible_pos[torch.randperm(len(eligible_pos), device=xyz.device, generator=generator)]
        cell_order = torch.argsort(candidate_bins[shuffled], stable=True)
        grouped = shuffled[cell_order]
        groups = candidate_bins[grouped]
        first = torch.cat((torch.ones(1, dtype=torch.bool, device=xyz.device), groups[1:] != groups[:-1]))
        one_per_empty_cell = grouped[first]
        if len(one_per_empty_cell) > 768:
            generator = torch.Generator(device=xyz.device).manual_seed(FALLBACK_SEED)
            perm = torch.randperm(len(one_per_empty_cell), device=xyz.device, generator=generator)
            one_per_empty_cell = one_per_empty_cell[perm[:768]]
        used[one_per_empty_cell] = True
        if len(one_per_empty_cell) < 768:
            generator = torch.Generator(device=xyz.device).manual_seed(FALLBACK_SEED)
            remaining = torch.nonzero(~used).flatten()
            perm = torch.randperm(len(remaining), device=xyz.device, generator=generator)
            fill_pos = torch.cat((one_per_empty_cell, remaining[perm[:768-len(one_per_empty_cell)]]))
        else:
            fill_pos = one_per_empty_cell
        result = torch.cat((direct, candidates[fill_pos][None]), 1).to(torch.int32).contiguous()
        assert torch.equal(result[:, :256], ordered[:, :256])
        assert result.unique().numel() == 1024
        return result

    metadata.update(smoothing_fill='one candidate per empty 12x12x12 voxel first',
                    smoothing_fill_count=768, grid=GRID,
                    cell_seed=CELL_SEED, fallback_seed=FALLBACK_SEED)
    return select, metadata
