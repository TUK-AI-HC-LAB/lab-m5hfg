"""Select smoothing centers by FPS on the existing 4,096 feature centers.

The feature-center selection remains exactly the W46 hybrid sampler. This
changes only the later 1,024-point smoothing-center selection.
"""
import torch
from simple3d_shapenet_hybrid_fps import install as install_hybrid


def install(native_fps):
    hybrid,metadata=install_hybrid(native_fps,'hybrid')
    pending={}

    def sample(xyz,count):
        if count==4096:
            feature_indices=hybrid(xyz,count)
            pending.clear()
            pending.update(pointer=xyz.data_ptr(),shape=tuple(xyz.shape),device=xyz.device,
                           indices=feature_indices)
            return feature_indices
        if count!=1024 or xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3:
            raise RuntimeError(f'Unexpected smoothing FPS request: {tuple(xyz.shape)}, {count}')
        if (pending.get('pointer')!=xyz.data_ptr() or pending.get('shape')!=tuple(xyz.shape)
                or pending.get('device')!=xyz.device):
            raise RuntimeError('Cached feature centers do not belong to current point cloud')
        feature_indices=pending.pop('indices').long()
        pending.clear()
        subset=torch.gather(xyz,1,feature_indices.unsqueeze(-1).expand(-1,-1,3)).contiguous()
        subset_indices=native_fps(subset,1024).long()
        selected=torch.gather(feature_indices,1,subset_indices).to(torch.int32).contiguous()
        assert selected.shape==(1,1024) and selected.unique().numel()==1024
        return selected

    metadata.update(smoothing_exact=1024,smoothing_sampler='native FPS 1024 within hybrid feature 4096',
                    smoothing_source_count=4096,smoothing_cache_per_sample=True)
    return sample,metadata
