"""Reuse the prefix of the all-category hybrid 4,096-point feature sampler."""
import torch
from simple3d_shapenet_hybrid_fps import install as install_hybrid


def install(native_fps):
    reference,metadata=install_hybrid(native_fps,'hybrid')
    pending={}

    def sample(xyz,count):
        if count==4096:
            result=reference(xyz,count)
            pending.clear()
            pending.update(pointer=xyz.data_ptr(),shape=tuple(xyz.shape),device=xyz.device,
                           prefix=result[:,:1024].contiguous())
            return result
        if count!=1024 or xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3:
            raise RuntimeError(f'Unexpected smoothing FPS request: {xyz.shape}, {count}')
        if (pending.get('pointer')!=xyz.data_ptr() or pending.get('shape')!=tuple(xyz.shape)
                or pending.get('device')!=xyz.device):
            raise RuntimeError('Cached smoothing prefix does not belong to current point cloud')
        prefix=pending.pop('prefix')
        pending.clear()
        assert prefix.shape==(1,1024) and prefix.dtype==torch.int32
        assert prefix.unique().numel()==1024
        return prefix

    metadata.update(smoothing_exact=0,smoothing_sampler='prefix of hybrid feature 4096',
                    smoothing_cache_per_sample=True,smoothing_cache_source_count=4096)
    return sample,metadata
