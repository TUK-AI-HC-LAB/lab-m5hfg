"""Reuse the first 1,024 ordered feature-sampling points for score smoothing."""
import torch
from simple3d_flashfps_random25_feature50 import install as install_reference


def install(native_fps):
    reference, metadata = install_reference(native_fps)
    pending = {}

    def select(xyz, count):
        if count == 4096:
            result = reference(xyz,count)
            pending.clear()
            pending.update(ptr=xyz.data_ptr(),device=xyz.device,shape=tuple(xyz.shape),
                           prefix=result[:,:1024].contiguous())
            return result
        if count != 1024 or xyz.shape != (1,500000,3):
            raise RuntimeError(f'Unexpected FPS request: {xyz.shape}, {count}')
        if (pending.get('ptr') != xyz.data_ptr() or pending.get('device') != xyz.device
                or pending.get('shape') != tuple(xyz.shape)):
            raise RuntimeError('Smoothing FPS cache must match current feature-sampling cloud')
        prefix=pending.pop('prefix')
        pending.clear()
        assert prefix.shape==(1,1024) and prefix.dtype==torch.int32
        assert prefix.unique().numel()==1024
        return prefix

    metadata.update(smoothing_sampler='cached first 1024 indices of hybrid feature sampler',
                    smoothing_native_fps_count=0, smoothing_cache_per_sample=True,
                    smoothing_cache_source_count=4096)
    return select,metadata
