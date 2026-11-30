"""Reuse the verified W46 worker with only the smoothing sampler replaced."""
from pathlib import Path
import measure_simple3d_smoothing_cache_all as worker
from simple3d_smoothing_fps_within_feature4096 import install

worker.ROOT=worker.common.HERE/'results/smoothing_feature4096_fps1024_20261129'
worker.ASSETS=Path('/home/test/simple3d-smoothing-feature4096-fps1024-20261129')
worker.install=install

if __name__=='__main__':worker.main()
