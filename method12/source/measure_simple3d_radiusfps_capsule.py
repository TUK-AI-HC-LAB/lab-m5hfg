"""Single-category end-to-end Simple3D evaluation; only smoothing FPS changed."""
from pathlib import Path
import measure_simple3d_smoothing_cache_all as worker
from simple3d_radiusfps import install

worker.ROOT = worker.common.HERE / 'results/radiusfps_capsule_pilot_20261130/e2e'
worker.ASSETS = Path('/home/test/simple3d-radiusfps-capsule-20261130')
worker.install = install

if __name__ == '__main__':
    worker.main()
