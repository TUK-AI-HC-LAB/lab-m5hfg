"""One pass of the same-bank capsule A/B benchmark; selected by environment."""
import os
from pathlib import Path

import measure_simple3d_smoothing_cache_all as worker
from simple3d_shapenet_hybrid_fps import install as install_hybrid
from simple3d_radiusfps import install as install_radius

variant = os.environ['SIMPLE3D_RADIUS_AB_VARIANT']
repeat = int(os.environ['SIMPLE3D_RADIUS_AB_REPEAT'])
if variant not in ('native', 'radius') or repeat not in (1, 2):
    raise ValueError((variant, repeat))
label = f'run_{repeat:02d}_{variant}'
worker.ROOT = worker.common.HERE/'results/radiusfps_repeated_ab_capsule_20261130'/label
worker.ASSETS = Path('/home/test/simple3d-radiusfps-repeated-ab-capsule-20261130')/label
worker.install = (lambda fps: install_hybrid(fps, 'hybrid')) if variant == 'native' else install_radius

if __name__ == '__main__':
    worker.main()
