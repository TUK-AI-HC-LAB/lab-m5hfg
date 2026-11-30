"""One-category smoothing-center voxel-fill ablation with the fixed bank."""
import hashlib
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

ROOT = bench.HERE/'results/capsule_smoothing_voxel_fill_20261128'
ASSETS = Path('/home/test/simple3d-capsule-smoothing-voxel-fill-20261128')
BASE = bench.HERE/'results/capsule_gpu_kdtree_flashfps_random25_feature50_20261111/gpu_kdtree/minishift/capsule'


def main():
    if '--mode' in sys.argv:
        import measure_simple3d_capsule_flashfps_smooth_original as worker
        from simple3d_smoothing_voxel_fill import install
        worker.ROOT, worker.ASSETS = ROOT, ASSETS
        worker.main(fps_install=install)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing run preserved')
    bench.ROOT = ROOT
    runner = Path(__file__).resolve()
    sources = [runner,bench.HERE/'run_simple3d_smoothing_voxel_fill.sh',
               bench.HERE/'simple3d_smoothing_voxel_fill.py',
               bench.HERE/'measure_simple3d_capsule_flashfps_smooth_original.py']
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    try:
        bench.state(status='preflight',completed_jobs=0,target_jobs=1)
        bench.run(bench.ITEM,smoke=True,worker=runner)
        result = bench.run(bench.ITEM,worker=runner)
        leaf = ROOT/'gpu_kdtree/minishift/capsule'
        env = bench.load(leaf/'environment.json')
        assert bench.load(leaf/'manifest.json') == bench.load(BASE/'manifest.json')
        assert result['test_count'] == 130 and result['train_count'] == 54
        assert env['fresh_fit'] is False and env['fps']['grid'] == 12
        assert env['memory_bank']['sha256'] == hashlib.sha256(Path(env['memory_bank']['path']).read_bytes()).hexdigest()
        assert hashes == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        bench.atomic(ROOT/'verification.json',dict(status='verified',source_sha256=hashes,
                     memory_bank=env['memory_bank'],fps=env['fps']))
        bench.state(status='complete_verified',completed_jobs=1)
    except BaseException:
        bench.state(status='failed',error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
