"""Run MiniShift capsule with fixed hybrid bank and cached smoothing centers."""
import hashlib
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/capsule_smoothing_cache_20261129'
ASSETS=Path('/home/test/simple3d-capsule-smoothing-cache-20261129')
BASE=HERE/'results/capsule_smoothing_repeated_ab_20261128/round1/original/gpu_kdtree/minishift/capsule'


def main():
    if '--mode' in sys.argv:
        import measure_simple3d_capsule_flashfps_smooth_original as worker
        from simple3d_smoothing_cache_prefix import install
        worker.ROOT,worker.ASSETS=ROOT,ASSETS
        worker.main(fps_install=install)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing cache run preserved')
    bench.ROOT=ROOT
    sources=[Path(__file__),HERE/'run_simple3d_smoothing_cache_prefix.sh',
             HERE/'simple3d_smoothing_cache_prefix.py',HERE/'check_simple3d_fps_prefix.py',
             HERE/'measure_simple3d_capsule_flashfps_smooth_original.py',
             HERE/'simple3d_flashfps_random25_feature50.py']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    try:
        prefix=bench.load(ROOT/'prefix_check.json')
        assert prefix['all_exact_prefix_equal'] is True
        assert prefix['all_hybrid_prefix_equal'] is False
        bench.state(status='preflight',completed_jobs=0,target_jobs=1)
        bench.run(bench.ITEM,smoke=True,worker=Path(__file__))
        result=bench.run(bench.ITEM,worker=Path(__file__))
        leaf=ROOT/'gpu_kdtree/minishift/capsule'
        env=bench.load(leaf/'environment.json')
        assert bench.load(leaf/'manifest.json')==bench.load(BASE/'manifest.json')
        assert (result['train_count'],result['test_count'])==(54,130)
        assert env['fresh_fit'] is False and env['fps']['smoothing_cache_per_sample'] is True
        assert env['memory_bank']['sha256']==bench.load(BASE/'environment.json')['memory_bank']['sha256']
        assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        bench.atomic(ROOT/'verification.json',dict(status='verified',source_sha256=hashes,
            prefix_check=prefix,memory_bank=env['memory_bank'],fps=env['fps']))
        bench.state(status='complete_verified',completed_jobs=1,target_jobs=1)
    except BaseException:
        bench.state(status='failed',error=traceback.format_exc())
        raise


if __name__=='__main__':
    main()
