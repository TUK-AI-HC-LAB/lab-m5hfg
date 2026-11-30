"""Gated end-to-end capsule comparison; use fresh banks and prior score audit."""
import os
import sys
import traceback
from pathlib import Path
import run_simple3d_step_radix_e2e as e2e
from pilot_simple3d_morton_aabb import ROOT as PILOT, box, box_builder, aabb_code, OPTS

bench=e2e.bench
ROOT=bench.HERE/'results/morton_aabb_capsule_e2e'
LEAF=Path('gpu_kdtree/minishift/capsule')
e2e.ROOT=ROOT
e2e.ASSETS=Path('/home/test/simple3d-morton-aabb-capsule-e2e')


def worker():
    import cupy as cp
    import measure_simple3d_capsule_step as ops
    from pilot_simple3d_step_radix import kernel
    from pilot_simple3d_step_no_boundsort import search
    v=os.environ['SIMPLE3D_AABB_VARIANT']
    assert v in ('lloyd','aabb')
    # Reuse the same detector, timing, and score output pipeline for both arms.
    # The historical helper's directory labels baseline/radix are aliases here.
    os.environ['SIMPLE3D_RADIX_VARIANT']='baseline' if v=='lloyd' else 'radix'
    if v=='lloyd':
        fn=kernel()
        ops.step_search=lambda x,index,p:search(fn,x,index,p)
    else:
        fn=cp.RawKernel(aabb_code(kernel().code),'search',options=OPTS)
        builder=box_builder()
        ops.indexing=lambda x,p,it:box(x,p,builder)
        ops.step_search=lambda x,index,p:search(fn,x,index,p)
        # Avoid the historical radix worker replacing this kernel. Its module-
        # local import is intentionally limited to this experimental process.
        import pilot_simple3d_step_radix as radix
        radix.kernel=lambda:fn
    e2e.worker()
    folder=ROOT/'capsule'/os.environ['SIMPLE3D_RADIX_VARIANT']/'step'/LEAF
    bench.atomic(folder/'variant.json',dict(variant=v,query='shared Radix120NN with sphere or AABB bound',
        index='Lloyd50 spheres' if v=='lloyd' else 'Morton AABB, no Lloyd updates',
        fixed='FlashFPS hybrid; FPFH40/80/120; selective Top3 at4096; full-sort1024; aggregation128; smoothing12'))


def main():
    if '--mode' in sys.argv:return worker()
    assert bench.load(PILOT/'summary.json')['pass_gate']
    if (ROOT/'progress.json').exists():raise RuntimeError('Existing outputs preserved')
    sources=[Path(__file__),*(bench.HERE/n for n in ('run_simple3d_morton_aabb_e2e.sh',
        'pilot_simple3d_morton_aabb.py','simple3d_morton_groups.py','measure_simple3d_capsule_step.py',
        'simple3d_step_index.cu','pilot_simple3d_step_radix.py','run_simple3d_step_radix_e2e.py',
        'run_simple3d_capsule_step_flashfps.py','measure_simple3d_capsule_flashfps.py'))]
    def hashes():return {p.name:bench.sha(p) for p in sources}
    snapshot=hashes()
    save=bench.state
    local=dict(controller_pid=os.getpid(),finished=0,planned=2)
    def update(**kw):
        local.update(kw);old=bench.ROOT;bench.ROOT=ROOT
        try:save(**local)
        finally:bench.ROOT=old
    bench.state=update
    update(status='starting')
    bench.atomic(ROOT/'plan.json',dict(variants={'baseline':'lloyd_radix','radix':'morton_aabb_radix'},
        note='Prior helper directory aliases; changed only index construction and corresponding query bound',
        hypothesis='Identical scores with faster build+query and total inference',
        train=54,test=130,source_sha256=snapshot,
        caveat='Legacy stage detail string says Lloyd50 in both arms; variant.json is authoritative'))
    try:
        for i,v in enumerate(('lloyd','aabb')):
            os.environ['SIMPLE3D_AABB_VARIANT']=v
            bench.ROOT=ROOT/'capsule'/('baseline' if i==0 else 'radix')/'step'
            update(variant=v,finished=i)
            bench.run(dict(mode='gpu_kdtree',dataset='minishift',category='capsule'),worker=Path(__file__).resolve())
        update(status='verifying',finished=2)
        pair=e2e.compare('minishift','capsule',54,130)
        assert hashes()==snapshot
        bench.atomic(ROOT/'verification.json',pair)
        assert pair['bank_equal'] and pair['metrics_equal'] and pair['point_changes']==0 and pair['max_object_delta']==0
        update(status='complete_verified',phase='complete')
    except BaseException:
        update(status='failed',error=traceback.format_exc())
        raise


if __name__=='__main__':main()
