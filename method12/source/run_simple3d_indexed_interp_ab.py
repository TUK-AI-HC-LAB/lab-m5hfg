"""Capsule A/B changing only first 4096-center interpolation in the fastest pipeline."""
import os
import subprocess
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench
import run_simple3d_fps_skip_updates_e2e as checks

ROOT = bench.HERE/'results/capsule_indexed_interp_ab_20261124'
ASSETS = Path('/home/test/simple3d-capsule-indexed-interp-ab-20261124')
NEST = Path('capsule/radix/step')
LEAF = NEST / checks.LEAF
ARMS = ('native','skip')


def worker():
    import cupy as cp
    import torch
    import run_simple3d_morton_aabb_e2e as morton
    import simple3d_shapenet_hybrid_fps as hybrid
    from pilot_simple3d_fps_skip_updates import choose, prepare

    arm = os.environ['SIMPLE3D_INDEXED_INTERP_ARM']
    os.environ['SIMPLE3D_AABB_VARIANT'] = 'aabb'
    morton.ROOT = morton.e2e.ROOT = ROOT/arm
    morton.e2e.ASSETS = ASSETS/arm
    (ROOT/arm/LEAF).mkdir(parents=True,exist_ok=True)
    reference = hybrid.install

    def configure(native, variant):
        def direct(xyz, count):
            if count != 2048 and count != 1024:
                return native(xyz,count)
            assert (xyz.ndim == 3 and xyz.shape[0] == 1 and xyz.shape[-1] == 3
                    and xyz.is_cuda and xyz.dtype == torch.float32 and xyz.is_contiguous())
            with cp.cuda.ExternalStream(torch.cuda.current_stream(xyz.device).cuda_stream,
                                        device_id=xyz.device.index):
                x = cp.from_dlpack(xyz[0])
                picked, _ = choose(x,prepare(x,128),count)
                out = torch.from_dlpack(picked).unsqueeze(0)
            if '--smoke' in sys.argv:
                assert torch.equal(native(xyz,count),out), 'FPS smoke mismatch'
            return out
        fps, meta = reference(direct,variant)
        return fps, dict(meta, direct_fps='skip128', smoothing_fps='skip128')

    hybrid.install = configure
    if arm=='skip':
        import pilot_simple3d_interpolation_rerank as rerank
        from run_simple3d_interpolation_rerank_replay import replay_legacy
        rerank.square_distance=replay_legacy
        old_top3=morton.e2e.interpolation.top3
        def indexed(xyz1,xyz2,points2,chunk_size=50000):
            assert xyz2.shape[-1]==4096 and chunk_size==50000
            result=rerank.interpolate(xyz1.transpose(1,2).contiguous(),xyz2.transpose(1,2).contiguous(),
                                      points2.transpose(1,2),8,(0,1,2))
            if '--smoke' in sys.argv:
                assert torch.equal(old_top3(xyz1,xyz2,points2,chunk_size),result), 'interpolation smoke mismatch'
            return result
        morton.e2e.interpolation.top3=indexed
    morton.worker()
    bench.atomic(ROOT/arm/LEAF/'interpolation_variant.json',
                 dict(first='indexed rerank k8' if arm=='skip' else 'dense Top-3',second='full-sort'))


def run():
    if '--mode' in sys.argv:
        worker()
        return
    if '--detach' in sys.argv:
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'launcher.pid').open('x') as marker,(ROOT/'controller.log').open('ab',buffering=0) as log:
            child = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            marker.write(str(child.pid)+'\n')
        print(child.pid)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing run preserved')
    save = bench.state
    state = dict(completed_jobs=0,target_jobs=2)
    checks.ROOT, checks.LEAF = ROOT,LEAF

    def update(**kw):
        state.update(kw)
        prior=bench.ROOT
        bench.ROOT=ROOT
        try:
            save(**state)
        finally:
            bench.ROOT=prior

    bench.state=update
    sources = [Path(__file__),*(bench.HERE/n for n in ('run_simple3d_indexed_interp_ab.sh',
        'run_simple3d_fps_skip_updates_e2e.py','pilot_simple3d_fps_skip_updates.py',
        'pilot_simple3d_fps_skip_updates.cu','pilot_simple3d_fps_far_pruning.py',
        'pilot_simple3d_fps_far_pruning.cu','run_simple3d_morton_aabb_e2e.py',
        'run_simple3d_step_radix_e2e.py','run_simple3d_capsule_step_flashfps.py',
        'pilot_simple3d_morton_aabb.py','pilot_simple3d_step_radix.py',
        'pilot_simple3d_step_no_boundsort.py','measure_simple3d_capsule_step.py',
        'pilot_simple3d_interpolation_rerank.py','pilot_simple3d_indexed_interpolation.py',
        'run_simple3d_interpolation_rerank_replay.py','simple3d_step_index.cu','simple3d_morton_groups.py','simple3d_shapenet_hybrid_fps.py',
        'run_simple3d_capsule_interp_top3.py','simple3d_gpu_kdtree.py','simple3d_gpu_kdtree.cu',
        'measure_simple3d_capsule_flashfps.py','run_simple3d_capsule_flashfps.py'))]

    def hashes():
        return {p.name:bench.sha(p) for p in sources}

    envs,summaries,stages={}, {}, {}
    try:
        digest=hashes()
        update(status='preflight',arm='skip')
        bench.atomic(ROOT/'plan.json',dict(order=ARMS,source_sha256=digest,
            fixed='Morton AABB + Radix 120-NN; hybrid and smoothing FPS skip128; full-sort second interpolation; only first interpolation changes'))
        os.environ['SIMPLE3D_INDEXED_INTERP_ARM']='skip'
        bench.ROOT=ROOT/'skip'/NEST
        bench.run(bench.ITEM,smoke=True,worker=Path(__file__).resolve())
        for arm in ARMS:
            os.environ['SIMPLE3D_INDEXED_INTERP_ARM']=arm
            bench.ROOT=ROOT/arm/NEST
            update(status='starting',arm=arm)
            result=bench.run(bench.ITEM,worker=Path(__file__).resolve())
            assert (result['train_count'],result['test_count'])==(54,130)
            path=ROOT/arm/LEAF
            assert bench.load(path/'manifest.json')==bench.load(bench.BASE/'manifest.json')
            assert bench.load(path/'variant.json')['variant']=='aabb'
            routes=[(int(row['source_centers']),row['method']) for row in
                checks.read(path/'interpolation_paths.csv') if row['phase']=='test']
            assert routes.count((4096,'top3'))==130 and routes.count((1024,'sort'))==130 and len(routes)==260
            envs[arm]=bench.load(path/'environment.json')
            summaries[arm]=result
            stages[arm]=checks.stage_table(arm)
            for count,key in [(4096,'first_interp'),(1024,'second_interp')]:
                rows=[r for r in checks.read(path/'stage_summary.csv') if r['phase']=='test' and
                      r['stage']=='point_score_interpolation' and f', [1, 3, {count}]' in r['detail']]
                assert sum(int(r['calls']) for r in rows)==130
                stages[arm][key]=1000*sum(float(r['total_s']) for r in rows)/130
            for label in ('step_cluster_index_build','step_query_k120'):
                rows=[r for r in checks.read(path/'stage_summary.csv') if r['phase']=='test' and r['stage']==label]
                assert sum(int(r['calls']) for r in rows)==130
                stages[arm][label]=1000*sum(float(r['total_s']) for r in rows)/130
            assert hashes()==digest
            update(completed_jobs=len(summaries))
        assert {k:v for k,v in envs['native'].items() if k!='fps'} == {k:v for k,v in envs['skip'].items() if k!='fps'}
        assert envs['native']['fps']==envs['skip']['fps']
        update(status='verifying',phase='paired_scores')
        pair=checks.verify_pair(summaries)
        bench.atomic(ROOT/'verification.json',dict(results=summaries,stage_ms=stages,paired=pair,
            fps={k:v['fps'] for k,v in envs.items()},source_sha256=digest))
        exact=pair['different']==0 and pair['object_abs']==0 and pair['bank_same'] and pair['metrics_same']
        update(status='complete_verified' if exact else 'complete_differences',phase='complete')
    except BaseException:
        update(status='failed',error=traceback.format_exc())
        raise


if __name__=='__main__':
    run()
