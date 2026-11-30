"""Cross-shape test and reverse-order capsule repeat for indexed interpolation."""
import os
import subprocess
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench
from run_simple3d_all_step_flashfps import baseline
from run_simple3d_fps_skip_updates_e2e import read

ROOT=bench.HERE/'results/indexed_interp_generalization_20261124'
ASSETS=Path('/home/test/simple3d-indexed-interp-generalization-20261124')
TARGETS=(('shapenet','vase9',4,37,('native','skip')),
         ('minishift','capsule',54,130,('skip','native')))

if os.environ.get('SIMPLE3D_INDEXED_INTERP_ALL') == '1':
    ROOT=bench.HERE/'results/indexed_interp_all_categories_20261125'
    ASSETS=Path('/home/test/simple3d-indexed-interp-all-20261125')
    jobs=[]
    for dataset,history,expected in (('shapenet','shapenet_hybrid_fps_20261111',40),
                                     ('minishift','minishift_hybrid_fps_20261112',12)):
        names=bench.load(bench.HERE/'results'/history/'plan.json')['categories']
        assert len(names)==len(set(names))==expected
        for category in names:
            summary=bench.load(baseline(dataset,category)/'summary.json')
            jobs.append((dataset,category,summary['train_count'],summary['test_count'],
                         ('native','skip') if len(jobs)%2==0 else ('skip','native')))
    TARGETS=tuple(jobs)


def folder(dataset,category,arm):
    return ROOT/category/arm/category/'radix/step/gpu_kdtree'/dataset/category

def worker():
    import cupy as cp
    import torch
    import run_simple3d_morton_aabb_e2e as morton
    import simple3d_shapenet_hybrid_fps as hybrid
    from pilot_simple3d_fps_skip_updates import choose, prepare

    arm = os.environ['SIMPLE3D_INDEXED_INTERP_ARM']
    dataset=sys.argv[sys.argv.index('--dataset')+1]
    category=sys.argv[sys.argv.index('--category')+1]
    leaf=folder(dataset,category,arm)
    os.environ['SIMPLE3D_AABB_VARIANT'] = 'aabb'
    morton.ROOT = morton.e2e.ROOT = ROOT/category/arm
    morton.e2e.ASSETS = ASSETS/arm
    leaf.mkdir(parents=True,exist_ok=True)
    morton.LEAF=Path('gpu_kdtree')/dataset/category
    # Legacy worker writes a second capsule-named metadata file; redirect it to the scoped worker folder.
    original_atomic=bench.atomic
    def atomic(path,obj):
        if path.name=='variant.json' and path.parent!=leaf:
            path=leaf/(('preflight_' if '--smoke' in sys.argv else '')+'index_variant.json')
        original_atomic(path,obj)
    bench.atomic=atomic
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
                original=old_top3(xyz1,xyz2,points2,chunk_size)
                print('Interpolation smoke difference count:',int(torch.count_nonzero(original!=result)),flush=True)
            return result
        morton.e2e.interpolation.top3=indexed
    morton.worker()
    bench.atomic(leaf/'interpolation_variant.json',
                 dict(first='indexed rerank k8' if arm=='skip' else 'dense Top-3',second='full-sort'))


def compare_pair(dataset,category,ntrain,ntest):
    import numpy as np
    import torch
    arms=('native','skip')
    paths=[folder(dataset,category,a) for a in arms]
    assert bench.load(paths[0]/'environment.json')==bench.load(paths[1]/'environment.json')
    assert all(bench.load(p/'manifest.json')==bench.load(baseline(dataset,category)/'manifest.json') for p in paths)
    summ=[bench.load(p/'summary.json') for p in paths]
    assert all((s['train_count'],s['test_count'])==(ntrain,ntest) for s in summ)
    stages=[]
    for p in paths:
        route=[(int(r['source_centers']),r['method']) for r in read(p/'interpolation_paths.csv') if r['phase']=='test']
        assert len(route)==2*ntest and route.count((4096,'top3'))==ntest and route.count((1024,'sort'))==ntest
        rows=[r for r in read(p/'stage_summary.csv') if r['phase']=='test']
        checks={'first_interp':('point_score_interpolation',', [1, 3, 4096]'),
                'second_interp':('point_score_interpolation',', [1, 3, 1024]'),
                'fpfh_120nn':('gpu_kdtree_all_points_k120','')}
        record={}
        for key,(stage,match) in checks.items():
            rr=[r for r in rows if r['stage']==stage and match in r['detail']]
            assert sum(int(r['calls']) for r in rr)==ntest
            record[key]=1000*sum(float(r['total_s']) for r in rr)/ntest
        stages.append(record)
    assets=[Path(s['raw_assets']) for s in summ]
    pair=[]
    for x,y in zip(*(read(p/'test_timings.csv') for p in paths),strict=True):
        assert all(x[k]==y[k] for k in ('path','index','points','label'))
        i=int(x['index'])
        with np.load(assets[0]/f'{i:05d}.npz') as u,np.load(assets[1]/f'{i:05d}.npz') as v:
            assert np.array_equal(u['labels'],v['labels'])
            a,b=u['scores'],v['scores']
            assert a.shape==b.shape
            pair.append(dict(index=i,points=a.size,different=int(np.count_nonzero(a!=b)),
                max_abs=float(np.abs(a-b).max()),object_abs=abs(float(x['object_score'])-float(y['object_score'])),
                delta_ms=1000*(float(y['inference_s'])-float(x['inference_s']))))
    assert len(pair)==ntest
    bench.writecsv(ROOT/category/'paired_samples.csv',pair)
    banks=[torch.load(p/'memory_bank.pt',map_location='cpu',weights_only=True) for p in assets]
    return dict(results=dict(zip(arms,summ)),stage_ms=dict(zip(arms,stages)),
        paired=dict(points=sum(z['points'] for z in pair),different=sum(z['different'] for z in pair),
        max_abs=max(z['max_abs'] for z in pair),object_abs=max(z['object_abs'] for z in pair),
        bank_same=torch.equal(*banks),metrics_same=summ[0]['metrics']==summ[1]['metrics']))


def main():
    if '--mode' in sys.argv:
        worker()
        return
    if '--detach' in sys.argv:
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'launcher.pid').open('x') as marker,(ROOT/'controller.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            marker.write(str(child.pid)+'\n')
        print(child.pid)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing run preserved')
    save=bench.state
    state=dict(completed_jobs=0,target_jobs=2*len(TARGETS),completed_pairs=0,target_pairs=len(TARGETS))
    def update(**kw):
        state.update(kw)
        prior=bench.ROOT
        bench.ROOT=ROOT
        try: save(**state)
        finally: bench.ROOT=prior
    bench.state=update
    files=[Path(__file__),*(bench.HERE/n for n in ('run_simple3d_indexed_interp_generalization.sh',
        'run_simple3d_morton_aabb_e2e.py','run_simple3d_step_radix_e2e.py','run_simple3d_capsule_step_flashfps.py',
        'pilot_simple3d_interpolation_rerank.py','pilot_simple3d_indexed_interpolation.py',
        'run_simple3d_interpolation_rerank_replay.py','pilot_simple3d_fps_skip_updates.py',
        'pilot_simple3d_fps_skip_updates.cu','pilot_simple3d_fps_far_pruning.py','pilot_simple3d_fps_far_pruning.cu',
        'simple3d_shapenet_hybrid_fps.py','pilot_simple3d_morton_aabb.py','pilot_simple3d_step_radix.py',
        'pilot_simple3d_step_no_boundsort.py','simple3d_morton_groups.py','simple3d_step_index.cu',
        'measure_simple3d_capsule_step.py','measure_simple3d_capsule_flashfps.py','run_simple3d_capsule_interp_top3.py',
        'simple3d_gpu_kdtree.py','simple3d_gpu_kdtree.cu'))]
    def hashes(): return {f.name:bench.sha(f) for f in files}
    digest=hashes()
    results={}
    try:
        update(status='starting')
        bench.atomic(ROOT/'plan.json',dict(targets=TARGETS,source_sha256=digest))
        for dataset,category,ntrain,ntest,order in TARGETS:
            item=dict(mode='gpu_kdtree',dataset=dataset,category=category)
            if category!='capsule':
                os.environ['SIMPLE3D_INDEXED_INTERP_ARM']='skip'
                bench.ROOT=folder(dataset,category,'skip').parents[2]
                update(status='preflight',arm='skip')
                bench.run(item,smoke=True,worker=Path(__file__).resolve())
            for arm in order:
                os.environ['SIMPLE3D_INDEXED_INTERP_ARM']=arm
                bench.ROOT=folder(dataset,category,arm).parents[2]
                update(status='starting',dataset=dataset,category=category,arm=arm)
                bench.run(item,worker=Path(__file__).resolve())
                update(completed_jobs=state['completed_jobs']+1)
            update(status='verifying',phase='paired_scores')
            results[category]=dict(order=order,**compare_pair(dataset,category,ntrain,ntest))
            assert hashes()==digest
            bench.atomic(ROOT/'verification.json',dict(categories=results,source_sha256=digest))
            update(completed_pairs=len(results))
        update(status='complete',phase='complete')
    except BaseException:
        update(status='failed',error=traceback.format_exc())
        raise


if __name__=='__main__':
    main()
