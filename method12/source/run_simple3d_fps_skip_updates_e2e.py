"""Fresh same-session capsule A/B; change only direct FPS in feature selection."""
import csv
import hashlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

ROOT = bench.HERE/'results/capsule_fps_skip_updates_e2e_20261124'
ASSETS = Path('/home/test/simple3d-capsule-fps-skip-updates-e2e-20261124')
LEAF = Path('gpu_kdtree/minishift/capsule')
ARMS = ('native', 'skip')


def worker():
    import cupy as cp
    import torch
    import measure_simple3d_capsule_flashfps as m
    from pilot_simple3d_fps_skip_updates import choose, prepare
    from simple3d_shapenet_hybrid_fps import install

    arm = os.environ['SIMPLE3D_FPS_SKIP_ARM']
    m.ROOT, m.ASSETS = ROOT/arm, ASSETS/arm

    def configure(native):
        def dispatch(xyz, count):
            if count != 2048:
                return native(xyz,count)
            if not (xyz.ndim == 3 and xyz.shape[0] == 1 and xyz.shape[-1] == 3
                    and xyz.is_cuda and xyz.dtype == torch.float32 and xyz.is_contiguous()):
                raise ValueError(f'Unexpected FPS input: {xyz.shape}, {xyz.dtype}, {xyz.device}')
            with cp.cuda.ExternalStream(torch.cuda.current_stream(xyz.device).cuda_stream,
                                        device_id=xyz.device.index):
                x = cp.from_dlpack(xyz[0])
                direct, _ = choose(x, prepare(x,128),count)
                result = torch.from_dlpack(direct).unsqueeze(0)
            if '--smoke' in sys.argv:
                assert torch.equal(result, native(xyz,count)), 'direct FPS selection mismatch'
            return result

        fps, meta = install(dispatch if arm=='skip' else native,'hybrid')
        implementation = 'AABB lower bound / cached exact group max (128 groups)' if arm=='skip' else 'native PointNet2'
        return fps, dict(meta, direct_fps=implementation)
    m.main(configure)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def stage_table(arm):
    rows = [r for r in read(ROOT/arm/LEAF/'stage_summary.csv') if r['phase']=='test']
    results = {}
    for key, name, tag in [('feature_fps','fps','output_count=4096'),
                           ('smoothing_fps','fps','output_count=1024'),
                           ('fpfh_120nn','gpu_kdtree_all_points_k120','')]:
        subset = [r for r in rows if r['stage']==name and tag in r['detail']]
        assert sum(int(r['calls']) for r in subset)==130
        results[key] = 1000*sum(float(r['total_s']) for r in subset)/130
    return results


def verify_pair(summaries):
    import numpy as np
    import torch

    left,right = [Path(summaries[a]['raw_assets']) for a in ARMS]
    tables = [read(ROOT/arm/LEAF/'test_timings.csv') for arm in ARMS]
    assert all(len(t)==130 for t in tables)
    rows = []
    for a,b in zip(*tables, strict=True):
        assert all(a[k]==b[k] for k in ('index','path','label','points'))
        i = int(a['index'])
        with np.load(left/f'{i:05d}.npz') as x, np.load(right/f'{i:05d}.npz') as y:
            assert np.array_equal(x['labels'], y['labels'])
            p,q = x['scores'], y['scores']
            assert p.shape == q.shape == x['labels'].shape
            rows.append(dict(index=i,points=p.size,different=int(np.count_nonzero(p!=q)),
                max_abs=float(np.abs(p-q).max()),
                object_abs=abs(float(a['object_score'])-float(b['object_score'])),
                delta_ms=1000*(float(b['inference_s'])-float(a['inference_s']))))
    bench.writecsv(ROOT/'paired_samples.csv',rows)
    banks = [torch.load(p/'memory_bank.pt',map_location='cpu',weights_only=True) for p in (left,right)]
    return dict(points=sum(x['points'] for x in rows),different=sum(x['different'] for x in rows),
                max_abs=max(x['max_abs'] for x in rows),object_abs=max(x['object_abs'] for x in rows),
                bank_same=torch.equal(*banks),metrics_same=summaries['native']['metrics']==summaries['skip']['metrics'])


def main():
    if '--mode' in sys.argv:
        worker()
        return
    if '--detach' in sys.argv:
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'launcher.pid').open('x') as marker, (ROOT/'controller.log').open('ab',buffering=0) as log:
            child = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            marker.write(str(child.pid)+'\n')
        print(child.pid)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing run preserved')
    previous_state = bench.state
    state = dict(completed_jobs=0,target_jobs=2)

    def update(**kwargs):
        state.update(kwargs)
        path = bench.ROOT
        bench.ROOT = ROOT
        try:
            previous_state(**state)
        finally:
            bench.ROOT = path

    bench.state = update
    sources = [Path(__file__), *(bench.HERE/n for n in ('run_simple3d_fps_skip_updates_e2e.sh',
        'pilot_simple3d_fps_skip_updates.py','pilot_simple3d_fps_skip_updates.cu',
        'pilot_simple3d_fps_far_pruning.py','pilot_simple3d_fps_far_pruning.cu',
        'simple3d_morton_groups.py','simple3d_shapenet_hybrid_fps.py',
        'measure_simple3d_capsule_flashfps.py','run_simple3d_capsule_flashfps.py',
        'simple3d_gpu_kdtree.py','simple3d_gpu_kdtree.cu'))]

    def hashes():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}

    envs,summaries,stages = {},{},{}
    try:
        digest = hashes()
        update(status='preflight',arm='skip')
        bench.atomic(ROOT/'plan.json',dict(order=ARMS, source_sha256=digest,
            fixed='FlashFPS sorted fill; CUDA FPFH 40/80/120; GPU KD-tree; full-sort interpolation; original smoothing'))
        os.environ['SIMPLE3D_FPS_SKIP_ARM']='skip'
        bench.ROOT=ROOT/'skip'
        bench.run(bench.ITEM,smoke=True,worker=Path(__file__).resolve())
        for arm in ARMS:
            os.environ['SIMPLE3D_FPS_SKIP_ARM']=arm
            bench.ROOT=ROOT/arm
            update(status='starting',arm=arm)
            summary=bench.run(bench.ITEM,worker=Path(__file__).resolve())
            assert (summary['train_count'],summary['test_count'])==(54,130)
            folder=ROOT/arm/LEAF
            assert bench.load(folder/'manifest.json')==bench.load(bench.BASE/'manifest.json')
            envs[arm]=bench.load(folder/'environment.json')
            assert hashes()==digest
            summaries[arm]=summary
            stages[arm]=stage_table(arm)
            update(completed_jobs=len(summaries))
        assert {k:v for k,v in envs['native'].items() if k!='fps'} == {k:v for k,v in envs['skip'].items() if k!='fps'}
        assert {k:v for k,v in envs['native']['fps'].items() if k!='direct_fps'} == {
            k:v for k,v in envs['skip']['fps'].items() if k!='direct_fps'}
        update(status='verifying',phase='paired_scores')
        pair=verify_pair(summaries)
        bench.atomic(ROOT/'verification.json',dict(results=summaries,stage_ms=stages,paired=pair,
            fps={k:v['fps'] for k,v in envs.items()},source_sha256=digest))
        exact = pair['different']==0 and pair['object_abs']==0 and pair['bank_same'] and pair['metrics_same']
        update(status='complete_verified' if exact else 'complete_differences',phase='complete')
    except BaseException:
        update(status='failed',error=traceback.format_exc())
        raise


if __name__=='__main__':
    main()
