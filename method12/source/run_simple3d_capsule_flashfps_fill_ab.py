"""Compare ordered and random fill with the current FlashFPS hybrid configuration."""
import csv
import hashlib
import os
import subprocess
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

ROOT = bench.HERE / 'results/capsule_flashfps_fill_ab_20261123'
ASSETS = Path('/home/test/simple3d-capsule-flashfps-fill-ab-20261123')
LEAF = Path('gpu_kdtree/minishift/capsule')


def random_fill(native):
    import torch
    from simple3d_shapenet_hybrid_fps import install
    ordered, metadata = install(native, 'hybrid')

    @lru_cache(maxsize=8)
    def indices(device, n):
        candidates = torch.randperm(n, device=device, generator=torch.Generator(device=device).manual_seed(42))[:n//4].sort().values
        priority = torch.randperm(n//4, device=device, generator=torch.Generator(device=device).manual_seed(43))[:4096]
        return candidates, priority

    def sample(xyz, count):
        if count != 4096:
            return ordered(xyz, count)
        if xyz.shape[0] != 1 or xyz.shape[1]//4 < count:
            raise ValueError(f'Unexpected shape: {xyz.shape}')
        idx, priority = indices(xyz.device, xyz.shape[1])
        direct = native(xyz.index_select(1, idx), 2048).long()
        unused = torch.ones(idx.numel(), device=idx.device, dtype=torch.bool)
        unused[direct[0]] = False
        fill = priority[unused[priority]][:2048]
        result = idx[torch.cat((direct, fill.unsqueeze(0)), dim=1)].to(torch.int32).contiguous()
        if result.shape != (1, count):
            raise RuntimeError('Incorrect center count')
        if '--smoke' in sys.argv:
            ref = ordered(xyz, count)
            assert torch.equal(ref[:, :2048], result[:, :2048])
            assert not torch.equal(ref[:, 2048:], result[:, 2048:])
            assert result.unique().numel() == count
        return result

    return sample, dict(metadata, fill_order='random without replacement among unused candidates', fill_seed=43)


def run():
    if '--mode' in sys.argv:
        import measure_simple3d_capsule_flashfps as worker
        from simple3d_shapenet_hybrid_fps import install
        arm = os.environ['SIMPLE3D_FILL_ARM']
        worker.ROOT, worker.ASSETS = ROOT / arm, ASSETS / arm
        worker.main(random_fill if arm == 'random' else lambda native: install(native, 'hybrid'))
        return
    if '--detach' in sys.argv:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT/'launcher.pid').open('x') as marker, (ROOT/'controller.log').open('ab', buffering=0) as log:
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve())],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
            marker.write(f'{proc.pid}\n')
        print(proc.pid)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing run preserved')
    original_state = bench.state
    state = dict(completed_jobs=0, target_jobs=2)

    def update(**kwargs):
        state.update(kwargs)
        previous = bench.ROOT
        bench.ROOT = ROOT
        try:
            original_state(**state)
        finally:
            bench.ROOT = previous

    bench.state = update
    sources = [Path(__file__), bench.HERE/'run_simple3d_capsule_flashfps_fill_ab.sh',
               bench.HERE/'simple3d_shapenet_hybrid_fps.py']
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    results, envs, stages = {}, {}, {}
    try:
        update(status='preflight', arm='random')
        bench.atomic(ROOT/'plan.json', dict(order=['ordered','random'], source_sha256=hashes,
                                         changed='randomly fill only final 2048 feature centers'))
        os.environ['SIMPLE3D_FILL_ARM'] = 'random'
        bench.ROOT = ROOT/'random'
        bench.run(bench.ITEM, smoke=True, worker=Path(__file__).resolve())
        for arm in ('ordered','random'):
            os.environ['SIMPLE3D_FILL_ARM'] = arm
            bench.ROOT = ROOT/arm
            update(status='starting', arm=arm)
            summary = bench.run(bench.ITEM, worker=Path(__file__).resolve())
            assert (summary['train_count'], summary['test_count']) == (54,130)
            folder = ROOT/arm/LEAF
            assert bench.load(folder/'manifest.json') == bench.load(bench.BASE/'manifest.json')
            envs[arm] = bench.load(folder/'environment.json')
            with (folder/'stage_summary.csv').open(newline='') as f:
                rows = tuple(csv.DictReader(f))
            stages[arm] = {}
            for name, stage, tag in (('feature_fps','fps','output_count=4096'),
                                      ('smoothing_fps','fps','output_count=1024'),
                                      ('fpfh_120nn','gpu_kdtree_all_points_k120','')):
                hits = [r for r in rows if r['phase']=='test' and r['stage']==stage and tag in r['detail']]
                assert sum(int(r['calls']) for r in hits) == 130
                stages[arm][name] = sum(float(r['total_s']) for r in hits)*1000/130
            results[arm] = summary
            update(completed_jobs=len(results))
        assert {k:v for k,v in envs['ordered'].items() if k!='fps'} == {k:v for k,v in envs['random'].items() if k!='fps'}
        assert {k:v for k,v in envs['ordered']['fps'].items() if k!='fill_order'} == {
            k:v for k,v in envs['random']['fps'].items() if k not in ('fill_order','fill_seed')}
        assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        bench.atomic(ROOT/'verification.json', dict(results=results, stage_ms=stages, fps={k:v['fps'] for k,v in envs.items()},
                                                    random_prefix_smoke='passed', source_sha256=hashes))
        update(status='complete_verified', phase='complete')
    except BaseException:
        update(status='failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    run()
