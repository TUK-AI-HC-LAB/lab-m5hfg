"""Controlled capsule sweep: only the 768 smoothing-fill random seed changes."""
import csv
import hashlib
import os
import sys
import traceback
from pathlib import Path

import torch

import run_simple3d_capsule_flashfps as bench
from simple3d_flashfps_random25_feature50 import install as install_reference

HERE = Path(__file__).resolve().parent
ROOT = HERE/'results/capsule_smoothing_seed_sweep_20261129'
ASSETS = Path('/home/test/simple3d-capsule-smoothing-seed-sweep-20261129')
REFERENCE = HERE/'results/capsule_smoothing_repeated_ab_20261128/round1/random/gpu_kdtree/minishift/capsule'
ORIGINAL = HERE/'results/capsule_smoothing_repeated_ab_20261128/round1/original/gpu_kdtree/minishift/capsule'
SEEDS = (44, 45)


def install_with_seed(native_fps, seed):
    reference, metadata = install_reference(native_fps)
    cache = {}

    def select(xyz, count):
        ordered = reference(xyz, count)
        if count == 4096:
            return ordered
        if count != 1024 or xyz.shape != (1, 500000, 3):
            raise RuntimeError(f'Unexpected smoothing FPS input: {xyz.shape}, {count}')
        key = (xyz.device, xyz.shape[1])
        if key not in cache:
            candidates = torch.randperm(xyz.shape[1], device=xyz.device,
                generator=torch.Generator(device=xyz.device).manual_seed(42))[:xyz.shape[1]//4].sort().values
            priority = torch.randperm(candidates.numel(), device=xyz.device,
                generator=torch.Generator(device=xyz.device).manual_seed(seed))
            cache[key] = candidates, priority
        candidates, priority = cache[key]
        direct = ordered[:, :256].long()
        used = torch.isin(candidates, direct[0])
        fill = candidates[priority[~used[priority]][:768]]
        result = torch.cat((direct, fill.unsqueeze(0)), 1).to(torch.int32).contiguous()
        assert torch.equal(result[:, :256], ordered[:, :256])
        assert result.unique().numel() == 1024
        return result

    metadata.update(smoothing_fill='random without replacement from unused candidates',
                    smoothing_fill_seed=seed, smoothing_fill_count=768)
    return select, metadata


def read_summary(path):
    return bench.load(path/'summary.json')


def result_row(name, seed, path):
    summary = read_summary(path)
    all_metrics = next(x for x in summary['metrics'] if x['level'] == 'ALL')
    with (path/'stage_summary.csv').open(newline='') as stream:
        stages = list(csv.DictReader(stream))
    smoothing = [x for x in stages if x['phase']=='test' and x['stage']=='fps'
                 and 'output_count=1024' in x['detail']]
    assert sum(int(x['calls']) for x in smoothing) == 130
    return dict(variant=name, seed=seed, object_auroc_pct=100*all_metrics['object_auroc'],
                point_auroc_pct=100*all_metrics['point_auroc'], point_ap_pct=100*all_metrics['point_ap'],
                inference_mean_ms=summary['inference_mean_ms'],
                smoothing_fps_mean_ms=1000*sum(float(x['total_s']) for x in smoothing)/130)


def main():
    if '--mode' in sys.argv:
        seed = int(os.environ['SIMPLE3D_FILL_SEED'])
        import measure_simple3d_capsule_flashfps_smooth_original as worker
        worker.ROOT = ROOT/f'seed{seed}'
        worker.ASSETS = ASSETS/f'seed{seed}'
        worker.main(fps_install=lambda native: install_with_seed(native,seed))
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing sweep preserved; inspect it before restarting')
    sources = [Path(__file__), HERE/'measure_simple3d_capsule_flashfps_smooth_original.py',
               HERE/'simple3d_flashfps_random25_feature50.py',
               HERE/'simple3d_flashfps_smoothing_random_fill.py']
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    reference_manifest = bench.load(REFERENCE/'manifest.json')
    bank = bench.load(REFERENCE/'environment.json')['memory_bank']['sha256']
    rows = [result_row('random',43,REFERENCE),result_row('original',None,ORIGINAL)]
    bench.ROOT = ROOT
    try:
        bench.state(status='starting', completed_jobs=0, target_jobs=len(SEEDS))
        bench.atomic(ROOT/'plan.json', dict(question='Smoothing-fill seed stability on MiniShift capsule',
                    seeds=[43,*SEEDS], changed_parameter='smoothing_fill_seed only',
                    fixed_candidate_seed=42, fixed_native_fps_prefix=256,
                    fixed_fill_count=768, reference=str(REFERENCE),
                    reference_bank_sha256=bank, source_sha256=hashes))
        for done, seed in enumerate(SEEDS):
            os.environ['SIMPLE3D_FILL_SEED'] = str(seed)
            bench.ROOT = ROOT/f'seed{seed}'
            bench.state(status='preflight', completed_jobs=done, target_jobs=len(SEEDS),seed=seed)
            bench.run(bench.ITEM, smoke=True, worker=Path(__file__))
            bench.state(status='running', completed_jobs=done, target_jobs=len(SEEDS),seed=seed)
            summary = bench.run(bench.ITEM, worker=Path(__file__))
            leaf = bench.ROOT/'gpu_kdtree/minishift/capsule'
            env = bench.load(leaf/'environment.json')
            assert bench.load(leaf/'manifest.json') == reference_manifest
            assert (summary['train_count'],summary['test_count']) == (54,130)
            assert env['fresh_fit'] is False and env['fps']['smoothing_fill_seed'] == seed
            assert env['memory_bank']['sha256'] == bank
            assert hashlib.sha256(Path(env['memory_bank']['path']).read_bytes()).hexdigest() == bank
            rows.append(result_row('random',seed,leaf))
            bench.ROOT = ROOT
            bench.writecsv(ROOT/'comparison.csv',rows)
            bench.state(status='running',completed_jobs=done+1,target_jobs=len(SEEDS),seed=seed)
        assert hashes == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        bench.atomic(ROOT/'verification.json',dict(status='verified',seeds=[43,*SEEDS],
            source_sha256=hashes,reference_bank_sha256=bank,comparison=rows))
        bench.state(status='complete_verified',completed_jobs=len(SEEDS),target_jobs=len(SEEDS))
    except BaseException:
        bench.ROOT = ROOT
        bench.state(status='failed',error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
