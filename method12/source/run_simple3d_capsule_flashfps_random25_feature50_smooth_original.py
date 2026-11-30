"""Measure the FlashFPS original smoothing FPS ablation on one full-resolution category."""

import csv
import hashlib
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

ROOT = bench.HERE / 'results/capsule_gpu_kdtree_flashfps_random25_feature50_smooth_original_20261111'
ASSETS = Path('/home/test/simple3d-capsule-flashfps-random25-feature50-smooth-original-20261111')


def main():
    if '--mode' in sys.argv:
        import measure_simple3d_capsule_flashfps_smooth_original as worker
        worker.main()
        return

    bench.ROOT = ROOT
    if (ROOT / 'progress.json').exists():
        raise RuntimeError('Existing random-candidate run preserved')
    runner = Path(__file__).resolve()
    sources = [runner, bench.HERE / 'run_simple3d_capsule_flashfps_random25_feature50_smooth_original.sh',
               bench.HERE / 'simple3d_flashfps_random25_feature50.py',
               bench.HERE / 'simple3d_flashfps_random25.py', bench.HERE / 'simple3d_flashfps.py',
               bench.HERE / 'simple3d_gpu_kdtree.py', bench.HERE / 'simple3d_gpu_kdtree.cu',
               bench.HERE / 'measure_simple3d_capsule_flashfps_smooth_original.py',
               bench.HERE / 'run_simple3d_capsule_flashfps.py']
    source_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    try:
        bench.state(status='preflight', target_jobs=1, completed_jobs=0)
        bench.run(bench.ITEM, smoke=True, worker=runner)
        summary = bench.run(bench.ITEM, worker=runner)
        result = ROOT / 'gpu_kdtree/minishift/capsule'
        baseline = bench.load(bench.BASE / 'environment.json')
        current = bench.load(result / 'environment.json')
        assert bench.load(bench.BASE / 'manifest.json') == bench.load(result / 'manifest.json')
        prefix_dir = bench.HERE / 'results/capsule_gpu_kdtree_flashfps_20261109/gpu_kdtree/minishift/capsule'
        prefix = bench.load(prefix_dir / 'environment.json')
        assert bench.load(prefix_dir / 'manifest.json') == bench.load(result / 'manifest.json')
        assert baseline['args'] == prefix['args'] == current['args']
        assert all(prefix['fps'][key] == current['fps'][key] for key in
                   ('method', 'prune_rate', 'fps_cache', 'upstream_sha256', 'fixed_output_counts'))
        reference_dir = bench.HERE / 'results/capsule_gpu_kdtree_flashfps_random25_20261111/gpu_kdtree/minishift/capsule'
        reference = bench.load(reference_dir / 'environment.json')
        assert bench.load(reference_dir / 'manifest.json') == bench.load(result / 'manifest.json')
        assert all(current['fps'][key] == value for key, value in reference['fps'].items())
        assert reference['args'] == current['args']
        ordered_dir = bench.HERE / 'results/capsule_gpu_kdtree_flashfps_random25_feature50_20261111/gpu_kdtree/minishift/capsule'
        ordered = bench.load(ordered_dir / 'environment.json')
        assert bench.load(ordered_dir / 'manifest.json') == bench.load(result / 'manifest.json')
        assert ordered['args'] == current['args']
        diff = {key for key, value in ordered['fps'].items() if current['fps'][key] != value}
        assert diff == {'smoothing_native_fps_count', 'smoothing_iteration_prune_rate'}
        bank = Path(bench.load(ordered_dir / 'summary.json')['raw_assets']) / 'memory_bank.pt'
        assert summary['fit_wall_s'] is None and current['fresh_fit'] is False
        assert summary['memory_bank'] == current['memory_bank'] == {'path': str(bank), 'sha256': hashlib.sha256(bank.read_bytes()).hexdigest()}
        assert current['fps']['feature_native_fps_count'] == 2048
        assert current['fps']['smoothing_native_fps_count'] == 1024
        assert source_sha == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        assert baseline['source_sha256'] == current['source_sha256']
        assert (summary['train_count'], summary['test_count']) == (54, 130)
        with (result / 'stage_timings.csv').open() as file:
            test = [row for row in csv.DictReader(file) if row['phase'] == 'test']
        checks = {
            'fps_4096': sum(row['stage'] == 'fps' and row['detail'].endswith('output_count=4096') for row in test),
            'fps_1024': sum(row['stage'] == 'fps' and row['detail'].endswith('output_count=1024') for row in test),
            'kdtree_128': sum(row['stage'] == 'coordinate_knn_gpu_kdtree' and 'k=128;' in row['detail'] for row in test),
            'kdtree_12': sum(row['stage'] == 'coordinate_knn_gpu_kdtree' and 'k=12;' in row['detail'] for row in test),
        }
        assert all(count == summary['test_count'] for count in checks.values())
        bench.atomic(ROOT / 'verification.json', dict(status='verified', counts=checks,
                     fps=current['fps'], memory_bank=current['memory_bank'], source_sha256=source_sha))
        bench.state(status='complete_verified', phase='complete', completed_jobs=1)
    except BaseException:
        bench.state(status='failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
