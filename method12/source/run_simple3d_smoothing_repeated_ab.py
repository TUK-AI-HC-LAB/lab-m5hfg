"""Paired, reverse-order capsule comparison of three smoothing FPS choices."""
import hashlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

ROOT = bench.HERE/'results/capsule_smoothing_repeated_ab_20261128'
ASSETS = Path('/home/test/simple3d-capsule-smoothing-repeated-ab-20261128')
ORDER = (('ordered','random','original'), ('original','random','ordered'))
REFERENCE = bench.HERE/'results/capsule_gpu_kdtree_flashfps_random25_feature50_20261111/gpu_kdtree/minishift/capsule'


def leaf(round_number, variant):
    return ROOT/f'round{round_number}'/variant/'gpu_kdtree/minishift/capsule'


def worker():
    import measure_simple3d_capsule_flashfps_smooth_original as measure
    variant = os.environ['SIMPLE3D_SMOOTHING_VARIANT']
    round_number = int(os.environ['SIMPLE3D_SMOOTHING_ROUND'])
    measure.ROOT = ROOT/f'round{round_number}'/variant
    measure.ASSETS = ASSETS/f'round{round_number}'/variant
    if variant == 'original':
        measure.main()
    elif variant == 'ordered':
        from simple3d_flashfps_random25_feature50 import install
        measure.main(fps_install=install)
    elif variant == 'random':
        from simple3d_flashfps_smoothing_random_fill import install
        measure.main(fps_install=install)
    else:
        raise ValueError(variant)


def main():
    if '--mode' in sys.argv:
        worker()
        return
    if '--detach' in sys.argv:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT/'launcher.pid').open('x') as pid, (ROOT/'controller.log').open('ab', buffering=0) as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve())],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
            pid.write(str(child.pid)+'\n')
        print(child.pid)
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing results preserved')
    bench.ROOT = ROOT
    sources = [Path(__file__), bench.HERE/'run_simple3d_smoothing_repeated_ab.sh',
               bench.HERE/'measure_simple3d_capsule_flashfps_smooth_original.py',
               bench.HERE/'simple3d_flashfps_random25_feature50.py',
               bench.HERE/'simple3d_flashfps_smoothing_random_fill.py']
    digest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    expected_bank = bench.load(REFERENCE/'environment.json')['memory_bank']['sha256'] if 'memory_bank' in bench.load(REFERENCE/'environment.json') else None
    reference_manifest = bench.load(REFERENCE/'manifest.json')
    results = []
    try:
        bench.state(status='starting', completed_jobs=0, target_jobs=6)
        bench.atomic(ROOT/'plan.json', dict(order=ORDER, source_sha256=digest,
                                          reference_manifest=str(REFERENCE/'manifest.json')))
        for round_number, order in enumerate(ORDER, 1):
            for variant in order:
                os.environ['SIMPLE3D_SMOOTHING_VARIANT'] = variant
                os.environ['SIMPLE3D_SMOOTHING_ROUND'] = str(round_number)
                bench.ROOT = ROOT/f'round{round_number}'/variant
                bench.state(status='starting', completed_jobs=len(results), target_jobs=6,
                            round=round_number, variant=variant)
                summary = bench.run(bench.ITEM, worker=Path(__file__).resolve())
                p = leaf(round_number,variant)
                env = bench.load(p/'environment.json')
                assert bench.load(p/'manifest.json') == reference_manifest
                assert (summary['train_count'],summary['test_count']) == (54,130)
                assert env['fresh_fit'] is False
                bank_sha = env['memory_bank']['sha256']
                if expected_bank is None:
                    expected_bank = bank_sha
                assert bank_sha == expected_bank
                stages = list(__import__('csv').DictReader((p/'stage_summary.csv').open()))
                smoothing = [r for r in stages if r['phase']=='test' and r['stage']=='fps'
                             and 'output_count=1024' in r['detail']]
                assert sum(int(r['calls']) for r in smoothing) == 130
                metric = next(m for m in summary['metrics'] if m['level']=='ALL')
                results.append(dict(round=round_number, variant=variant,
                    object_auroc=metric['object_auroc'],point_auroc=metric['point_auroc'],
                    point_ap=metric['point_ap'],inference_mean_ms=summary['inference_mean_ms'],
                    smoothing_fps_mean_ms=1000*sum(float(r['total_s']) for r in smoothing)/130,
                    bank_sha256=bank_sha))
                bench.ROOT = ROOT
                bench.writecsv(ROOT/'comparison.csv',results)
                bench.state(status='running', completed_jobs=len(results), target_jobs=6)
        assert digest == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        bench.atomic(ROOT/'verification.json',dict(status='verified',results=results,source_sha256=digest))
        bench.state(status='complete_verified',completed_jobs=6,target_jobs=6)
    except BaseException:
        bench.ROOT = ROOT
        bench.state(status='failed',completed_jobs=len(results),target_jobs=6,error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
