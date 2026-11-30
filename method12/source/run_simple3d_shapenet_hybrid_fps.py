"""Pair original and hybrid FPS on all 40 Anomaly-ShapeNet categories."""
import ast
import csv
import datetime
import hashlib
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench
from fpfh_only_publish import replace_with_retry

ROOT = bench.HERE / 'results/shapenet_hybrid_fps_20261111'
HISTORY = bench.BASE.parent.parent / 'shapenet'
ASSETS = Path('/home/test/simple3d-shapenet-hybrid-fps-20261111')
REPORT = bench.HERE.parent / 'markdown/W46_Simple3D_AnomalyShapeNet_hybrid_FPS_comparison.md'
VARIANTS = ('original_fps', 'hybrid')
STATE = {}


def state(**values):
    STATE.update(values, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 heartbeat_unix=time.time())
    bench.atomic(ROOT / 'progress.json', STATE)


def categories():
    tree = ast.parse((bench.REPO / 'data/anomalyshape.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'shapenet3d_classes')
    names = ast.literal_eval(next(n.value for n in fn.body if isinstance(n, ast.Return)))
    assert len(names) == len(set(names)) == 40
    return names


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def verified_summary(variant, cat):
    folder = ROOT / variant / 'gpu_kdtree/shapenet' / cat
    env = bench.load(folder / 'environment.json')
    result = bench.load(folder / 'summary.json')
    history = bench.load(HISTORY / cat / 'summary.json')
    old_env = bench.load(HISTORY / cat / 'environment.json')
    assert result['status'] == 'complete'
    assert (result['train_count'], result['test_count']) == (history['train_count'], history['test_count'])
    assert env['args'] == old_env['args'] and env['source_sha256'] == old_env['source_sha256']
    assert env['fps']['variant'] == variant
    assert env['fps']['feature_exact'] == (2048 if variant == 'hybrid' else 4096)
    assert env['fps']['smoothing_exact'] == 1024
    assert bench.load(folder / 'manifest.json') == bench.load(HISTORY / cat / 'manifest.json')
    timing = csv_rows(folder / 'test_timings.csv')
    assert len(timing) == result['test_count']
    raw = Path(result['raw_assets'])
    assert len(list(raw.glob('*.npz'))) == result['test_count'] and (raw/'memory_bank.pt').is_file()
    metric = result['metrics'][0]
    assert metric['level'] == 'ALL'
    assert all(math.isfinite(metric[k]) and 0 <= metric[k] <= 1 for k in ('object_auroc','point_auroc','point_ap'))
    stages = csv_rows(folder / 'stage_summary.csv')
    counts = {}
    tests = result['test_count']
    agg = {}
    for row in stages:
        if row['phase'] != 'test':
            continue
        k = row['stage']
        if k == 'fps':
            assert row['device'] == 'cuda:0'
            k = 'feature_fps' if row['detail'].endswith('output_count=4096') else 'smoothing_fps'
            assert row['detail'].endswith(('output_count=4096', 'output_count=1024'))
        elif k == 'coordinate_knn_gpu_kdtree':
            assert ('k=128;' in row['detail']) != ('k=12;' in row['detail'])
            k = 'feature_knn' if 'k=128;' in row['detail'] else 'smoothing_knn'
        agg[k] = agg.get(k, 0) + 1000*float(row['total_s'])/tests
        counts[k] = counts.get(k, 0) + int(row['calls'])
    for k in ('feature_fps','smoothing_fps','feature_knn','smoothing_knn','gpu_kdtree_all_points_k120'):
        assert counts[k] == tests, (variant, cat, k, counts[k])
    resources = next(r for r in bench.load(folder/'resource_summary.json') if r['phase']=='test')
    values = dict(variant=variant, category=cat, train=result['train_count'], test=tests,
                  object_auroc=metric['object_auroc'], point_auroc=metric['point_auroc'], point_ap=metric['point_ap'],
                  inference_ms=result['inference_mean_ms'], p95_ms=result['inference_p95_ms'],
                  feature_ms=statistics.mean(float(r['feature_s'])*1000 for r in timing),
                  score_ms=statistics.mean(float(r['score_s'])*1000 for r in timing),
                  fit_s=result['fit_wall_s'], torch_gib=result['peak_torch_allocated_bytes']/2**30,
                  gpu_used_mib=resources['whole_gpu_used_mib_max'], gpu_util_percent=resources['gpu_util_percent_mean'])
    return values, stages, agg


def publish(all_pairs):
    results, stages, aggs = [], [], []
    metrics = ('object_auroc','point_auroc','point_ap')
    for pair in all_pairs:
        for result, trace, agg in pair:
            results.append(result)
            stages.extend(dict(variant=result['variant'], category=result['category'], **row) for row in trace)
            aggs.extend(dict(variant=result['variant'], category=result['category'], stage=k, ms_per_sample=v) for k,v in sorted(agg.items()))
    bench.writecsv(ROOT/'category_summary.csv', results)
    bench.writecsv(ROOT/'all_stage_summary.csv', stages)
    bench.writecsv(ROOT/'inference_stages_ms_per_sample.csv', aggs)
    timing_keys = ('inference_ms','feature_ms','score_ms','fit_s','torch_gib','gpu_used_mib','gpu_util_percent')
    macros = [dict(variant=VARIANTS[i], categories=len(all_pairs),
                   **{k:statistics.mean(p[i][0][k] for p in all_pairs) for k in metrics+timing_keys})
              for i in range(2)]
    bench.writecsv(ROOT/'macro.csv', macros)
    links = '../source/results/'+ROOT.name+'/'
    lines = ['# W46 Simple3D — Anomaly-ShapeNet: 기존 FPS vs 특징 집계만 FlashFPS','',
             f'**검증된 비교: {len(all_pairs)}/40 카테고리.** MiniShift는 평가하지 않음.','',
             '- 원본 점군·분할, GPU KD-tree, FPFH 40·80·120, 이웃 128·12개, 집계 4,096개·평활화 1,024개 유지.',
             '- 기존판과 혼합판을 같은 환경에서 카테고리별로 재측정하고 실행 순서를 번갈아 바꿈. 각각 정상 데이터로 메모리뱅크를 새로 구성함.',
             '- 혼합판의 특징 집계만 후보 25%(시드 42)에서 2,048개를 FPS로 뽑고 미선택 후보에서 인덱스 순으로 2,048개를 채움. 평활화는 두 판 모두 원본 점군에서 기존 FPS 사용.',
             '- Anomaly-ShapeNet은 점 수가 샘플마다 달라, 캡슐 실험의 고정된 2,048/4,096 예산을 명시적으로 유지함.',
             '- 추론은 특징 추출+점수 계산, 읽기·저장·지표 계산 제외. 표의 변화량은 혼합−기존. 카테고리 평균은 동일 가중치. 단계별 계측 범위가 겹칠 수 있음.','',
             '## 전체 요약','',
             '| 지표 | 기존 | 혼합 | 차이 |','|---|---:|---:|---:|']
    for k,label in [('object_auroc','물체 AUROC (%)'),('point_auroc','포인트 AUROC (%)'),('point_ap','포인트 AP (%)'),
                    ('inference_ms','평균 추론 (ms/샘플)'),('feature_ms','특징 추출 (ms/샘플)'),('score_ms','점수 계산 (ms/샘플)'),
                    ('fit_s','메모리뱅크 구성 (초/카테고리)'),('torch_gib','최대 PyTorch 할당 평균 (GiB)')]:
        f = 100 if k in metrics else 1
        a,b = (x[k]*f for x in macros)
        lines.append(f'| {label} | {a:.2f} | {b:.2f} | {b-a:+.2f} |')
    lines += ['','## 카테고리별 성능과 추론','',
              '| 카테고리 | 물체 AUROC: 기존 → 혼합 (%) | 포인트 AUROC: 기존 → 혼합 (%) | 포인트 AP: 기존 → 혼합 (%) | 추론: 기존 → 혼합 (ms) |',
              '|---|---:|---:|---:|---:|']
    def cell(a,b):
        return f'{a:.2f} → {b:.2f} ({b-a:+.2f})'
    for a,b in all_pairs:
        u,v=a[0],b[0]
        fields=[cell(u[k]*100,v[k]*100) for k in metrics]+[cell(u['inference_ms'],v['inference_ms'])]
        lines.append('| '+u['category']+' | '+' | '.join(fields)+' |')
    lines += ['','## 카테고리별 주요 단계 시간 (ms/샘플)','',
              '| 카테고리 | FPFH용 120-NN | 특징 집계 FPS | 집계 128-NN | 뱅크 거리 | 평활화 FPS | 평활화 12-NN | 점수 보간 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=('gpu_kdtree_all_points_k120','feature_fps','feature_knn','memory_bank_cdist',
          'smoothing_fps','smoothing_knn','point_score_interpolation')
    for a,b in all_pairs:
        lines.append('| '+a[0]['category']+' | '+' | '.join(cell(a[2][k],b[2][k]) for k in keys)+' |')
    lines += ['','## 근거','',f'- [카테고리별 성능·자원]({links}category_summary.csv) · [전체 단계별 추론 시간]({links}inference_stages_ms_per_sample.csv) · [학습·평가 전체 단계]({links}all_stage_summary.csv)',
              f'- [진행 기록]({links}progress.json) · [실행 코드](../source/run_simple3d_shapenet_hybrid_fps.py)']
    temp = REPORT.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    replace_with_retry(temp,REPORT)


def main():
    if '--mode' in sys.argv:
        import measure_simple3d_capsule_flashfps as worker
        from simple3d_shapenet_hybrid_fps import install
        variant = os.environ['SIMPLE3D_FPS_VARIANT']
        worker.ROOT = ROOT / variant
        worker.ASSETS = ASSETS / variant
        worker.main(lambda native: install(native, variant))
        return
    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing benchmark preserved')
    sources=[Path(__file__),bench.HERE/'simple3d_shapenet_hybrid_fps.py',
             bench.HERE/'measure_simple3d_capsule_flashfps.py',bench.HERE/'run_simple3d_capsule_flashfps.py',
             bench.HERE/'simple3d_gpu_kdtree.py',bench.HERE/'simple3d_gpu_kdtree.cu']
    def sha():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    hashes=sha()
    bench.state=state
    try:
        names=categories()
        assert HISTORY.is_dir(), HISTORY
        bench.atomic(ROOT/'plan.json',dict(dataset='shapenet',categories=names,variants=VARIANTS,
                                          total_full_runs=80,source_sha256=hashes))
        state(status='preflight',target_categories=40,completed_categories=0,completed_jobs=0,total_jobs=80)
        def run(variant,cat,smoke=False):
            bench.ROOT=ROOT/variant
            os.environ['SIMPLE3D_FPS_VARIANT']=variant
            state(variant=variant,category=cat)
            bench.run(dict(mode='gpu_kdtree',dataset='shapenet',category=cat),smoke=smoke,worker=Path(__file__))
        for variant in VARIANTS:
            run(variant,names[0],smoke=True)
        pairs=[]
        for i,cat in enumerate(names):
            pair={}
            for variant in (VARIANTS if i%2==0 else VARIANTS[::-1]):
                run(variant,cat)
                pair[variant]=verified_summary(variant,cat)
                state(completed_jobs=STATE['completed_jobs']+1)
            for file in ('manifest.json','environment.json'):
                original,hybrid = [bench.load(ROOT/v/'gpu_kdtree/shapenet'/cat/file) for v in VARIANTS]
                if file=='environment.json':
                    for key in ('args','torch','open3d','gpu','source_sha256'):
                        assert original[key]==hybrid[key]
                else:
                    assert original==hybrid
            pairs.append([pair[v] for v in VARIANTS])
            publish(pairs)
            state(completed_categories=len(pairs))
        assert len(pairs)==40 and hashes==sha()
        bench.atomic(ROOT/'verification.json',dict(status='verified',dataset='shapenet',categories=names,
                                                  full_runs=80,source_sha256=hashes))
        state(status='complete_verified',phase='complete')
    except BaseException:
        state(status='failed',error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
