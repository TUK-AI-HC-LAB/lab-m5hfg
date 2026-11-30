"""Compare separate and shared neighbor queries with identical hybrid FPS."""
import csv
import hashlib
import os
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench
from fpfh_only_publish import replace_with_retry

ROOT = bench.HERE / 'results/capsule_flashfps_reuse128_20261113'
ASSETS = Path('/home/test/simple3d-capsule-flashfps-reuse128-20261113')
REPORT = bench.HERE.parent / 'markdown/W47_Simple3D_capsule_FlashFPS_neighbor_reuse128.md'
VARIANTS = ('separate', 'reuse128')
STATE = {}


def main():
    if '--mode' in sys.argv:
        import measure_simple3d_capsule_flashfps as worker
        import simple3d_gpu_kdtree as original_backend
        from simple3d_shapenet_hybrid_fps import install
        variant = os.environ['SIMPLE3D_REUSE_VARIANT']
        worker.ROOT = ROOT / variant
        worker.ASSETS = ASSETS / variant
        worker.audit_reuse = '--smoke' in sys.argv and variant == 'reuse128'
        worker.reuse_audit = []
        if variant == 'reuse128':
            from simple3d_gpu_kdtree_reuse128 import install as reuse
            original_backend.install = reuse
        worker.main(lambda native: install(native, 'hybrid'))
        if worker.audit_reuse:
            bench.atomic(ROOT/'neighbor_audit.json', worker.reuse_audit)
        return

    if (ROOT/'progress.json').exists():
        raise RuntimeError('Existing benchmark preserved')
    old_state = bench.state
    def state(**kwargs):
        STATE.update(kwargs)
        bench.ROOT = ROOT
        old_state(**STATE)
    bench.state = state
    runner = Path(__file__)
    sources = [runner, *[bench.HERE/n for n in (
        'simple3d_gpu_kdtree.py', 'simple3d_gpu_kdtree.cu', 'simple3d_gpu_kdtree_reuse128.py',
        'simple3d_shapenet_hybrid_fps.py', 'measure_simple3d_capsule_flashfps.py',
        'run_simple3d_capsule_flashfps.py', 'run_simple3d_capsule_flashfps_reuse128.sh')]]
    def hashes():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    initial = hashes()
    def run(variant, smoke):
        os.environ['SIMPLE3D_REUSE_VARIANT'] = variant
        state(variant=variant)
        bench.ROOT = ROOT/variant
        return bench.run(bench.ITEM, smoke=smoke, worker=runner)
    def result_dir(variant):
        return ROOT/variant/'gpu_kdtree/minishift/capsule'

    try:
        state(status='preflight', completed_jobs=0, total_jobs=2)
        for v in VARIANTS:
            run(v, True)
        audit = bench.load(ROOT/'neighbor_audit.json')
        assert len(audit) == 4 and sum(r['phase']=='test' for r in audit)==2
        data = []
        for v in VARIANTS:
            s = run(v, False)
            p = result_dir(v)
            assert (s['train_count'], s['test_count']) == (54,130)
            assert bench.load(p/'manifest.json') == bench.load(bench.BASE/'manifest.json')
            assert len(list(Path(s['raw_assets']).glob('*.npz'))) == 130
            with (p/'stage_summary.csv').open() as file:
                stages = list(csv.DictReader(file))
            def stage(name, part=''):
                rows = [r for r in stages if r['phase']=='test' and r['stage']==name and part in r['detail']]
                assert sum(int(r['calls']) for r in rows) == 130, (v,name,part)
                return sum(float(r['total_s']) for r in rows)*1000/130
            all_ms = stage('gpu_kdtree_all_points_k120' if v=='separate' else 'gpu_kdtree_all_points_k128')
            center_ms = stage('coordinate_knn_gpu_kdtree','k=128;') if v=='separate' else stage('feature_knn_reuse')
            data.append(dict(variant=v, full_query_ms=all_ms, center_ms=center_ms,
                combined_ms=all_ms+center_ms, inference_ms=s['inference_mean_ms'], p95_ms=s['inference_p95_ms'],
                feature_fps_ms=stage('fps','output_count=4096'), smoothing_fps_ms=stage('fps','output_count=1024'),
                smoothing_knn_ms=stage('coordinate_knn_gpu_kdtree','k=12;'),
                gather_ms=stage('neighborhood_feature_gather'), fit_s=s['fit_wall_s'],
                torch_gib=s['peak_torch_allocated_bytes']/2**30, metrics=s['metrics']))
            state(completed_jobs=len(data))
        env_a,env_b=[bench.load(result_dir(v)/'environment.json') for v in VARIANTS]
        assert env_a==env_b and initial==hashes()
        lines=['# W47 Simple3D 캡슐 — FlashFPS 유지, 128-NN 목록 재사용','',
               'RTX 5080, 원본 50만 점, 정상 54개와 동일 테스트 130개. 두 버전 모두 집계만 FlashFPS(후보 25%, FPS 2,048개 + 순서 채움 2,048개), 평활화는 기존 FPS. 메모리뱅크는 각각 새로 구성함.',
               '기준: 전체 120-NN + 집계 128-NN. 재사용: 전체 128-NN + 대표점 행 조회. FPFH는 앞 40·80·120개만 사용. 평활화 12-NN 유지. 예비 검증의 추가 조회는 본실험 시간에 포함하지 않음.',
               '버전당 한 번 연속 실행. 추론은 특징 추출과 점수 계산으로, 입출력·평가 제외.','',
               '| 항목 | 별도 조회 | 128-NN 재사용 | 차이 |','|---|---:|---:|---:|']
        def row(title,a,b):
            lines.append(f'| {title} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
        for key,title in [
            ('full_query_ms','전체 점 이웃 조회 (ms)'), ('center_ms','집계 이웃 조회/행 가져오기 (ms)'),
            ('combined_ms','두 조회 합계 (ms)'), ('feature_fps_ms','특징 집계 FPS (ms)'),
            ('smoothing_fps_ms','평활화 FPS (ms)'), ('smoothing_knn_ms','평활화 12-NN (ms)'),
            ('gather_ms','이웃 특징 가져오기 (ms)'), ('inference_ms','평균 추론 (ms)'),
            ('p95_ms','p95 추론 (ms)'), ('fit_s','뱅크 구성 (초)'), ('torch_gib','최대 PyTorch 할당 (GiB; CuPy 제외)')]:
            row(title,data[0][key],data[1][key])
        for a,b in zip(data[0]['metrics'],data[1]['metrics']):
            assert a['level']==b['level']
            for key,label in [('object_auroc','물체 AUROC'),('point_auroc','포인트 AUROC'),('point_ap','포인트 AP')]:
                row(a['level']+' '+label+' (%)',a[key]*100,b[key]*100)
        lines+=['','## 예비 검증','',
                '| 검사 대상 | 순서가 다른 행 | 이웃 집합이 다른 행 |','|---|---:|---:|']
        for label,prefix in [('전체 120-NN과 128-NN의 앞 120개','fpfh_prefix'),('대표점 128-NN','feature')]:
            lines.append(f"| {label} | {sum(r[prefix+'_different_rows'] for r in audit):,} | {sum(r[prefix+'_different_sets'] for r in audit):,} |")
        lines+=['','예비 호출 4회 기준이며, 전체 샘플의 이웃 일치가 증명된 것은 아님.','',
                '- [측정 및 검증 JSON](../source/results/'+ROOT.name+'/verification.json)',
                '- [예비 이웃 비교](../source/results/'+ROOT.name+'/neighbor_audit.json)',
                '- [실행 코드](../source/run_simple3d_capsule_flashfps_reuse128.py)']
        bench.atomic(ROOT/'verification.json',dict(status='verified',samples=130,results=data,source_sha256=initial))
        temp=REPORT.with_suffix('.md.tmp')
        temp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        replace_with_retry(temp, REPORT)
        state(status='complete_verified',phase='complete')
    except BaseException:
        state(status='failed',error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
