"""Summarize completed A/B results without rerunning inference."""
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from fpfh_only_publish import replace_with_retry

HERE = Path(__file__).resolve().parent
ROOT = HERE/'results/capsule_step_flashfps_e2e_20261114'
REPORT = HERE.parent/'markdown/W47_Simple3D_capsule_STEP_FlashFPS_comparison.md'
NAMES = ('kdtree','step')


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def summarize():
    assert load(ROOT/'progress.json')['status'] == 'complete_verified'
    folders = [ROOT/name/'gpu_kdtree/minishift/capsule' for name in NAMES]
    s = [load(p/'summary.json') for p in folders]
    t = [csv_rows(p/'test_timings.csv') for p in folders]
    for a,b in zip(*t,strict=True):
        assert all(a[k]==b[k] for k in ('index','path','points','label'))
    lines = [
        '# W47 Simple3D 캡슐 — FlashFPS와 STEP을 함께 사용한 전체 추론 비교', '',
        'MiniShift 캡슐, RTX 5080, 원본 50만 점/샘플. 같은 정상 54개에서 각 방식의 메모리뱅크를 새로 만들고, 같은 테스트 130개를 각각 평가함.',
        '두 방식 모두 집계 대표점 4,096개는 같은 FlashFPS 혼합판(후보 25%, FPS 2,048개 + 채움 2,048개). FPFH 40·80·120, 집계 128-NN, 평활화의 기존 FPS 1,024개와 12-NN, 보간과 점수 규칙은 유지함.',
        'STEP 기반 구현은 FPFH용 전체 120-NN만 대체함(512군집·Lloyd 50회, 동일 거리에서는 원본 인덱스 우선). 두 방식 모두 집계 및 평활화에 기존 GPU KD-tree를 쓰므로 STEP 쪽에도 KD-tree 구성 비용이 남음.',
        '공식 STEP 코드를 재현한 것이 아니라 [논문의 Indexing STEP 원리](https://doi.org/10.1016/j.jpdc.2025.105187)를 가져온 별도 구현임. 앞선 [구간 파일럿](W47_Simple3D_capsule_STEP_120NN.md)에서 FPFH 40·80 값 일부가 달랐으므로, 비트 단위 일치를 가정하지 않음.', '',
        '## 전체 시간과 탐지 성능', '',
        '추론은 특징 추출과 점수 계산 합계로, 입력 대기·점수 저장·지표 계산은 제외함. 버전별 1회 연속 실행 결과임.', '',
        '| 항목 | FlashFPS + KD-tree | FlashFPS + STEP | 차이 (STEP − 기존) |',
        '|---|---:|---:|---:|',
    ]

    def fmt(x):
        return '—' if x is None else f'{x:,.3f}'

    def row(label,a,b):
        delta = '—' if a is None or b is None else f'{b-a:+,.3f}'
        lines.append(f'| {label} | {fmt(a)} | {fmt(b)} | {delta} |')

    def avg(key):
        return [1000*statistics.mean(float(r[key]) for r in group) for group in t]

    for key,title in [('fit_wall_s','메모리뱅크 구성 (초)'),('inference_mean_ms','평균 추론 (ms)'),
                      ('inference_median_ms','중앙값 추론 (ms)'),('inference_p95_ms','p95 추론 (ms)'),
                      ('elapsed_wall_s','실행 전체 경과 (초; 입출력·평가 포함)')]:
        row(title,*(v[key] for v in s))
    row('테스트 특징 추출 (ms)',*avg('feature_s'))
    row('테스트 점수 계산 (ms)',*avg('score_s'))
    change=100*(s[1]['inference_mean_ms']/s[0]['inference_mean_ms']-1)
    lines.extend(['',f'평균 추론 시간 변화: **{change:+.2f}%**.', '',
                  '| 구간 / 지표 | FlashFPS + KD-tree (%) | FlashFPS + STEP (%) | 차이 (%p) |',
                  '|---|---:|---:|---:|'])
    for a,b in zip(s[0]['metrics'],s[1]['metrics'],strict=True):
        assert a['level']==b['level']
        for k,title in [('object_auroc','물체 AUROC'),('point_auroc','포인트 AUROC'),('point_ap','포인트 AP')]:
            row(f"{a['level']} / {title}",a[k]*100,b[k]*100)

    stages=[csv_rows(p/'stage_summary.csv') for p in folders]
    names = {
        'normal_estimation_including_neighbor_search':'CPU 법선 계산 (이웃 탐색 포함)',
        'positions_normals_upload':'좌표·법선 GPU 전송',
        'gpu_kdtree_build':'GPU KD-tree 구축 (128/12 조회에도 필요)',
        'gpu_kdtree_all_points_k120':'FPFH 120-NN 전체 구간 (STEP 쪽은 군집 생성 포함)',
        'step_cluster_index_build':'↳ STEP 군집 인덱스 생성',
        'step_query_k120':'↳ STEP 120-NN 탐색',
        'fpfh_gpu_kdtree_scale_40':'FPFH 40 계산',
        'fpfh_gpu_kdtree_scale_80':'FPFH 80 계산',
        'fpfh_gpu_kdtree_scale_120':'FPFH 120 계산',
        'feature_scale_concatenation':'40·80·80·120 특징 연결',
        'feature_concatenation':'텐서 연결 호출 합계',
        'fps / 4096':'집계 대표점 4,096개 (FlashFPS)',
        'fps / 1024':'평활화 대표점 1,024개 (기존 FPS)',
        'coordinate_knn_gpu_kdtree / 128':'집계용 128-NN',
        'coordinate_knn_gpu_kdtree / 12':'평활화용 12-NN',
        'neighborhood_feature_gather':'집계 특징 텐서 가져오기',
        'memory_bank_cdist':'정상 메모리뱅크 거리 계산',
        'nearest_neighbor_min':'가장 가까운 정상 특징 선택',
        'scoremap_reorganization_cpu_gpu':'점수 원본 점군 순서로 정리',
        'image_top80':'물체 점수용 상위 80점 선택',
        'input_loading':'입력 대기 (추론 시간 제외)',
        'point_scores_save':'점수 저장 (추론 시간 제외)',
    }
    for phase,n,title in [('test',130,'테스트'),('fit',54,'정상 특징 추출')]:
        grouped = [{},{}]
        for data,d in zip(stages,grouped):
            for r in data:
                if r['phase']!=phase:
                    continue
                key=r['stage']
                if key=='fps':
                    key+=' / '+r['detail'].split('output_count=')[-1]
                if key=='coordinate_knn_gpu_kdtree':
                    key+=' / '+r['detail'].split('k=')[1].split(';')[0]
                if key in ('point_score_interpolation','feature_or_score_mean','fps_gather'):
                    key+=' / '+r['detail'].replace('shape=','').replace('|','/')
                d[key]=d.get(key,0)+float(r['total_s'])*1000/n
        base,step=grouped
        for d in grouped:
            assert all(k in d for k in ('gpu_kdtree_all_points_k120','fps / 4096',
                        'coordinate_knn_gpu_kdtree / 128','fpfh_gpu_kdtree_scale_120'))
        assert {'step_query_k120','step_cluster_index_build'} <= step.keys()
        assert not {'step_query_k120','step_cluster_index_build'} & base.keys()
        if phase=='test':
            for d in grouped:
                assert {'fps / 1024','coordinate_knn_gpu_kdtree / 12'} <= d.keys()
                assert sum(k.startswith('point_score_interpolation / ') for k in d)==2
        lines.extend(['',f'## 단계별 {title} (ms/샘플)', '',
                      '두 번 호출되는 보간 등은 샘플당 합계로 표시함. 바깥 단계와 안쪽 단계의 계측이 중첩되므로 표 전체를 합산할 수 없음. STEP의 군집 생성·조회는 120-NN 전체 구간에 이미 포함됨.', '',
                      '| 단계 | FlashFPS + KD-tree | FlashFPS + STEP | 차이 |','|---|---:|---:|---:|'])
        for key in sorted(base.keys()|step.keys()):
            label=names.get(key,key)
            if key.startswith('point_score_interpolation / '):
                label='1차 점수 보간 (4,096점 → 원본)' if '[1, 3, 4096]' in key else '평활화 뒤 보간 (1,024점 → 원본)'
            elif key.startswith('feature_or_score_mean / '):
                label=('집계 특징 평균' if '4096, 128, 132' in key else
                       '평활화 점수 평균' if '1024, 12, 1' in key else '상위 80점 평균')
            elif key.startswith('fps_gather / '):
                label='FPS 좌표 가져오기 ('+('4,096점' if '4096' in key else '1,024점')+')'
            row(label,base.get(key),step.get(key))
    lines.extend(['','## 코어셋·자원 사용량·저장량','',
                  'GPU 표본은 약 0.5초 간격으로 수집한 장치 전체 값(화면·다른 작업 포함). PyTorch 최대치는 CuPy 할당을 포함하지 않음. 저장량은 점별 점수/정답과 뱅크 파일의 합으로, 데이터셋 및 환경은 제외함.', '',
                  '| 항목 | FlashFPS + KD-tree | FlashFPS + STEP | 차이 |','|---|---:|---:|---:|'])
    row('코어셋 구성 (초)',*[sum(float(r['total_s']) for r in group if r['phase']=='coreset' and r['stage']=='coreset_total') for group in stages])
    for k,title in [('peak_torch_allocated_bytes','PyTorch 최대 할당 (GiB)'),('peak_torch_reserved_bytes','PyTorch 최대 예약 (GiB)')]:
        row(title,*(v[k]/2**30 for v in s))
    for phase in ('fit','coreset','test'):
        pair = [next((r for r in load(p/'resource_summary.json') if r['phase']==phase),{}) for p in folders]
        for key,title,scale in [
            ('whole_gpu_used_mib_max','GPU 전체 VRAM 표본 최대 (MiB)',1),
            ('gpu_util_percent_mean','GPU 사용률 평균 (%)',1),
            ('memory_controller_util_percent_mean','GPU 메모리 컨트롤러 사용률 평균 (%)',1),
            ('power_w_mean','GPU 평균 전력 (W)',1),
            ('temperature_c_max','GPU 최대 온도 (°C)',1),
            ('process_tree_rss_bytes_max','CPU RSS 표본 최대 (GiB)',1/2**30)]:
            row(f'{phase} / {title}',*(r[key]*scale if r.get(key) is not None else None for r in pair))
    assets=[Path(v['raw_assets']) for v in s]
    for title,glob in [('메모리뱅크 파일 (MiB)','*.pt'),('점수·정답 저장 (MiB)','*.npz'),('합계 (MiB)','*')]:
        row(title,*(sum(f.stat().st_size for f in p.glob(glob) if f.is_file())/2**20 for p in assets))

    score_rows=[]
    for a,b in zip(*t,strict=True):
        i=int(a['index'])
        with np.load(assets[0]/f'{i:05d}.npz') as x,np.load(assets[1]/f'{i:05d}.npz') as y:
            assert np.array_equal(x['labels'],y['labels']),i
            d=np.abs(x['scores']-y['scores'])
        score_rows.append(dict(index=i,path=a['path'],point_score_changed=int(np.count_nonzero(d)),
            point_score_max_abs=float(d.max()),point_score_mean_abs=float(d.mean()),
            object_score_abs=abs(float(a['object_score'])-float(b['object_score']))))
    with (ROOT/'paired_score_differences.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(score_rows[0]))
        w.writeheader()
        w.writerows(score_rows)
    lines+=['','## 점수 대조','',
            f"- 130개 전부에서 점별 정답 배열이 일치함. 점수가 바뀐 점은 {sum(r['point_score_changed'] for r in score_rows):,}개이며, 점 점수의 최대 절대 차이는 {max(r['point_score_max_abs'] for r in score_rows):.8g}임.",
            f"- 물체 점수의 최대 절대 차이는 {max(r['object_score_abs'] for r in score_rows):.8g}임.",
            '- 동점 처리뿐 아니라 두 방식에서 각각 새로 구성한 메모리뱅크의 효과도 포함하므로, 차이의 원인을 이 표만으로 분리할 수 없음.',
            '', '## 재현 자료', '']
    for name in NAMES:
        prefix=f'../source/results/{ROOT.name}/{name}/gpu_kdtree/minishift/capsule'
        lines.append(f'- {name}: [요약]({prefix}/summary.json) · [평가지표]({prefix}/metrics.csv) · [샘플별 시간]({prefix}/test_timings.csv) · [단계별 시간]({prefix}/stage_timings.csv) · [자원 표본]({prefix}/resources.csv) · [자원 요약]({prefix}/resource_summary.csv)')
    lines.append(f'- [샘플별 점수 차이](../source/results/{ROOT.name}/paired_score_differences.csv) · [검증 기록](../source/results/{ROOT.name}/verification.json) · [실행 코드](../source/run_simple3d_capsule_step_flashfps.py)')
    tmp=REPORT.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    replace_with_retry(tmp,REPORT)


if __name__=='__main__':
    summarize()
