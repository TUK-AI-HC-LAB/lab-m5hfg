"""Paired build+query pilot; only index construction is replaced."""
import statistics
import traceback
from pathlib import Path
import cupy as cp
import numpy as np
import torch
import run_simple3d_capsule_flashfps as bench
import measure_simple3d_capsule_step as step
from pilot_simple3d_step_radix import kernel
from pilot_simple3d_step_no_boundsort import search,timed
from simple3d_morton_groups import indexing,verify_index

ROOT=bench.HERE/'results/morton_groups_pilot_20261119_r2'
REPORT=bench.HERE.parent/'markdown/W48_Simple3D_Morton_groups_vs_STEP_index.md'
TARGETS=(('minishift','capsule',(0,65,129)),('shapenet','vase9',(0,18,36)))


def publish(rows):
    lines=['# W48 Morton 공간 묶음과 STEP 군집 인덱스 비교','',
        f'완료 샘플 {len(rows)}/6. 연산 시험이며 전체 추론·AUROC/AP 결과는 아님.','',
        '## 질문과 사전 가설','',
        '- 질문: 50회 Lloyd 군집화 대신 Morton 공간 정렬과 균등 묶음을 사용하면 정확한120-NN·FPFH를 유지하며 구성+조회 합계가 줄어드는가?',
        '- H1: 반복 군집화 제거로 구성 비용 감소. H2: 공간 단절이나 큰 경계로 조회 후보가 늘어 전체는 느려질 수 있음.',
        '- 양쪽 모두512개 묶음·같은 원본 Float32 좌표·Float64 거리/경계·같은 Radix120-NN 커널·거리/원본 인덱스 동점 순서를 유지함.',
        '- 변경은 인덱스 구성뿐임. Morton 키를 만들 때만 좌표를10bit/축으로 양자화하며 원본 좌표·점·FPFH를 양자화하거나 제거하지 않음.',
        '- 공간순 연속 점들을512개 균등 묶음으로 나누고 각 묶음의 bounding-box 중심과 전체 점을 포함하는 sphere 반경을 계산함. 완전한 LBVH나 논문 STEP 공식 구현 재현이 아님.',
        '- 샘플마다 두 방법을 예열한 뒤4회 교차 순서로 구성과 조회를 각각 새로 실행함. 차이는 Morton−K-means. ms/샘플.',
        '- 전체 확장 통과 기준: 6개 모두 이웃/FPFH 일치, 모든 샘플에서 구성+조회 중앙값 개선. 생성 시간만으로 채택하지 않음.','',
        '| 물체/번호 | 점 수 | K-means 생성 | Morton 생성 | K-means 조회 | Morton 조회 | K-means 합계 | Morton 합계 | Δ 합계(%) | 이웃 불일치 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['category']}/{r['sample']} | {r['points']:,} | {r['baseline_build_ms']:.3f} | {r['morton_build_ms']:.3f} | {r['baseline_query_ms']:.3f} | {r['morton_query_ms']:.3f} | {r['baseline_total_ms']:.3f} | {r['morton_total_ms']:.3f} | {r['delta_total_percent']:+.2f} | {r['order_diff']} |")
    lines+=['','## 解釈'.replace('解釈','해석'),'']
    if len(rows)==6:
        good=all(r['order_diff']==0 and all(r[f'fpfh{k}_diff_rows']==0 for k in (40,80,120)) for r in rows)
        faster=all(r['morton_total_ms']<r['baseline_total_ms'] for r in rows)
        lines.append(f'- 이웃·FPFH 일치: {good}. 모든 샘플에서 구성+조회 개선: {faster}.')
        lines.append('- 다음 판단: '+('전체 파이프라인 소규모 검증으로 진행할 조건을 통과함.' if good and faster else '일괄 교체 조건을 통과하지 못해 전체 실행으로 확대하지 않음.'))
    lines+=['- 각 단계 중앙값과 합계 중앙값은 독립 집계하므로 소폭 합이 다를 수 있음.4회 반복은 같은 입력의 실행 변동 확인이며 독립 데이터 반복이 아님.',
        '- 구조 변경 후에도 정확성을 유지할 수 있는지 확인하는 시험임. Morton 정렬 자체의 새로움을 주장하지 않음.',
        '', '## 원본 근거','',
        '- [인덱스 코드](../source/simple3d_morton_groups.py) · [연산 시험 코드](../source/pilot_simple3d_morton_groups.py) · [실행 스크립트](../source/run_simple3d_morton_groups_pilot.sh)',
        '- [계획·소스 해시](../source/results/morton_groups_pilot_20261119_r2/plan.json) · [샘플별 결과](../source/results/morton_groups_pilot_20261119_r2/samples.csv) · [각 반복](../source/results/morton_groups_pilot_20261119_r2/repeats.csv)',
        '- [진행 상태](../source/results/morton_groups_pilot_20261119_r2/progress.json) · [검증·판정](../source/results/morton_groups_pilot_20261119_r2/summary.json)',
        '- 예비1차 실행은 CuPy reduceat 미지원으로 smoke에서 중단됨. 같은 bounding-box/sphere 집계를 별도 GPU reduction으로 구현해 r2에서 재실행함. [보존한 실패 기록](../source/results/morton_groups_pilot_20261119/progress.json).',
        '- 기존 FPFH·FlashFPS·모델 소스·기존 측정 결과는 수정하지 않음. 새 소규모 시험 이외 전체 카테고리 실행이나 GitHub 업로드는 하지 않음.']
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8');bench.replace_with_retry(tmp,REPORT)


def main():
    if ROOT.exists():raise RuntimeError('Existing pilot preserved')
    ROOT.mkdir(parents=True)
    torch.set_num_threads(4)
    sources=[Path(__file__),*[bench.HERE/n for n in ('simple3d_morton_groups.py','simple3d_step_index.cu',
        'measure_simple3d_capsule_step.py','pilot_simple3d_step_radix.py','simple3d_gpu_kdtree.cu','run_simple3d_morton_groups_pilot.sh')]]
    def hashes():return {str(p):bench.sha(p) for p in sources}
    snapshot=hashes()
    bench.atomic(ROOT/'plan.json',dict(question='Exact FPFH with less index-building work?',
        hypotheses=['Cheaper Morton index build','Looser bounds may increase query work and refute speed gain'],
        targets=TARGETS,repeats=4,groups=512,baseline_Lloyd_updates=50,
        changed_only='Lloyd index construction ->Morton balanced groups with conservative spheres',
        fixed='same Radix120-NN kernel, original coordinates, Float64 bounds/distances, stable point-ID ties',
        pass_gate='All six samples exact neighbors/FPFH, median build+query faster on every sample',source_sha256=snapshot))
    bench.atomic(ROOT/'progress.json',dict(status='smoke',completed_samples=0,total_samples=6))
    rows=[];repeats=[];publish(rows)
    try:
        fn=kernel()
        # Independent exhaustive references: random, duplicate ties, thin sheet.
        for case in ('uniform','duplicates','thin'):
            x=cp.random.RandomState(81).random_sample((1024,3),dtype=cp.float32)
            if case=='duplicates':x[1:8]=x[0]
            if case=='thin':x[:,2]*=cp.float32(1e-5)
            index=indexing(x,64);verify_index(x,index,64)
            result=search(fn,x,index,64)
            ref=cp.argsort(step.squared(x[:,None].astype(cp.float64),x[None].astype(cp.float64)),axis=1,kind='stable')[:,:120]
            assert bool(cp.all(result==ref)),case
        for d,c,samples in TARGETS:
            args=step.SimpleNamespace(dataset=d,device='cuda:0',num_group=4096,group_size=128,
                max_nn=40,use_LFSA=True,use_MSND=True,num_MSND=2,feature='FPFH',level='ALL',vis_save=False)
            ds=step.PatchCore(args=args).get_dataloader(d,'test',c,'ALL').dataset
            for sample in samples:
                assert hashes()==snapshot
                bench.atomic(ROOT/'progress.json',dict(status='running',dataset=d,category=c,sample=sample,completed_samples=len(rows),total_samples=6))
                xyz,_,label,path=ds[sample];x=cp.asarray(xyz,dtype=cp.float32)
                def run(variant):
                    idx,build=timed(lambda:step.indexing(x,512,50) if variant=='baseline' else indexing(x,512))
                    out,query=timed(lambda:search(fn,x,idx,512))
                    return idx,out,build,query
                # Warm up both full-size paths, excluded from the paired times.
                ia,a,_,_=run('baseline');ib,b,_,_=run('morton')
                check_index=verify_index(x,ib,512)
                assert bool(cp.all(a==b)),'Warmup120-NN mismatch'
                sample_repeats=[]
                for repeat in range(4):
                    if repeat%2:
                        ib,b,mb,mq=run('morton');ia,a,ab,aq=run('baseline')
                    else:
                        ia,a,ab,aq=run('baseline');ib,b,mb,mq=run('morton')
                    assert bool(cp.all(a==b)),'Paired120-NN mismatch'
                    r=dict(dataset=d,category=c,sample=sample,repeat=repeat,
                        order='morton-first' if repeat%2 else 'baseline-first',baseline_build_ms=ab,
                        baseline_query_ms=aq,baseline_total_ms=ab+aq,morton_build_ms=mb,morton_query_ms=mq,morton_total_ms=mb+mq)
                    repeats.append(r);sample_repeats.append(r)
                check=step.validate(x,a,b,np.asarray(xyz))
                assert check['order_diff']==0 and all(check[f'fpfh{k}_diff_rows']==0 for k in (40,80,120))
                row=dict(dataset=d,category=c,sample=sample,path=str(path),label=int(label),points=len(x),
                    **{k:statistics.median(r[k] for r in sample_repeats) for k in (
                        'baseline_build_ms','baseline_query_ms','baseline_total_ms','morton_build_ms','morton_query_ms','morton_total_ms')},
                    **check,**check_index)
                row['delta_total_percent']=100*(row['morton_total_ms']/row['baseline_total_ms']-1)
                rows.append(row);bench.writecsv(ROOT/'samples.csv',rows);bench.writecsv(ROOT/'repeats.csv',repeats)
                publish(rows);print(row,flush=True)
                del x,ia,ib,a,b
        assert hashes()==snapshot and len(rows)==6
        passed=all(r['morton_total_ms']<r['baseline_total_ms'] for r in rows)
        bench.atomic(ROOT/'summary.json',dict(status='complete',samples=6,all_neighbors_identical=True,
            all_fpfh_identical=True,all_samples_faster_build_query=passed,pass_gate=passed,
            next_decision='small end-to-end comparison' if passed else 'do not expand; inspect sphere quality and traversal work',source_sha256=snapshot))
        bench.atomic(ROOT/'progress.json',dict(status='complete',completed_samples=6,total_samples=6,pass_gate=passed))
    except BaseException:
        bench.atomic(ROOT/'progress.json',dict(status='failed',completed_samples=len(rows),error=traceback.format_exc()));raise


if __name__=='__main__':main()
