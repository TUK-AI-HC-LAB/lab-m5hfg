"""Count traversal work separately from timed queries; never use debug timings."""
from pathlib import Path
import cupy as cp
import numpy as np
import torch
import run_simple3d_capsule_flashfps as bench
import measure_simple3d_capsule_step as step
from pilot_simple3d_step_radix import kernel
from diagnose_simple3d_step_traversal import instrument
from simple3d_morton_groups import indexing
from pilot_simple3d_morton_groups import ROOT,REPORT


def main():
    out=ROOT/'traversal_diagnosis'
    if out.exists():raise RuntimeError('Existing diagnosis preserved')
    out.mkdir()
    torch.set_num_threads(4)
    debug=instrument(kernel().code)
    fn=cp.RawKernel(debug.code,'search',options=('--std=c++17','--fmad=false',
        '-I/home/test/simple3d-native-toolkit/targets/x86_64-linux/include'))
    bench.atomic(out/'plan.json',dict(question='Do Morton spheres cause more visited groups/candidate distances?',
        samples=['capsule0','vase9_18'],timing='not measured; debug counters change kernel behavior',
        source_sha256={str(p):bench.sha(p) for p in (Path(__file__),bench.HERE/'simple3d_morton_groups.py',
            bench.HERE/'simple3d_step_index.cu',bench.HERE/'diagnose_simple3d_step_traversal.py')}))
    rows=[]
    for d,c,sample in [('minishift','capsule',0),('shapenet','vase9',18)]:
        args=step.SimpleNamespace(dataset=d,device='cuda:0',num_group=4096,group_size=128,max_nn=40,
            use_LFSA=True,use_MSND=True,num_MSND=2,feature='FPFH',level='ALL',vis_save=False)
        ds=step.PatchCore(args=args).get_dataloader(d,'test',c,'ALL').dataset
        xyz,_,_,_=ds[sample];x=cp.asarray(xyz,dtype=cp.float32);n=len(x)
        reference=None
        for v in ('baseline','morton'):
            index=step.indexing(x,512,50) if v=='baseline' else indexing(x,512)
            result=cp.empty((n,120),cp.int32);counts=cp.empty((n,3),cp.uint64)
            fn((n,),(128,),(x,*index,np.int32(512),np.int32(n),result,counts))
            cp.cuda.get_current_stream().synchronize()
            if reference is None:reference=result
            else:assert bool(cp.all(reference==result))
            values=cp.asnumpy(counts)
            row=dict(dataset=d,category=c,sample=sample,variant=v,points=n,
                mean_sphere_radius=float(index[1].mean()),max_sphere_radius=float(index[1].max()),
                mean_visited_groups=float(values[:,0].mean()),mean_candidate_distances=float(values[:,1].mean()),
                mean_candidate_merges=float(values[:,2].mean()))
            rows.append(row);print(row,flush=True)
            bench.writecsv(out/'counts.csv',rows)
        del x,index,result,reference,counts
    bench.atomic(out/'summary.json',dict(status='complete',samples=2,all_neighbors_identical=True))
    with REPORT.open('a',encoding='utf-8') as f:
        f.write('\n## 조회가 느려진 원인의 추가 계측\n\n')
        f.write('별도 계측 커널의 작업량이며 이 실행의 시간은 비교하지 않음. 같은 Radix 탐색에 인덱스만 바꿔 넣었고 이웃 결과도 일치함.\n\n')
        f.write('| 물체/번호 | 구조 | 평균 sphere 반경 | 방문 묶음/쿼리 | 후보 거리 계산/쿼리 | 후보 병합/쿼리 |\n|---|---|---:|---:|---:|---:|\n')
        for r in rows:
            f.write(f"| {r['category']}/{r['sample']} | {r['variant']} | {r['mean_sphere_radius']:.6f} | {r['mean_visited_groups']:.3f} | {r['mean_candidate_distances']:.3f} | {r['mean_candidate_merges']:.3f} |\n")
        f.write('\n- Morton 균등 묶음의 경계가 느슨해져 후보 검사가 증가한다는 설명과 연결해 해석함. 반경은 해당 데이터 좌표 단위이므로 다른 데이터셋 사이의 반경 절대값을 직접 비교하지 않음.\n')
        f.write('- 서로 다른 물체와 점 수가 함께 달라진 표본이므로 성능 차이를 점 수 하나의 영향으로 단정하지 않음.\n')
        f.write('- [작업량 CSV](../source/results/morton_groups_pilot_20261119_r2/traversal_diagnosis/counts.csv)\n')


if __name__=='__main__':main()
