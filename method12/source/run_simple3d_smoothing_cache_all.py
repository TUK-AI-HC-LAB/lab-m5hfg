"""Evaluate cached smoothing FPS on all MiniShift and Anomaly-ShapeNet categories.

The saved W46 hybrid memory banks are reused. Only smoothing center selection
changes. Category results are verified before being included in comparisons.
"""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import run_simple3d_capsule_flashfps as bench
import run_simple3d_minishift_hybrid_fps as mini
import run_simple3d_shapenet_hybrid_fps as shape

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/all_smoothing_cache_20261129'
WORKER=HERE/'measure_simple3d_smoothing_cache_all.py'
BASE={
    'minishift':HERE/'results/minishift_hybrid_fps_20261112/hybrid/gpu_kdtree/minishift',
    'shapenet':HERE/'results/shapenet_hybrid_fps_20261111/hybrid/gpu_kdtree/shapenet',
}
METRICS=('object_auroc','point_auroc','point_ap')
STAGES=('feature_fps','smoothing_fps','feature_knn','smoothing_knn',
        'gpu_kdtree_all_points_k120','memory_bank_cdist','point_score_interpolation')


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def stage_ms(folder,tests):
    totals={}
    calls={}
    for row in rows(folder/'stage_summary.csv'):
        if row['phase']!='test':
            continue
        name=row['stage']
        if name=='fps':
            name='feature_fps' if row['detail'].endswith('output_count=4096') else 'smoothing_fps'
        elif name=='coordinate_knn_gpu_kdtree':
            name='feature_knn' if 'k=128;' in row['detail'] else 'smoothing_knn'
        totals[name]=totals.get(name,0)+1000*float(row['total_s'])/tests
        calls[name]=calls.get(name,0)+int(row['calls'])
    for name in STAGES:
        expected=2*tests if name=='point_score_interpolation' else tests
        assert calls.get(name)==expected,(folder,name,calls.get(name),expected)
    return totals


def verify(dataset,category):
    base=BASE[dataset]/category
    current=ROOT/'gpu_kdtree'/dataset/category
    old,new=load(base/'summary.json'),load(current/'summary.json')
    assert old['status']==new['status']=='complete'
    assert (old['train_count'],old['test_count'])==(new['train_count'],new['test_count'])
    assert load(base/'manifest.json')==load(current/'manifest.json')
    old_env,new_env=load(base/'environment.json'),load(current/'environment.json')
    assert old_env['args']==new_env['args']
    assert old_env['source_sha256']==new_env['source_sha256']
    bank=Path(new_env['memory_bank']['path'])
    assert bank==Path(old['raw_assets'])/'memory_bank.pt'
    assert new_env['memory_bank']['sha256']==hashlib.sha256(bank.read_bytes()).hexdigest()
    assert new_env['fps']['smoothing_cache_per_sample'] is True
    assert len(rows(current/'test_timings.csv'))==new['test_count']
    assert len(list(Path(new['raw_assets']).glob('*.npz')))==new['test_count']
    old_metric={m['level']:m for m in old['metrics']}
    new_metric={m['level']:m for m in new['metrics']}
    assert old_metric.keys()==new_metric.keys()
    assert old_metric.keys()==({'easy','medium','hard','ALL'} if dataset=='minishift' else {'ALL'})
    for metric in new_metric.values():
        assert all(math.isfinite(metric[k]) and 0<=metric[k]<=1 for k in METRICS)
    old_stage=stage_ms(base,old['test_count'])
    new_stage=stage_ms(current,new['test_count'])
    resources=rows(current/'resource_summary.csv')
    test_resource=next(r for r in resources if r['phase']=='test')
    record=dict(dataset=dataset,category=category,train_count=new['train_count'],test_count=new['test_count'],
        bank_sha256=new_env['memory_bank']['sha256'],
        baseline_inference_ms=old['inference_mean_ms'],cache_inference_ms=new['inference_mean_ms'],
        delta_inference_ms=new['inference_mean_ms']-old['inference_mean_ms'],
        baseline_p95_ms=old['inference_p95_ms'],cache_p95_ms=new['inference_p95_ms'],
        baseline_peak_torch_gib=old['peak_torch_allocated_bytes']/2**30,
        cache_peak_torch_gib=new['peak_torch_allocated_bytes']/2**30,
        cache_gpu_used_mib_max=float(test_resource['whole_gpu_used_mib_max']),
        cache_gpu_util_percent_mean=float(test_resource['gpu_util_percent_mean']))
    for key in METRICS:
        a,b=old_metric['ALL'][key]*100,new_metric['ALL'][key]*100
        record['baseline_'+key+'_pct']=a
        record['cache_'+key+'_pct']=b
        record['delta_'+key+'_pp']=b-a
    for key in STAGES:
        record['baseline_'+key+'_ms']=old_stage[key]
        record['cache_'+key+'_ms']=new_stage[key]
        record['delta_'+key+'_ms']=new_stage[key]-old_stage[key]
    detail=[]
    for level in sorted(new_metric):
        row=dict(dataset=dataset,category=category,level=level)
        for key in METRICS:
            a,b=old_metric[level][key]*100,new_metric[level][key]*100
            row['baseline_'+key+'_pct']=a
            row['cache_'+key+'_pct']=b
            row['delta_'+key+'_pp']=b-a
        detail.append(row)
    return record,detail


def publish(completed):
    records=[];detail=[]
    for dataset,category in completed:
        a,b=verify(dataset,category)
        records.append(a);detail.extend(b)
    bench.writecsv(ROOT/'category_comparison.csv',records)
    bench.writecsv(ROOT/'difficulty_comparison.csv',detail)
    macro=[]
    for dataset in ('minishift','shapenet'):
        subset=[r for r in records if r['dataset']==dataset]
        if not subset:continue
        numeric=[k for k in subset[0] if k.startswith(('baseline_','cache_','delta_')) and k!='bank_sha256']
        macro.append(dict(dataset=dataset,categories=len(subset),**{k:statistics.mean(r[k] for r in subset) for k in numeric}))
    bench.writecsv(ROOT/'macro_by_dataset.csv',macro)


def main():
    bench.ROOT=ROOT
    categories={'minishift':mini.categories(),'shapenet':shape.categories()}
    assert {k:len(v) for k,v in categories.items()}=={'minishift':12,'shapenet':40}
    work=[(dataset,category) for dataset,names in categories.items() for category in names]
    for dataset,category in work:
        base=BASE[dataset]/category
        assert (base/'summary.json').is_file() and (base/'environment.json').is_file(),base
        assert (Path(load(base/'summary.json')['raw_assets'])/'memory_bank.pt').is_file(),base
    sources=[Path(__file__),WORKER,HERE/'simple3d_smoothing_cache_prefix_all.py',
        HERE/'simple3d_shapenet_hybrid_fps.py',HERE/'measure_simple3d_capsule_flashfps.py',
        HERE/'simple3d_gpu_kdtree.py',HERE/'simple3d_gpu_kdtree.cu']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if (ROOT/'plan.json').exists():
        previous=load(ROOT/'plan.json')['source_sha256']
        assert all(previous[name]==value for name,value in hashes.items() if name!=Path(__file__).name)
        if previous[Path(__file__).name]!=hashes[Path(__file__).name]:
            bench.atomic(ROOT/'verification_revision.json',dict(previous_controller_sha256=previous[Path(__file__).name],
                current_controller_sha256=hashes[Path(__file__).name],reason='Correct verification and numeric CSV parsing; execution unchanged'))
    else:
        bench.atomic(ROOT/'plan.json',dict(source_sha256=hashes,conditions='W46 hybrid memory bank reused; smoothing FPS=feature-4096 prefix 1024',categories=work))
    # Two dataset preflights expose loader, shape, and GPU integration failures.
    for dataset,category in (('minishift','capsule'),('shapenet',categories['shapenet'][0])):
        folder=ROOT/'preflight/gpu_kdtree'/dataset/category
        if (folder/'summary.json').exists():
            assert load(folder/'summary.json')['status']=='passed_smoke'
        else:
            bench.state(status='preflight',dataset=dataset,category=category)
            bench.run(dict(mode='gpu_kdtree',dataset=dataset,category=category),smoke=True,worker=WORKER)
    completed=[]
    for dataset,category in work:
        folder=ROOT/'gpu_kdtree'/dataset/category
        if (folder/'summary.json').exists():
            verify(dataset,category)
        elif folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f'Partial output preserved for inspection: {folder}')
        else:
            bench.state(status='running',dataset=dataset,category=category,completed=len(completed),total=len(work))
            bench.run(dict(mode='gpu_kdtree',dataset=dataset,category=category),worker=WORKER)
        completed.append((dataset,category))
        publish(completed)
        bench.state(status='running',dataset=dataset,category=category,completed=len(completed),total=len(work))
        print(f'VERIFIED {len(completed)}/{len(work)} {dataset} {category}',flush=True)
    bench.state(status='complete',completed=len(completed),total=len(work))
    print('ALL 52 CATEGORIES COMPLETE',flush=True)


if __name__=='__main__':
    main()
