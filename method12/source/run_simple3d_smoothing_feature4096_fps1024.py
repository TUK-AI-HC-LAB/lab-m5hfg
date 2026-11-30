"""Two-category diagnostic of FPS-1024 within existing feature-4096 centers."""
import csv
import hashlib
import json
from pathlib import Path

import run_simple3d_capsule_flashfps as bench

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/smoothing_feature4096_fps1024_20261129'
WORKER=HERE/'measure_simple3d_smoothing_feature4096_fps1024.py'
CASES=(('minishift','plastic_cylinder','minishift_hybrid_fps_20261112'),
       ('shapenet','tap0','shapenet_hybrid_fps_20261111'))


def load(path):return json.loads(path.read_text())


def main():
    bench.ROOT=ROOT
    sources=[Path(__file__),WORKER,HERE/'simple3d_smoothing_fps_within_feature4096.py',
             HERE/'measure_simple3d_smoothing_cache_all.py',HERE/'simple3d_shapenet_hybrid_fps.py']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if (ROOT/'plan.json').exists():
        assert load(ROOT/'plan.json')['source_sha256']==hashes
    else:
        bench.atomic(ROOT/'plan.json',dict(source_sha256=hashes,
            question='Can FPS on the same 4096 feature centers recover localization without full-cloud smoothing FPS?',
            cases=[dict(dataset=d,category=c) for d,c,_ in CASES]))
    for dataset,category,_ in CASES:
        smoke=ROOT/'preflight/gpu_kdtree'/dataset/category
        if (smoke/'summary.json').exists():
            assert load(smoke/'summary.json')['status']=='passed_smoke'
        else:
            if smoke.exists() and any(smoke.iterdir()):
                raise RuntimeError(f'Partial preflight output preserved: {smoke}')
            bench.state(status='preflight',dataset=dataset,category=category)
            bench.run(dict(mode='gpu_kdtree',dataset=dataset,category=category),smoke=True,worker=WORKER)
    comparisons=[]
    for dataset,category,baseline_name in CASES:
        item=dict(mode='gpu_kdtree',dataset=dataset,category=category)
        folder=ROOT/'gpu_kdtree'/dataset/category
        base=HERE/'results'/baseline_name/'hybrid/gpu_kdtree'/dataset/category
        prefix=HERE/'results/all_smoothing_cache_20261129/gpu_kdtree'/dataset/category
        assert all((path/'summary.json').is_file() for path in (base,prefix))
        if not (folder/'summary.json').exists():
            if folder.exists() and any(folder.iterdir()):
                raise RuntimeError(f'Partial output preserved: {folder}')
            bench.state(status='running',dataset=dataset,category=category,completed=len(comparisons),total=len(CASES))
            bench.run(item,worker=WORKER)
        old,early,new=(load(path/'summary.json') for path in (base,prefix,folder))
        assert old['status']==early['status']==new['status']=='complete'
        assert (old['train_count'],old['test_count'])==(early['train_count'],early['test_count'])==(new['train_count'],new['test_count'])
        assert load(base/'manifest.json')==load(prefix/'manifest.json')==load(folder/'manifest.json')
        e0,e1,e2=(load(path/'environment.json') for path in (base,prefix,folder))
        assert e0['args']==e1['args']==e2['args']
        assert e0['source_sha256']==e1['source_sha256']==e2['source_sha256']
        assert e1['memory_bank']==e2['memory_bank']
        assert e2['fps']['smoothing_sampler']=='native FPS 1024 within hybrid feature 4096'
        with (folder/'test_timings.csv').open(newline='') as stream:
            assert sum(1 for _ in csv.DictReader(stream))==new['test_count']
        assert len(list(Path(new['raw_assets']).glob('*.npz')))==new['test_count']
        a,b,c=(next(m for m in run['metrics'] if m['level']=='ALL') for run in (old,early,new))
        row=dict(dataset=dataset,category=category,test_count=new['test_count'])
        for k in ('object_auroc','point_auroc','point_ap'):
            row.update({'baseline_'+k+'_pct':100*a[k], 'prefix_'+k+'_pct':100*b[k],
                        'subset_fps_'+k+'_pct':100*c[k],
                        'subset_minus_baseline_'+k+'_pp':100*(c[k]-a[k]),
                        'subset_minus_prefix_'+k+'_pp':100*(c[k]-b[k])})
        for name,run in (('baseline',old),('prefix',early),('subset_fps',new)):
            row[name+'_inference_ms']=run['inference_mean_ms']
        row['subset_minus_baseline_inference_ms']=new['inference_mean_ms']-old['inference_mean_ms']
        row['subset_minus_prefix_inference_ms']=new['inference_mean_ms']-early['inference_mean_ms']
        comparisons.append(row)
        bench.writecsv(ROOT/'comparison.csv',comparisons)
        bench.state(status='running',dataset=dataset,category=category,completed=len(comparisons),total=len(CASES))
        print('VERIFIED',dataset,category,flush=True)
    bench.state(status='complete',completed=len(comparisons),total=len(CASES))
    print('BOTH CATEGORIES COMPLETE',flush=True)


if __name__=='__main__':main()
