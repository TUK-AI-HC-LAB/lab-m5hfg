"""Check whether FPS(1024) on hybrid feature 4096 repeats its prefix."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pointnet2_ops import pointnet2_utils

from simple3d_smoothing_cache_prefix_all import install as prefix_install
from simple3d_smoothing_fps_within_feature4096 import install as subset_install

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'
CASES=(('minishift','plastic_cylinder',[31,71]),('shapenet','tap0',[20,32]))


def points(path,dataset):
    if dataset=='minishift':
        xyz=np.loadtxt(path,dtype=np.float32)
        xyz-=xyz.mean(axis=0,keepdims=True)
    else:
        xyz=np.loadtxt(path,dtype=np.float32,delimiter=',')[:,:3]
    return torch.from_numpy(np.ascontiguousarray(xyz)).unsqueeze(0).cuda()


def main():
    result=dict(cases=[],source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (HERE/'simple3d_smoothing_cache_prefix_all.py',HERE/'simple3d_smoothing_fps_within_feature4096.py')})
    for dataset,category,examples in CASES:
        old=ROOT/'all_smoothing_cache_20261129/gpu_kdtree'/dataset/category
        new=ROOT/'smoothing_feature4096_fps1024_20261129/gpu_kdtree'/dataset/category
        a=json.loads((old/'summary.json').read_text());b=json.loads((new/'summary.json').read_text())
        aa=Path(a['raw_assets']);bb=Path(b['raw_assets'])
        tests=list(csv.DictReader((old/'test_timings.csv').open()))
        assert len(tests)==a['test_count']==b['test_count']
        equal=0;max_diff=0.0
        for row in tests:
            i=int(row['index'])
            with np.load(aa/f'{i:05d}.npz') as x,np.load(bb/f'{i:05d}.npz') as y:
                assert np.array_equal(x['labels'],y['labels'])
                scores0,scores1=x['scores'],y['scores']
                if np.array_equal(scores0,scores1):equal+=1
                max_diff=max(max_diff,float(np.max(np.abs(scores0-scores1))))
        centers=[]
        for i in examples:
            xyz=points(tests[i]['path'],dataset)
            prefix,_=prefix_install(pointnet2_utils.furthest_point_sample)
            subset,_=subset_install(pointnet2_utils.furthest_point_sample)
            with torch.inference_mode():
                f0=prefix(xyz,4096);p=prefix(xyz,1024)
                f1=subset(xyz,4096);s=subset(xyz,1024)
            centers.append(dict(index=i,feature4096_equal=bool(torch.equal(f0,f1)),
                                smoothing1024_equal=bool(torch.equal(p,s)),
                                smoothing_shared=int(torch.isin(p,s).sum().item())))
        result['cases'].append(dict(dataset=dataset,category=category,test_count=len(tests),
                                    identical_score_arrays=equal,max_absolute_score_difference=max_diff,
                                    selected_center_checks=centers))
        print(dataset,category,equal,'/',len(tests),'identical score arrays',flush=True)
    out=ROOT/'smoothing_feature4096_fps1024_20261129/equivalence_check.json'
    out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
