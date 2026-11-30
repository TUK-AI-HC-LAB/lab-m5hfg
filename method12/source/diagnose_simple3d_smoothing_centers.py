"""Compare original and cached smoothing centers/maps on identical defect clouds.

This is analysis only: the saved per-point scores are read without rerunning
Simple3D, and only the two FPS center selections are recomputed on the inputs.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from pointnet2_ops import pointnet2_utils
from simple3d_shapenet_hybrid_fps import install as install_hybrid

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/smoothing_center_diagnosis_20261129'
FIGURES=HERE.parent/'markdown/images/smoothing_center_diagnosis_20261129'
RUNS=HERE/'results'
CONFIG={
    'minishift':('plastic_cylinder','minishift_hybrid_fps_20261112',[31,71]),
    'shapenet':('tap0','shapenet_hybrid_fps_20261111',[20,32]),
}


def write_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def load_points(path,dataset):
    if dataset=='minishift':
        points=np.loadtxt(path,dtype=np.float32)
        points-=points.mean(axis=0,keepdims=True)
    else:
        points=np.loadtxt(path,dtype=np.float32,delimiter=',')[:,:3]
    assert points.ndim==2 and points.shape[1]==3 and np.isfinite(points).all()
    return np.ascontiguousarray(points)


def selected_centers(points):
    xyz=torch.from_numpy(points).unsqueeze(0).cuda()
    select,_=install_hybrid(pointnet2_utils.furthest_point_sample,'hybrid')
    with torch.inference_mode():
        original=pointnet2_utils.furthest_point_sample(xyz,1024).long()[0].cpu().numpy()
        feature=select(xyz,4096).long()[0].cpu().numpy()
    assert len(set(original))==1024 and len(set(feature))==4096
    return original,feature[:1024],feature


def distances(points,centers,mask,normal_sample):
    tree=cKDTree(points[centers])
    defect=tree.query(points[mask],workers=4)[0]
    normal=tree.query(points[normal_sample],workers=4)[0]
    return dict(defect_median=float(np.median(defect)),defect_p95=float(np.percentile(defect,95)),
                normal_median=float(np.median(normal)),normal_p95=float(np.percentile(normal,95)),
                defect_centers=int(mask[centers].sum()))


def project(points,selected):
    center=points.mean(axis=0)
    cov=np.cov(points[selected].T)
    values,vectors=np.linalg.eigh(cov)
    basis=vectors[:,np.argsort(values)[-2:]]
    return (points-center)@basis,basis


def figure(dataset,category,index,points,gt,old_score,new_score,old_idx,new_idx):
    rng=np.random.default_rng(42)
    normal=np.flatnonzero(~gt)
    shown=np.unique(np.r_[np.flatnonzero(gt),rng.choice(normal,min(len(normal),50000),replace=False)])
    xy,_=project(points,shown)
    z=np.r_[old_score[shown],new_score[shown]]
    lo,hi=np.percentile(z,[1,99.5])
    if hi<=lo:hi=lo+1
    delta=new_score-old_score
    lim=max(abs(np.percentile(delta[shown],1)),abs(np.percentile(delta[shown],99)),1e-6)
    fig,axes=plt.subplots(2,3,figsize=(17,10),sharex=True,sharey=True,layout='constrained')
    fig.suptitle(f'{dataset}/{category} test #{index} — identical point cloud and labels',fontsize=16)
    for ax in axes.flat:
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('PCA axis 1');ax.set_ylabel('PCA axis 2')
    axes[0,0].scatter(xy[shown,0],xy[shown,1],s=.35,c='#c7c7c7',rasterized=True)
    axes[0,0].scatter(xy[gt,0],xy[gt,1],s=1,c='#e31a1c',rasterized=True)
    axes[0,0].set_title('Ground-truth defect (red)')
    for ax,score,title in [(axes[0,1],old_score,'Original smoothing score'),
                            (axes[0,2],new_score,'Cached-prefix smoothing score')]:
        im=ax.scatter(xy[shown,0],xy[shown,1],s=.7,c=score[shown],cmap='viridis',
                      vmin=lo,vmax=hi,rasterized=True)
        ax.set_title(title)
    fig.colorbar(im,ax=[axes[0,1],axes[0,2]],label='anomaly score (shared scale)',shrink=.75)
    for ax,idx,title in [(axes[1,0],old_idx,'Original full-cloud FPS: 1,024 centers'),
                         (axes[1,1],new_idx,'Reused feature-FPS prefix: 1,024 centers')]:
        ax.scatter(xy[shown,0],xy[shown,1],s=.2,c='#bdbdbd',rasterized=True)
        ax.scatter(xy[gt,0],xy[gt,1],s=.4,c='#e31a1c',rasterized=True)
        ax.scatter(xy[idx,0],xy[idx,1],s=8,c='#0066cc',alpha=.75,linewidths=0,rasterized=True)
        ax.set_title(title+' (blue)')
    im=axes[1,2].scatter(xy[shown,0],xy[shown,1],s=.7,c=delta[shown],cmap='coolwarm',
                          vmin=-lim,vmax=lim,rasterized=True)
    axes[1,2].set_title('Cached − original anomaly score')
    fig.colorbar(im,ax=axes[1,2],label='score difference',shrink=.75)
    output=FIGURES/f'{dataset}_{category}_{index:05d}.png'
    fig.savefig(output,dpi=150)
    plt.close(fig)
    return output


def main():
    ROOT.mkdir(parents=True,exist_ok=True);FIGURES.mkdir(parents=True,exist_ok=True)
    sample_rows=[];center_rows=[]
    for dataset,(category,baseline_name,selected) in CONFIG.items():
        old=RUNS/baseline_name/'hybrid/gpu_kdtree'/dataset/category
        new=RUNS/'all_smoothing_cache_20261129/gpu_kdtree'/dataset/category
        a=json.loads((old/'summary.json').read_text());b=json.loads((new/'summary.json').read_text())
        assert json.loads((old/'manifest.json').read_text())==json.loads((new/'manifest.json').read_text())
        aa=Path(a['raw_assets']);bb=Path(b['raw_assets'])
        with (new/'test_timings.csv').open(newline='') as stream:
            tests=list(csv.DictReader(stream))
        for row in tests:
            i=int(row['index'])
            if int(row['label'])!=1:continue
            with np.load(aa/f'{i:05d}.npz') as x,np.load(bb/f'{i:05d}.npz') as y:
                gt=x['labels'].astype(bool)
                assert np.array_equal(gt,y['labels'])
                if not gt.any() or gt.all():continue
                oscore=x['scores'].astype(np.float32)
                nscore=y['scores'].astype(np.float32)
            k=int(gt.sum())
            otop=np.argpartition(oscore,-k)[-k:]
            ntop=np.argpartition(nscore,-k)[-k:]
            sample_rows.append(dict(dataset=dataset,category=category,index=i,path=row['path'],
                points=len(gt),defect_points=k,
                original_ap=average_precision_score(gt,oscore),cached_ap=average_precision_score(gt,nscore),
                original_auroc=roc_auc_score(gt,oscore),cached_auroc=roc_auc_score(gt,nscore),
                original_recall_at_defect_count=float(gt[otop].mean()),
                cached_recall_at_defect_count=float(gt[ntop].mean())))
            if i not in selected:continue
            points=load_points(row['path'],dataset)
            assert len(points)==len(gt)
            oi,ni,feature=selected_centers(points)
            rng=np.random.default_rng(42)
            normal=np.flatnonzero(~gt)
            normal_sample=rng.choice(normal,min(len(normal),100000),replace=False)
            od=distances(points,oi,gt,normal_sample)
            nd=distances(points,ni,gt,normal_sample)
            image=figure(dataset,category,i,points,gt,oscore,nscore,oi,ni)
            center_rows.append(dict(dataset=dataset,category=category,index=i,path=row['path'],
                points=len(points),defect_points=int(gt.sum()),
                shared_center_count=len(set(oi)&set(ni)),
                original_defect_score_mean=float(oscore[gt].mean()),
                cached_defect_score_mean=float(nscore[gt].mean()),
                original_normal_score_mean=float(oscore[~gt].mean()),
                cached_normal_score_mean=float(nscore[~gt].mean()),
                figure=str(image),
                **{'original_'+k:v for k,v in od.items()},
                **{'cached_'+k:v for k,v in nd.items()}))
            print('FIGURE',image,flush=True)
    write_csv(ROOT/'all_defect_sample_metrics.csv',sample_rows)
    write_csv(ROOT/'selected_center_coverage.csv',center_rows)
    provenance=dict(experiment='original vs cached smoothing centers on identical test clouds',
        selected={k:dict(category=v[0],indices=v[2]) for k,v in CONFIG.items()},
        selection_rule='plastic_cylinder: worst AP and worst subtle defect; tap0: two largest AP drops',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print('COMPLETE',len(sample_rows),'defect samples,',len(center_rows),'figures',flush=True)


if __name__=='__main__':main()
