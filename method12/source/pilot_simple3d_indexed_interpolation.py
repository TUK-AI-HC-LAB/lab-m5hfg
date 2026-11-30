"""Geometry-only pilot of CuPy GPU KD-tree 3-NN for the first interpolation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

import cupy as cp
from cupyx.scipy.spatial import KDTree
import numpy as np
import torch
from pointnet2_ops import pointnet2_utils as ops
from pilot_simple3d_fps_far_pruning import HERE, MANIFEST, timed
REPO=HERE.parents[2]/'Project/Simple3D-official-compatible-20261104'
sys.path.insert(0,str(REPO))
from feature_extractors.pointnet2_utils import index_points, square_distance
from run_simple3d_capsule_interp_top3 import select
from simple3d_shapenet_hybrid_fps import install

N_CHUNK = 50000


def weights(ids, ds, values):
    reciprocal=1.0/(ds+1e-8)
    w=reciprocal/torch.sum(reciprocal,dim=2,keepdim=True)
    return torch.sum(index_points(values,ids)*w[...,None],dim=2).permute(0,2,1)


def dense(x,c,values,audit=False):
    chunks,inds,dists=[],[],[]
    for start in range(0,x.shape[1],N_CHUNK):
        ds,ids=select(square_distance(x[:,start:start+N_CHUNK],c))
        chunks.append(weights(ids,ds,values))
        if audit:
            inds.append(ids); dists.append(ds)
    scores=torch.cat(chunks,dim=2)
    return (scores,torch.cat(inds,dim=1),torch.cat(dists,dim=1)) if audit else scores


def build(c):
    with cp.cuda.ExternalStream(torch.cuda.current_stream(c.device).cuda_stream,device_id=c.device.index):
        return KDTree(cp.from_dlpack(c[0]))


def indexed(tree,x,values,audit=False):
    with cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream,device_id=x.device.index):
        dist,ids=tree.query(cp.from_dlpack(x[0]),k=3,eps=0,p=2)
        ds=torch.from_dlpack(cp.maximum(dist.astype(cp.float32)**2,cp.float32(1e-6))).unsqueeze(0)
        indices=torch.from_dlpack(ids).to(torch.int64).unsqueeze(0)
        scores=weights(indices,ds,values)
    return (scores,indices,ds) if audit else scores


def compare(x,c,values):
    ref,tree_result=dense(x,c,values,True),indexed(build(c),x,values,True)
    v,ids,ds=ref
    w,other,dist=tree_result
    gap=(v-w).abs()
    index_diff=(ids!=other).any(-1)
    set_diff=(ids.sort(-1).values!=other.sort(-1).values).any(-1)
    result=dict(queries=x.shape[1],centers=c.shape[1],indices_order_diff=int(index_diff.sum()),
        indices_set_diff=int(set_diff.sum()),score_exact_diff=int((gap!=0).sum()),
        max_abs_score_error=float(gap.max()),mean_abs_score_error=float(gap.mean()),
        p99_abs_score_error=float(torch.quantile(gap.flatten(),0.99)),
        max_abs_distance_difference_where_indices_match=float((ds[~index_diff]-dist[~index_diff]).abs().max()))
    timings=[]
    for repeat in range(6):
        if repeat%2==0:
            _,reference=timed(lambda:dense(x,c,values))
        tree,setup=timed(lambda:build(c))
        _,query=timed(lambda:indexed(tree,x,values))
        if repeat%2:
            _,reference=timed(lambda:dense(x,c,values))
        timings.append(dict(dense_top3_ms=reference,tree_build_ms=setup,
                            tree_query_and_weights_ms=query,tree_total_ms=setup+query))
    result['timings']=timings
    result['medians']={k:median(t[k] for t in timings) for k in timings[0]}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.backends.cuda.matmul.allow_tf32=False
    sample,_=install(ops.furthest_point_sample,'hybrid')
    data=json.loads(MANIFEST.read_text())['test']
    rows=[]
    for i in (0,65,129):
        pc=np.loadtxt(data[i]['path'],dtype=np.float32)
        assert pc.shape==(500000,3)
        for axis in range(3):
            pc[:,axis]-=np.mean(pc[:,axis])
        x=torch.from_numpy(pc).cuda().unsqueeze(0).contiguous()
        c=x[:,sample(x,4096)[0].long()].contiguous()
        # Controlled diagnostic payload; no claim about real anomaly maps or AUROC.
        rng=torch.Generator(device='cuda').manual_seed(420+i)
        scores=torch.rand((1,4096,1),device='cuda',generator=rng)
        row=dict(sample=i,**compare(x,c,scores))
        rows.append(row)
        print(row,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),HERE/'run_simple3d_indexed_interpolation_pilot.sh',
             HERE/'simple3d_shapenet_hybrid_fps.py',HERE/'run_simple3d_capsule_interp_top3.py',
             REPO/'feature_extractors/pointnet2_utils.py']
    a.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),payload='seeded synthetic [0,1] center scores',
        rows=rows,source_sha256={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}),
        indent=2)+'\n')


if __name__=='__main__':
    main()
