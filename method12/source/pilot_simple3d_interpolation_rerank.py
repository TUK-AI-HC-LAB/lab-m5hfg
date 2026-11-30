"""Use a spatial index for candidates and audit legacy Float32 reranking."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

import cupy as cp
import numpy as np
import torch

from pilot_simple3d_indexed_interpolation import (
    HERE, MANIFEST, N_CHUNK, REPO, build, dense, install, ops, select, square_distance, timed, weights,
)

ORDERS = tuple(itertools.permutations((0,1,2)))
RERANK = cp.RawKernel(r'''
extern "C" __global__ void legacy(
  const float* x, const float* c, const float* xn, const float* cn,
  const long long* ids, int rows, int k, int a, int b, int e, float* out
) {
  const int j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j>=rows*k) return;
  const int row=j/k, id=ids[j];
  const float* q=x+3*row;
  const float* p=c+3*id;
  const float dot=fmaf(q[e],p[e],fmaf(q[b],p[b],__fmul_rn(q[a],p[a])));
  const float d=__fadd_rn(__fadd_rn(__fmul_rn(-2.f,dot),xn[row]),cn[id]);
  out[j]=fmaxf(d,1e-6f);
}
''','legacy',options=('--std=c++17',))


def ext(x):
    return cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream,device_id=x.device.index)


def candidates(tree,x,k):
    with ext(x):
        ds,idx=tree.query(cp.from_dlpack(x[0]),k=k,eps=0,p=2)
        return torch.from_dlpack(ds),torch.from_dlpack(idx).to(torch.int64).contiguous()


def revalue(x,c,xn,cn,idx,order):
    n,k=idx.shape
    out=torch.empty_like(idx,dtype=torch.float32)
    with ext(x):
        RERANK(((n*k+255)//256,),(256,),(
            cp.from_dlpack(x[0]),cp.from_dlpack(c[0]),cp.from_dlpack(xn),
            cp.from_dlpack(cn),cp.from_dlpack(idx),np.int32(n),np.int32(k),
            *(np.int32(a) for a in order),cp.from_dlpack(out)))
    return out


def calibrate(x,c,tree,k):
    q=x[:,:N_CHUNK].contiguous()
    _,idx=candidates(tree,q,k)
    expected=torch.gather(square_distance(q,c)[0],1,idx)
    qn=torch.sum(q**2,-1)[0]
    cn=torch.sum(c**2,-1)[0]
    return {''.join(map(str,a)):int((revalue(q,c,qn,cn,idx,a)!=expected).sum()) for a in ORDERS}


def interpolate(x,c,values,k,order,audit=False):
    tree=build(c)
    cx=torch.sum(c**2,-1)[0]
    # A conservative engineering margin for disagreement between Euclidean
    # distances and the Float32 norm/dot expression. Still audit parity.
    eps=32*torch.finfo(torch.float32).eps
    guard=cx.max()
    outs,all_ids,all_ds,counts=[],[],[],[]
    for start in range(0,x.shape[1],N_CHUNK):
        q=x[:,start:start+N_CHUNK].contiguous()
        qn=torch.sum(q**2,-1)[0]
        geom_sq,idx=candidates(tree,q,k)
        d=revalue(q,c,qn,cx,idx,order)
        ds,pos=torch.topk(d,4,dim=-1,largest=False,sorted=True)
        ids=torch.gather(idx,1,pos)[:,:3].contiguous()
        values_d=ds[:,:3].contiguous()
        ties=(ds[:,1:]==ds[:,:-1]).any(dim=1)
        # Unseen points cannot beat their KD boundary geometrically, but a
        # small gap is not sufficient to preserve the legacy distance order.
        boundary=geom_sq[:,-1].float().square()
        close=boundary-ds[:,-1] <= eps*(qn+guard)+1e-6
        uncertain=ties|close
        if uncertain.any().item():
            dd,ii=select(square_distance(q[:,uncertain].contiguous(),c))
            values_d[uncertain],ids[uncertain]=dd[0],ii[0]
        outs.append(weights(ids.unsqueeze(0),values_d.unsqueeze(0),values))
        if audit:
            all_ids.append(ids); all_ds.append(values_d)
            counts.append(dict(fallback=int(uncertain.sum()),ties=int(ties.sum()),close=int(close.sum())))
    out=torch.cat(outs,dim=2)
    return (out,torch.cat(all_ids).unsqueeze(0),torch.cat(all_ds).unsqueeze(0),counts) if audit else out


def report(x,c,values,k,order):
    ref,ref_i,ref_d=dense(x,c,values,True)
    new,new_i,new_d,counts=interpolate(x,c,values,k,order,True)
    gap=(new-ref).abs()
    change=ref_i!=new_i
    summary=dict(neighbor_order_diff=int(change.any(-1).sum()),
        neighbor_set_diff=int((ref_i.sort(-1).values!=new_i.sort(-1).values).any(-1).sum()),
        distance_row_diff=int((ref_d!=new_d).any(-1).sum()),
        score_diff=int((gap!=0).sum()),max_score_abs=float(gap.max()),mean_score_abs=float(gap.mean()),
        **{key:sum(chunk[key] for chunk in counts) for key in counts[0]})
    timing=[]
    for i in range(6):
        if i%2:
            _,fast=timed(lambda:interpolate(x,c,values,k,order))
            _,base=timed(lambda:dense(x,c,values))
        else:
            _,base=timed(lambda:dense(x,c,values))
            _,fast=timed(lambda:interpolate(x,c,values,k,order))
        timing.append(dict(dense_ms=base,indexed_ms=fast))
    return dict(**summary,timings=timing,
        medians={key:median(row[key] for row in timing) for key in timing[0]})


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--output',type=Path,required=True)
    a=arg.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.backends.cuda.matmul.allow_tf32=False
    sample,_=install(ops.furthest_point_sample,'hybrid')
    data=json.loads(MANIFEST.read_text())['test']
    rows=[]
    order=None
    for i in (0,65,129):
        xyz=np.loadtxt(data[i]['path'],dtype=np.float32)
        assert xyz.shape==(500000,3)
        for axis in range(3):
            xyz[:,axis]-=np.mean(xyz[:,axis])
        x=torch.from_numpy(xyz).cuda().unsqueeze(0).contiguous()
        c=x[:,sample(x,4096)[0].long()].contiguous()
        values=torch.rand((1,4096,1),device='cuda',generator=torch.Generator(device='cuda').manual_seed(420+i))
        candidates_count=8
        errors=calibrate(x,c,build(c),candidates_count)
        if order is None:
            order=tuple(map(int,min(errors,key=errors.get)))
        print('dot audit',i,errors,'used',order,flush=True)
        result=report(x,c,values,candidates_count,order)
        rows.append(dict(sample=i,dot_audit=errors,**result))
        print('result',i,result,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),HERE/'run_simple3d_interpolation_rerank.sh',
             HERE/'pilot_simple3d_indexed_interpolation.py',HERE/'run_simple3d_capsule_interp_top3.py',
             REPO/'feature_extractors/pointnet2_utils.py']
    a.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),candidate_count=8,
        dot_order=order,payload='seeded synthetic [0,1] center scores',rows=rows,
        source_sha256={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}),indent=2)+'\n')


if __name__=='__main__':
    main()
