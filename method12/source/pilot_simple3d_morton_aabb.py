"""Capsule: same Morton membership, change only cluster bounds."""
import argparse
import itertools
from pathlib import Path
from statistics import median, mean
import cupy as cp
import numpy as np
import torch
from pilot_simple3d_morton_groups import bench, step, kernel, timed, search
from simple3d_morton_groups import indexing as sphere, BOUNDS, spread
from diagnose_simple3d_step_traversal import instrument

ROOT=bench.HERE/'results/morton_aabb_capsule'
NAMES=('lloyd','sphere','aabb')
OPTS=('--std=c++17','--fmad=false','-I/home/test/simple3d-native-toolkit/targets/x86_64-linux/include')


def box_builder():
    code=BOUNDS.code.replace('double* radius','double* upper')
    start=code.index(' if(t==0)for(int a=0;')
    code=code[:start]+''' if(t==0)for(int a=0;a<3;++a) {
 centers[3*g+a]=low[a][0]; upper[3*g+a]=high[a][0]; }
 }'''
    return cp.RawKernel(code,'bounds',options=OPTS)


def box(x,p,fn):
    lo=x.min(axis=0);span=x.max(axis=0)-lo
    q=cp.clip((x-lo)/cp.maximum(span,cp.float32(1e-20))*1023,0,1023).astype(cp.uint32)
    keys=spread(q[:,0]) | (spread(q[:,1])<<1) | (spread(q[:,2])<<2)
    members=cp.argsort(keys,kind='stable').astype(cp.int32)
    offsets=(cp.arange(p+1,dtype=cp.int64)*len(x)//p).astype(cp.int32)
    lower=cp.empty((p,3),cp.float32);upper=cp.empty((p,3),cp.float64)
    fn((p,),(128,),(x,members,offsets,lower,upper))
    return lower,upper,offsets,members


def aabb_code(code):
    start=code.index('        double a=X-centers')
    end=code.index(' order[c]=c;',start)
    return code[:start]+'''        double a=fmax(0.,fmax((double)centers[3*c]-X,X-rad[3*c]));
        double b=fmax(0.,fmax((double)centers[3*c+1]-Y,Y-rad[3*c+1]));
        double d=fmax(0.,fmax((double)centers[3*c+2]-Z,Z-rad[3*c+2]));
        double b2=a*a+b*b+d*d;
        bound[c]=fmax(0.,b2-1e-12*b2);'''+code[end:]


def main():
    global ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='')
    opts=parser.parse_args()
    if opts.tag:
        assert opts.tag.isalnum()
        ROOT=ROOT.with_name(ROOT.name+'_'+opts.tag)
    ROOT.mkdir(parents=True)
    torch.set_num_threads(4)
    sources=[Path(__file__),*(bench.HERE/n for n in ('simple3d_morton_groups.py','simple3d_step_index.cu',
        'pilot_simple3d_step_radix.py','measure_simple3d_capsule_step.py','diagnose_simple3d_step_traversal.py'))]
    bench.atomic(ROOT/'plan.json',dict(samples=[0,65,129],variants=NAMES,groups=512,repeats=6,
        pass_gate='All exact and median build+query faster than Lloyd on all 3',
        hypothesis='Tighter bounds reduce visited groups without changing group membership',
        sources={p.name:bench.sha(p) for p in sources}))
    code=kernel().code
    base=cp.RawKernel(code,'search',options=OPTS)
    other=cp.RawKernel(aabb_code(code),'search',options=OPTS)
    debug=[cp.RawKernel(instrument(c).code,'search',options=OPTS) for c in (code,aabb_code(code))]
    builder=box_builder()
    for case in ('uniform','duplicates','thin'):
        x=cp.random.RandomState(81).random_sample((1024,3),dtype=cp.float32)
        if case=='duplicates': x[1:8]=x[0]
        if case=='thin': x[:,2]*=cp.float32(1e-5)
        ref=cp.argsort(step.squared(x[:,None].astype(cp.float64),x[None].astype(cp.float64)),axis=1,kind='stable')[:,:120]
        assert bool(cp.all(search(other,x,box(x,64,builder),64)==ref)),case
    args=step.SimpleNamespace(dataset='minishift',device='cuda:0',num_group=4096,group_size=128,
        max_nn=40,use_LFSA=True,use_MSND=True,num_MSND=2,feature='FPFH',level='ALL',vis_save=False)
    ds=step.PatchCore(args=args).get_dataloader('minishift','test','capsule','ALL').dataset
    rows=[];repeats=[]
    for sample in (0,65,129):
        xyz,_,label,path=ds[sample];x=cp.asarray(xyz,dtype=cp.float32)
        def build(v):
            if v=='lloyd':return step.indexing(x,512,50)
            if v=='sphere':return sphere(x,512)
            return box(x,512,builder)
        def fn(v):return other if v=='aabb' else base
        indices={v:build(v) for v in NAMES}
        assert all(bool(cp.array_equal(a,b)) for a,b in zip(indices['sphere'][2:],indices['aabb'][2:]))
        lo,hi,offs,ids=indices['aabb']
        owner=cp.repeat(cp.arange(512),offs[1:]-offs[:-1])
        assert bool(cp.all((x[ids]>=lo[owner])&(x[ids]<=hi[owner])))
        reference=search(base,x,indices['lloyd'],512)
        for v in NAMES[1:]:assert bool(cp.array_equal(reference,search(fn(v),x,indices[v],512)))
        for repeat,order in enumerate(itertools.permutations(NAMES)):
            for pos,v in enumerate(order):
                idx,b=timed(lambda:build(v))
                out,q=timed(lambda:search(fn(v),x,idx,512))
                assert bool(cp.array_equal(reference,out)),(sample,v,repeat)
                repeats.append(dict(sample=sample,repeat=repeat,position=pos,variant=v,build_ms=b,query_ms=q,total_ms=b+q))
                del out,idx
        for v in NAMES:
            out=cp.empty_like(reference);counts=cp.empty((len(x),3),cp.uint64)
            debug[v=='aabb']((len(x),),(128,),(x,*indices[v],np.int32(512),np.int32(len(x)),out,counts))
            check=step.validate(x,reference,out,np.asarray(xyz))
            assert check['order_diff']==0 and all(check[f'fpfh{k}_diff_rows']==0 for k in (40,80,120))
            sub=[r for r in repeats if r['sample']==sample and r['variant']==v]
            row=dict(sample=sample,path=str(path),label=int(label),points=len(x),variant=v,
                **{k:median(r[k] for r in sub) for k in ('build_ms','query_ms','total_ms')},
                **dict(zip(('visited_groups','candidate_distances','candidate_merges'),cp.asnumpy(counts.mean(axis=0)).tolist())),**check)
            rows.append(row);print(row,flush=True)
            del out,counts
        bench.writecsv(ROOT/'samples.csv',rows);bench.writecsv(ROOT/'repeats.csv',repeats)
        del x,indices,reference
    totals={v:mean(r['total_ms'] for r in rows if r['variant']==v) for v in NAMES}
    passes=all(next(r['total_ms'] for r in rows if r['sample']==i and r['variant']=='aabb')<
        next(r['total_ms'] for r in rows if r['sample']==i and r['variant']=='lloyd') for i in (0,65,129))
    bench.atomic(ROOT/'summary.json',dict(total_ms=totals,all_neighbors_and_fpfh_exact=True,pass_gate=passes))


if __name__=='__main__':main()
