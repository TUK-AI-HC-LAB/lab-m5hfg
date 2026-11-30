"""Index-only alternative to Lloyd clustering; exact query kernel unchanged.

Morton quantization is used ONLY to order original point IDs. Distances,
descriptors and bounding spheres always use the unchanged Float32 coordinates.
This is a flat balanced grouping experiment, not a complete LBVH algorithm.
"""
import cupy as cp
import numpy as np

BOUNDS=cp.RawKernel(r'''
extern "C" __global__ void bounds(const float* x,const int* members,
 const int* offsets,float* centers,double* radius) {
 int g=blockIdx.x,t=threadIdx.x;
 __shared__ float low[3][128],high[3][128],center[3];
 __shared__ double radii[128];
 for(int a=0;a<3;++a) {low[a][t]=1.0f/0.0f;high[a][t]=-1.0f/0.0f;}
 for(int i=offsets[g]+t;i<offsets[g+1];i+=128) {
  int p=members[i];
  for(int a=0;a<3;++a) {float v=x[3*p+a];low[a][t]=fminf(low[a][t],v);high[a][t]=fmaxf(high[a][t],v);}
 }
 __syncthreads();
 for(int s=64;s;s/=2) {
  if(t<s)for(int a=0;a<3;++a) {low[a][t]=fminf(low[a][t],low[a][t+s]);high[a][t]=fmaxf(high[a][t],high[a][t+s]);}
  __syncthreads();
 }
 if(t==0)for(int a=0;a<3;++a) {center[a]=(float)(((double)low[a][0]+(double)high[a][0])*.5);centers[3*g+a]=center[a];}
 __syncthreads();
 double r=0.;
 for(int i=offsets[g]+t;i<offsets[g+1];i+=128) {
  int p=members[i];double a=(double)x[3*p]-center[0],b=(double)x[3*p+1]-center[1],c=(double)x[3*p+2]-center[2];
  r=fmax(r,sqrt(a*a+b*b+c*c));
 }
 radii[t]=r;__syncthreads();
 for(int s=64;s;s/=2) {if(t<s)radii[t]=fmax(radii[t],radii[t+s]);__syncthreads();}
 if(t==0)radius[g]=nextafter(radii[0],1.0/0.0);
}''','bounds',options=('--std=c++17','--fmad=false'))


def spread(value):
    value=(value | (value<<16)) & 0x030000ff
    value=(value | (value<<8)) & 0x0300f00f
    value=(value | (value<<4)) & 0x030c30c3
    return (value | (value<<2)) & 0x09249249


def indexing(x,p=512):
    n=len(x)
    if not (0<p<=512 and n>=p):raise ValueError('Requires1..512 nonempty groups')
    lo=x.min(axis=0);span=x.max(axis=0)-lo
    quant=cp.clip((x-lo)/cp.maximum(span,cp.float32(1e-20))*1023,0,1023).astype(cp.uint32)
    keys=spread(quant[:,0]) | (spread(quant[:,1])<<1) | (spread(quant[:,2])<<2)
    members=cp.argsort(keys,kind='stable').astype(cp.int32)
    offsets=(cp.arange(p+1,dtype=cp.int64)*n//p).astype(cp.int32)
    centers=cp.empty((p,3),cp.float32);radius=cp.empty(p,cp.float64)
    BOUNDS((p,),(128,),(x,members,offsets,centers,radius))
    return centers,radius,offsets,members


def verify_index(x,index,p):
    center,radius,offsets,members=index
    assert center.shape==(p,3) and radius.shape==(p,) and offsets.shape==(p+1,)
    assert bool(cp.all(cp.isfinite(center))) and bool(cp.all(cp.isfinite(radius)))
    assert int(offsets[0])==0 and int(offsets[-1])==len(x)
    assert bool(cp.all(offsets[1:]>offsets[:-1]))
    assert bool(cp.all(cp.sort(members)==cp.arange(len(x),dtype=cp.int32)))
    owner=cp.repeat(cp.arange(p,dtype=cp.int32),offsets[1:]-offsets[:-1])
    d=x[members].astype(cp.float64)-center[owner].astype(cp.float64)
    assert bool(cp.all(cp.sqrt(cp.sum(d*d,axis=1))<=radius[owner]))
    return dict(covered_points=len(x),groups=p,all_points_covered_once=True,
        conservative_spheres=True,min_group=int(cp.min(offsets[1:]-offsets[:-1])),
        max_group=int(cp.max(offsets[1:]-offsets[:-1])),mean_sphere_radius=float(radius.mean()))
