// Flat Morton groups, AABB score bounds and lazily updated exact FPS distances.
#include <cuda_runtime.h>

extern "C" __global__ void far_fps_boxes(
    const float* xyz, const int* offsets, int groups, float* boxes
) {
    const int g=blockIdx.x, t=threadIdx.x;
    if(g>=groups) return;
    __shared__ float lo[3][128], hi[3][128];
    for(int a=0;a<3;++a) {lo[a][t]=1.0f/0.0f; hi[a][t]=-1.0f/0.0f;}
    for(int i=offsets[g]+t;i<offsets[g+1];i+=128)
        for(int a=0;a<3;++a) {
            const float v=xyz[3*i+a];
            lo[a][t]=fminf(lo[a][t],v); hi[a][t]=fmaxf(hi[a][t],v);
        }
    __syncthreads();
    for(int hop=64;hop;hop>>=1) {
        if(t<hop) for(int a=0;a<3;++a) {
            lo[a][t]=fminf(lo[a][t],lo[a][t+hop]); hi[a][t]=fmaxf(hi[a][t],hi[a][t+hop]);
        }
        __syncthreads();
    }
    if(t<3) {boxes[6*g+t]=lo[t][0]; boxes[6*g+t+3]=hi[t][0];}
}

__device__ unsigned rank_id(int i, int native_threads) {
    return (__brev(unsigned(i) & (native_threads-1)) >> 16) * 65536u
           + (unsigned(i) / native_threads);
}

__device__ bool wins(float d, int i, float old, int oi, int nt) {
    return d > old || (d == old && rank_id(i, nt) < rank_id(oi, nt));
}

__device__ void warp_best(float &score, int &id, int nt) {
    for (int hop=16; hop; hop>>=1) {
        const float s=__shfl_down_sync(0xffffffff,score,hop);
        const int i=__shfl_down_sync(0xffffffff,id,hop);
        if (wins(s,i,score,id,nt)) {score=s; id=i;}
    }
}

__device__ void scan(
    int g, int step, int lane, int nt, const float* xyz, const int* ids,
    const int* offsets, const int* out, const float* original,
    float* nearest, int* done, float* upper, float* best, int* winner,
    unsigned long long* work, int* visits
) {
    const int from=done[g];
    float score=-1.f;
    int id=0;
    unsigned long long checks=0;
    for (int p=offsets[g]+lane; p<offsets[g+1]; p+=32) {
        const float x=xyz[3*p], y=xyz[3*p+1], z=xyz[3*p+2];
        if (x*x+y*y+z*z<=1e-3) continue;
        float m=nearest[p];
        for (int j=from;j<step;++j) {
            const int s=out[j];
            const float a=x-original[3*s], b=y-original[3*s+1], c=z-original[3*s+2];
            m=fminf(m,a*a+b*b+c*c);
        }
        checks+=step-from;
        nearest[p]=m;
        if (wins(m,ids[p],score,id,nt)) { score=m; id=ids[p]; }
    }
    warp_best(score,id,nt);
    for (int hop=16;hop;hop>>=1) checks+=__shfl_down_sync(0xffffffff,checks,hop);
    if (lane==0) {
        done[g]=step; upper[g]=score; best[g]=score; winner[g]=id;
        work[g]+=checks; ++visits[g];
    }
}

extern "C" __global__ void far_fps(
    const float* xyz, const int* ids, const int* offsets, const float* boxes,
    const float* original, int groups, int n, int count, int nt,
    float* nearest, int* out, unsigned long long* work, int* visits
) {
    __shared__ float upper[512], best[512], threshold;
    __shared__ int done[512], winner[512], seed, selected;
    // Combined positive-float bits + tie priority, for block-wide max.
    __shared__ unsigned long long packed;
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    for(int g=tid;g<groups;g+=blockDim.x) {
        upper[g]=1e10f; done[g]=0; work[g]=0; visits[g]=0;
    }
    for(int p=tid;p<n;p+=blockDim.x) nearest[p]=1e10f;
    if(tid==0) {out[0]=0; selected=0;}
    __syncthreads();
    for(int step=1;step<count;++step) {
        if(tid==0) packed=0;
        const int last=selected;
        const float sx=original[3*last], sy=original[3*last+1], sz=original[3*last+2];
        __syncthreads();
        for(int g=tid;g<groups;g+=blockDim.x) {
            const float* b=boxes+6*g;
            const double x=fmax(fabs(double(sx)-b[0]),fabs(double(sx)-b[3]));
            const double y=fmax(fabs(double(sy)-b[1]),fabs(double(sy)-b[4]));
            const double z=fmax(fabs(double(sz)-b[2]),fabs(double(sz)-b[5]));
            // Round upward with slack for the float32 distance evaluation.
            const double d=x*x+y*y+z*z;
            upper[g]=fminf(upper[g], __double2float_ru(d*(1.0+1e-6)+1e-30));
            best[g]=-1.f; winner[g]=0;
            if(upper[g]>=0)
                atomicMax(&packed,(static_cast<unsigned long long>(__float_as_uint(upper[g]))<<32)
                    | unsigned(512-g));
        }
        __syncthreads();
        if(tid==0) seed=packed?512-int(unsigned(packed)):0;
        __syncthreads();
        if(warp==0) scan(seed,step,lane,nt,xyz,ids,offsets,out,original,nearest,done,upper,best,winner,work,visits);
        __syncthreads();
        if(tid==0) {threshold=best[seed]; packed=0;}
        __syncthreads();
        for(int g=warp;g<groups;g+=blockDim.x/32) {
            if(g!=seed && upper[g]>=threshold && upper[g]>=0)
                scan(g,step,lane,nt,xyz,ids,offsets,out,original,nearest,done,upper,best,winner,work,visits);
        }
        __syncthreads();
        for(int g=tid;g<groups;g+=blockDim.x) {
            if(best[g]>=0) {
                const unsigned key=0xffffffffu-rank_id(winner[g],nt);
                atomicMax(&packed,(static_cast<unsigned long long>(__float_as_uint(best[g]))<<32)|key);
            }
        }
        __syncthreads();
        if(tid==0) {
            if(!packed) selected=0;
            else {
                const unsigned r=0xffffffffu-unsigned(packed);
                selected=int((__brev(r>>16)>>16)+(r&65535u)*nt);
            }
            out[step]=selected;
        }
        __syncthreads();
    }
}
