// Exact grouped FPS: skip distance updates that cannot reduce any cached score.
#include <cuda_runtime.h>

__device__ unsigned tie_rank(int i, int threads) {
    return (__brev(unsigned(i) & (threads - 1)) >> 16) * 65536u
           + unsigned(i) / threads;
}

__device__ unsigned long long score_key(float score, int id, int threads) {
    if (score < 0) return 0;
    return (static_cast<unsigned long long>(__float_as_uint(score)) << 32)
           | (0xffffffffu - tie_rank(id, threads));
}

extern "C" __global__ void fps_skip_updates(
    const float* __restrict__ xyz, const int* __restrict__ ids,
    const int* __restrict__ offsets, const float* __restrict__ boxes,
    const float* __restrict__ original, int groups, int n, int count, int nt,
    float* __restrict__ nearest, int* __restrict__ out, int* __restrict__ updates
) {
    __shared__ float max_score[512];
    __shared__ unsigned long long max_key[512], best;
    __shared__ int selected;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int g = t; g < groups; g += blockDim.x) {
        max_score[g] = 1e10f;
        max_key[g] = 0;
        updates[g] = 0;
    }
    for (int p = t; p < n; p += blockDim.x) nearest[p] = 1e10f;
    if (t == 0) { out[0] = 0; selected = 0; }
    __syncthreads();
    for (int step = 1; step < count; ++step) {
        const int center = selected;
        const float sx = original[3*center], sy = original[3*center+1], sz = original[3*center+2];
        if (t == 0) best = 0;
        __syncthreads();
        unsigned long long warp_key = 0;
        for (int g = warp; g < groups; g += blockDim.x/32) {
            int scan = 0;
            if (lane == 0) {
                const float* b = boxes + 6*g;
                const double x = fmax(0.0, fmax(double(b[0])-sx, double(sx)-b[3]));
                const double y = fmax(0.0, fmax(double(b[1])-sy, double(sy)-b[4]));
                const double z = fmax(0.0, fmax(double(b[2])-sz, double(sz)-b[5]));
                const double lb = (x*x+y*y+z*z)*(1.0-1e-6)-1e-30;
                // Every point's old distance is <= max_score. If the new
                // center is farther than that for the whole box, all old
                // exact distances and the old winner remain valid.
                scan = (step == 1 || __double2float_rd(lb) <= max_score[g]);
            }
            scan = __shfl_sync(0xffffffff, scan, 0);
            if (scan) {
                float top = -1.f;
                int id = 0;
                for (int p = offsets[g]+lane; p < offsets[g+1]; p += 32) {
                    const float x = xyz[3*p], y = xyz[3*p+1], z = xyz[3*p+2];
                    if (x*x+y*y+z*z <= 1e-3) continue;
                    const float a = x-sx, b = y-sy, c = z-sz;
                    const float d = fminf(nearest[p], a*a+b*b+c*c);
                    nearest[p] = d;
                    const int i = ids[p];
                    if (d > top || (d == top && tie_rank(i, nt) < tie_rank(id, nt))) {
                        top = d; id = i;
                    }
                }
                unsigned long long key = score_key(top, id, nt);
                for (int hop = 16; hop; hop >>= 1) {
                    const auto other = __shfl_down_sync(0xffffffff, key, hop);
                    if (other > key) key = other;
                }
                if (lane == 0) {
                    ++updates[g];
                    max_key[g] = key;
                    max_score[g] = key ? __uint_as_float(unsigned(key >> 32)) : -1.f;
                }
            }
            if (lane == 0 && max_key[g] > warp_key) warp_key = max_key[g];
        }
        if (lane == 0 && warp_key) atomicMax(&best, warp_key);
        __syncthreads();
        if (t == 0) {
            if (!best) selected = 0;
            else {
                const unsigned r = 0xffffffffu - unsigned(best);
                selected = int((__brev(r >> 16) >> 16) + (r & 65535u) * nt);
            }
            out[step] = selected;
        }
        __syncthreads();
    }
}
