// Paper-derived spherical-voxel FPS pilot. Not the authors' RadiusFPS-G code.
// Only the FPS selection is changed; all Simple3D geometry/scoring stays intact.
extern "C" __global__ void update_voxels(
    const float* xyz, const int* original, const int* starts, const int* counts,
    const float* centers, float* point_d2, float* voxel_d2,
    const int* selected, const int iteration, const int n_voxels,
    const float radius, const int initialize) {
  int v = blockIdx.x;
  if (v >= n_voxels) return;
  int tid = threadIdx.x;
  __shared__ float partial[256];
  float sx = xyz[3 * selected[iteration]];
  float sy = xyz[3 * selected[iteration] + 1];
  float sz = xyz[3 * selected[iteration] + 2];
  float maximum = 0.0f;
  if (!initialize) {
    float cx = centers[3*v], cy = centers[3*v+1], cz = centers[3*v+2];
    float dx = sx-cx, dy = sy-cy, dz = sz-cz;
    float lower = sqrtf(dx*dx+dy*dy+dz*dz) - radius - 0.00001f;
    if (lower > 0.0f && lower*lower > voxel_d2[v]) return;
  }
  int begin = starts[v], end = begin + counts[v];
  for (int t = begin + tid; t < end; t += blockDim.x) {
    int i = original[t];
    float x = xyz[3*i], y = xyz[3*i+1], z = xyz[3*i+2];
    float old = point_d2[t];
    // Preserve the native PointNet2 FPS rule that ignores near-zero points.
    if (x*x+y*y+z*z <= 1.0e-3f) {
      point_d2[t] = -1.0f;
      continue;
    }
    float dx = x-sx, dy = y-sy, dz = z-sz;
    if (initialize || (dx*dx < old && dy*dy < old && dz*dz < old)) {
      float d = dx*dx+dy*dy+dz*dz;
      if (d < old) old = d;
      point_d2[t] = old;
    }
    if (old > maximum) maximum = old;
  }
  partial[tid] = maximum;
  __syncthreads();
  for (int width = 128; width > 0; width >>= 1) {
    if (tid < width && partial[tid + width] > partial[tid])
      partial[tid] = partial[tid + width];
    __syncthreads();
  }
  if (tid == 0) voxel_d2[v] = partial[0];
}

extern "C" __global__ void select_point(
    const float* point_d2, const float* voxel_d2,
    const int* original, const int* starts, const int* counts,
    const int n_voxels, int* selected, const int iteration) {
  int tid = threadIdx.x;
  __shared__ float best_dist[256];
  __shared__ int best_voxel[256];
  float best = -1.0f;
  int best_v = 0;
  for (int v=tid; v<n_voxels; v+=blockDim.x) {
    float d = voxel_d2[v];
    if (d > best) { best=d; best_v=v; }
  }
  best_dist[tid]=best; best_voxel[tid]=best_v;
  __syncthreads();
  for (int width=128; width>0; width>>=1) {
    if (tid<width && best_dist[tid+width] > best_dist[tid]) {
      best_dist[tid]=best_dist[tid+width];
      best_voxel[tid]=best_voxel[tid+width];
    }
    __syncthreads();
  }
  int v=best_voxel[0];
  best=-1.0f;
  int chosen=0;
  for (int t=starts[v]+tid; t<starts[v]+counts[v]; t+=blockDim.x) {
    float d=point_d2[t];
    if (d>best) { best=d; chosen=original[t]; }
  }
  best_dist[tid]=best; best_voxel[tid]=chosen;
  __syncthreads();
  for (int width=128; width>0; width>>=1) {
    if (tid<width && best_dist[tid+width] > best_dist[tid]) {
      best_dist[tid]=best_dist[tid+width];
      best_voxel[tid]=best_voxel[tid+width];
    }
    __syncthreads();
  }
  if (tid==0) selected[iteration]=best_voxel[0];
}
