"""Gate the modified GPU KD-tree + CUDA descriptor path before capsule evaluation."""
import json
import time
from pathlib import Path
import numpy as np
import cupy as cp
import open3d as o3d
from scipy.spatial import cKDTree
import simple3d_gpu_kdtree as backend

OUT=Path(__file__).resolve().parent/'results/capsule_gpu_kdtree_20261103_validation'
OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'validation.json').exists():raise RuntimeError('Do not overwrite validation')
record=dict(status='running',cupy=cp.__version__,
    acceptance='small GPU FPFH vs Open3D tensor maxabs<=0.02; real sorted NN distance maxabs<=1e-5; finite full features')
def save():
    (OUT/'validation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
save()
try:
    rng=np.random.default_rng(20261103)
    x=rng.normal(size=(2048,3)).astype('float32')
    normals=rng.normal(size=(2048,3));normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    xg=cp.asarray(x);ng=cp.asarray(normals.astype('float32'))
    tree=backend.KDTree(xg);d,ix=tree.query(xg,k=120,eps=0,p=2)
    ix=ix.astype(cp.int32)
    cloud=o3d.t.geometry.PointCloud(o3d.core.Tensor(x,device=o3d.core.Device('CUDA:0')))
    cloud.point.normals=o3d.core.Tensor(normals.astype('float32'),device=o3d.core.Device('CUDA:0'))
    checks=[]
    for k in (40,80,120):
        custom=backend.descriptors(xg,ng,ix,k).get()
        ref=o3d.t.pipelines.registration.compute_fpfh_feature(cloud,max_nn=k).cpu().numpy()
        difference=np.abs(custom-ref)
        checks.append(dict(k=k,maxabs=float(difference.max()),meanabs=float(difference.mean())))
        print('SMALL',checks[-1],flush=True)
        assert np.isfinite(custom).all() and difference.max()<=0.02
    record['small_fpfh_vs_open3d']=checks
    xyz=np.loadtxt('/home/test/data/MiniShift/capsule/test/good/0.txt',dtype=np.float32)
    for axis in range(3):xyz[:,axis]-=np.mean(xyz[:,axis])
    cloud_cpu=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    cloud_cpu.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=10000,max_nn=10))
    xyz_gpu=cp.asarray(xyz);normals_gpu=cp.asarray(np.asarray(cloud_cpu.normals).astype('float32'))
    t=time.perf_counter();tree=backend.KDTree(xyz_gpu);backend.sync()
    record['real_gpu_tree_build_ms']=(time.perf_counter()-t)*1000
    t=time.perf_counter();dist,idx=tree.query(xyz_gpu,k=120,eps=0,p=2);backend.sync()
    record['real_gpu_all_point_query120_ms']=(time.perf_counter()-t)*1000
    # Validate both descriptor-neighborhood and aggregation-neighborhood sizes.
    chosen=rng.choice(len(xyz),512,replace=False)
    cpu_dist,cpu_idx=cKDTree(xyz).query(xyz[chosen],k=128,eps=0,p=2,workers=4)
    dg,ig=tree.query(cp.asarray(xyz[chosen]),k=128,eps=0,p=2)
    gpu_idx=ig.get()
    recomputed=np.linalg.norm(xyz[gpu_idx].astype('float64')-xyz[chosen,None,:],axis=2)
    nn_error=float(np.max(np.abs(np.sort(recomputed,axis=1)-cpu_dist)))
    record['real_nn128_distance_maxabs']=nn_error
    record['real_nn128_identical_sets']=int(np.all(np.sort(cpu_idx,axis=1)==np.sort(gpu_idx,axis=1),axis=1).sum())
    assert nn_error<=1e-5
    ii=idx.astype(cp.int32)
    real=[]
    for k in (40,80,120):
        t=time.perf_counter();features=backend.descriptors(xyz_gpu,normals_gpu,ii,k);backend.sync()
        ms=(time.perf_counter()-t)*1000
        ref=o3d.pipelines.registration.compute_fpfh_feature(cloud_cpu,
            o3d.geometry.KDTreeSearchParamHybrid(radius=1000000,max_nn=k))
        value=features.get();reference=np.asarray(ref.data.T,dtype=np.float32)
        error=np.abs(value-reference)
        assert np.isfinite(value).all()
        real.append(dict(k=k,descriptor_ms=ms,maxabs=float(error.max()),meanabs=float(error.mean()),
                         relative_l1=float(error.sum(dtype='float64')/np.abs(reference).sum(dtype='float64'))))
        print('REAL',real[-1],flush=True)
    record.update(status='passed',real_features_vs_legacy_cpu=real,
        caveat='Float32 GPU descriptors need not equal Float64 CPU or old CUDA brute-force output; full AUROC rerun required')
    save();print(json.dumps(record,indent=2),flush=True)
except BaseException:
    import traceback
    record.update(status='failed',error=traceback.format_exc());save();raise
