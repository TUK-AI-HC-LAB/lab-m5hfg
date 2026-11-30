"""Replace ONLY the original FPFH block; retain the original method AST tail.

No replacement of either coordinate KNN reference, FPS, LFSA, or scoring.
The backend reuses the previously validated CUDA SPFH/FPFH formulas, not its install().
"""
import ast
import copy
import hashlib
import inspect
import json
import textwrap
from collections import Counter

import numpy as np
import torch
import open3d as o3d
import cupy as cp
from cupyx.scipy.spatial import KDTree
import simple3d_gpu_kdtree as kernels


def install(run):
    module=run.fpfh_module
    original=module.FPFHFeatures.get_fpfh_features
    source=textwrap.dedent(inspect.getsource(original))
    function=ast.parse(source).body[0]
    start=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='o3d_pc' for t in n.targets))
    end=next(i for i,n in enumerate(function.body) if i>start and isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='unorganized_pc_no_zeros' for t in n.targets))
    # Retain all statements outside the FPFH/normal block literally as original AST.
    prefix=ast.dump(ast.Module(body=function.body[:start],type_ignores=[]),include_attributes=False)
    suffix=ast.dump(ast.Module(body=function.body[end:],type_ignores=[]),include_attributes=False)
    originals=dict(fpfh_knn=module.KNN,score_knn=run.features_module.KNN,
        fps=module.fps,interpolation=run.features_module.interpolating_points_chunked,
        score=run.features_module.Features.compute_anomay_scores)
    counts=Counter()
    audit=dict(scope='FPFH block only; exact original AST prefix/tail retained',
        prefix_ast_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
        tail_ast_sha256=hashlib.sha256(suffix.encode()).hexdigest(),
        coordinate_knn='native KNN_CUDA k128, original batched_knn 4000+96; native k12 smoothing',
        normal='same CPU Open3D radius10000/max_nn10',
        msnd='original two torch.cat calls 40/80/80/120 retained',
        original_source_sha256=hashlib.sha256(source.encode()).hexdigest())

    def observed(name,fn,detail):
        def operation():
            kernels.sync();answer=fn();kernels.sync();return answer
        return run.observed(name,operation,'gpu_wall',detail)

    def gpu_fpfh_block(self,xyz_cpu):
        assert self.args.max_nn==40 and self.args.use_MSND and self.args.num_MSND==2
        assert xyz_cpu.ndim==2 and xyz_cpu.shape[1]==3
        if np.linalg.norm(xyz_cpu.max(0)-xyz_cpu.min(0))>=10000:
            raise RuntimeError('Nonbinding official radius assumption failed')
        cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_cpu))
        run.observed('normal_estimation_including_neighbor_search',
            lambda:cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=10000,max_nn=10)),
            'cpu','unchanged official CPU normals')
        xyz,normals=observed('positions_normals_upload',lambda:
            (cp.asarray(xyz_cpu,dtype=cp.float32),cp.asarray(np.asarray(cloud.normals),dtype=cp.float32)),
            'FPFH only Float32 upload; NOT reused for FPS/coordinate KNN')
        tree=observed('gpu_kdtree_build',lambda:KDTree(xyz),'FPFH-only tree, not used by k128/k12')
        indices=observed('gpu_kdtree_all_points_k120',lambda:
            tree.query(xyz,k=120,eps=0,p=2)[1].astype(cp.int32),'FPFH 40/80/120 neighbor prefix reuse')
        values=[]
        for k in (40,80,120):
            value=observed('fpfh_gpu_kdtree_scale_'+str(k),
                lambda k=k:kernels.descriptors(xyz,normals,indices,k),'unchanged validated CUDA SPFH/FPFH formulas')
            values.append(kernels.torch_view(value))
        # Exactly the original two concatenation expressions, not the one-cat optimization.
        fpfh,fpfh2,fpfh3=values
        fpfh=torch.cat([fpfh,fpfh2],dim=-1)
        fpfh=torch.cat([fpfh,fpfh2,fpfh3],dim=-1)
        return fpfh

    patched=copy.deepcopy(function)
    patched.body[start:end]=ast.parse('fpfh = _gpu_fpfh_block(self, unorganized_pc_no_zeros)').body
    assert ast.dump(ast.Module(body=patched.body[:start],type_ignores=[]),include_attributes=False)==prefix
    assert ast.dump(ast.Module(body=patched.body[start+1:],type_ignores=[]),include_attributes=False)==suffix
    namespace=dict(module.__dict__)
    namespace['_gpu_fpfh_block']=gpu_fpfh_block
    tree=ast.fix_missing_locations(ast.Module(body=[patched],type_ignores=[]))
    exec(compile(tree,str(__file__)+':FPFH-only','exec'),namespace)
    module.FPFHFeatures.get_fpfh_features=namespace[patched.name]

    # Observe actual native KNN calls without replacing its kernel or query batching.
    timed_knn=module.KNN
    old_init,old_call=timed_knn.__init__,timed_knn.__call__
    def init(self,*a,**kw):
        old_init(self,*a,**kw);self._fpfh_only_audit_k=kw.get('k',a[0] if a else None)
    def call(self,reference,query):
        counts[f"{run.CONTEXT['phase']}:k{self._fpfh_only_audit_k}:q{query.shape[1]}"]+=1
        return old_call(self,reference,query)
    timed_knn.__init__,timed_knn.__call__=init,call

    def verify():
        assert module.KNN is originals['fpfh_knn']
        assert run.features_module.KNN is originals['score_knn']
        assert module.fps is originals['fps']
        assert run.features_module.interpolating_points_chunked is originals['interpolation']
        assert run.features_module.Features.compute_anomay_scores is originals['score']
        return dict(**audit,non_fpfh_references_unchanged=True,native_knn_calls=dict(counts))
    run.FPFH_ONLY_AUDIT=verify
    verify()
