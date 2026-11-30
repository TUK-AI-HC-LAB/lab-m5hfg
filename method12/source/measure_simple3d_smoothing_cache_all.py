"""All-category cache-prefix evaluation with each saved hybrid memory bank.

This worker does not train. It reuses the W46 hybrid bank and instruments the
original scoring path, changing only the smoothing-center selection.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import measure_simple3d_capsule_flashfps as common
from simple3d_smoothing_cache_prefix_all import install

np,torch=common.np,common.torch
ROOT=common.HERE/'results/all_smoothing_cache_20261129'
ASSETS=Path('/home/test/simple3d-all-smoothing-cache-20261129')
REFERENCE={
    'minishift':(common.HERE/'results/minishift_hybrid_fps_20261112/hybrid/gpu_kdtree/minishift',
                 Path('/home/test/simple3d-minishift-hybrid-fps-20261112/hybrid/gpu_kdtree/minishift')),
    'shapenet':(common.HERE/'results/shapenet_hybrid_fps_20261111/hybrid/gpu_kdtree/shapenet',
                Path('/home/test/simple3d-shapenet-hybrid-fps-20261111/hybrid/gpu_kdtree/shapenet')),
}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['gpu_kdtree'],required=True)
    parser.add_argument('--dataset',choices=REFERENCE,required=True)
    parser.add_argument('--category',required=True)
    parser.add_argument('--smoke',action='store_true')
    opts=parser.parse_args()
    out=(ROOT/'preflight' if opts.smoke else ROOT)/opts.mode/opts.dataset/opts.category
    if (out/'summary.json').exists() or (out/'test_timings.csv').exists():
        raise RuntimeError(f'Existing output preserved: {out}')
    out.mkdir(parents=True,exist_ok=True)
    asset=(ASSETS/'preflight' if opts.smoke else ASSETS)/opts.mode/opts.dataset/opts.category
    asset.mkdir(parents=True,exist_ok=True)
    reference_path,bank_root=REFERENCE[opts.dataset]
    ref=reference_path/opts.category
    reference_env=json.loads((ref/'environment.json').read_text())
    bank=bank_root/opts.category/'memory_bank.pt'
    assert bank.is_file(),bank
    bank_hash=hashlib.sha256(bank.read_bytes()).hexdigest()
    reference_summary=json.loads((ref/'summary.json').read_text())
    assert bank==Path(reference_summary['raw_assets'])/'memory_bank.pt'
    def progress(phase,index,total):
        common.CONTEXT.update(phase=phase,index=index)
        common.dump(out/'progress.json',dict(status='running',mode=opts.mode,dataset=opts.dataset,
            category=opts.category,phase=phase,index=index,total=total,updated_unix=time.time(),pid=__import__('os').getpid()))
    start_all=time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args=SimpleNamespace(dataset=opts.dataset,device='cuda:0',num_group=4096,group_size=128,
        max_nn=40,use_LFSA=True,use_MSND=True,num_MSND=2,feature='FPFH',level='ALL',vis_save=False)
    model=common.PatchCore(args=args)
    train=model.get_dataloader(opts.dataset,'train',opts.category,'ALL')
    test=model.get_dataloader(opts.dataset,'test',opts.category,'ALL')
    manifest=dict(train=train.dataset.pcd_paths,test=[dict(path=p,label=int(y)) for p,y in zip(test.dataset.pcd_paths,test.dataset.labels)])
    assert manifest==json.loads((ref/'manifest.json').read_text())
    common.dump(out/'manifest.json',manifest)
    original_fps=common.ops.furthest_point_sample
    select,fps_metadata=install(original_fps)
    common.ops.furthest_point_sample=select
    source_hash={str(p.relative_to(common.REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in common.REPO.rglob('*.py')}
    env=dict(args=vars(args),torch=torch.__version__,open3d=common.o3d.__version__,
        gpu=torch.cuda.get_device_name(),official_source=str(common.REPO),fresh_fit=False,
        smoke=opts.smoke,mode=opts.mode,source_sha256=source_hash,
        measurement='instrumented CUDA events plus host wall time; nested stages overlap',
        fps=fps_metadata,memory_bank=dict(path=str(bank),sha256=bank_hash),
        reference_summary=str(ref/'summary.json'))
    assert env['args']==reference_env['args'] and env['source_sha256']==reference_env['source_sha256']
    common.dump(out/'environment.json',env)
    common.instrument()
    import simple3d_gpu_kdtree as backend
    common.retain_fps_neighbors=False
    backend.install(common,detail_tracing=True)
    with torch.inference_mode():
        progress('warmup',0,1)
        pc,*_=next(iter(train))
        probe=pc.contiguous().to('cuda:0',dtype=torch.float32)
        for count in (4096,1024):
            idx=common.ops.furthest_point_sample(probe,count)
            assert idx.shape==(1,count) and idx.dtype==torch.int32
            assert idx.unique().numel()==count and 0<=idx.min().item() and idx.max().item()<probe.shape[1]
        del probe,idx
        model.method.get_features(pc)
        torch.cuda.synchronize()
        common.flush(out)
        torch.cuda.reset_peak_memory_stats()
        def load_bank():
            saved=torch.load(bank,map_location='cuda:0',weights_only=True)
            if (not isinstance(saved,torch.Tensor) or saved.ndim!=2 or saved.shape[1]!=132
                    or saved.dtype!=torch.float32 or not torch.isfinite(saved).all()):
                raise RuntimeError(f'Invalid reference bank: {getattr(saved,"shape",None)}')
            return saved
        progress('load_bank',0,1)
        model.method.patch_lib=common.observed('memory_bank_load',load_bank,'cpu_gpu_wall','reuse W46 hybrid bank')
        common.flush(out)
        rows=[]
        ntest=2 if opts.smoke else len(test)
        iterator=iter(test)
        for i in range(ntest):
            progress('test',i,ntest)
            pc,mask,label,path=common.observed('input_loading',lambda:next(iterator),'cpu_wall','official DataLoader')
            model.method.init_para()
            torch.cuda.synchronize()
            t=time.perf_counter()
            feat,raw,dense,centers=model.method.get_features(pc)
            torch.cuda.synchronize()
            feature_s=time.perf_counter()-t
            t=time.perf_counter()
            model.method.compute_anomay_scores(feat,mask,label,path,raw,dense,centers)
            torch.cuda.synchronize()
            score_s=time.perf_counter()-t
            pred=np.asarray(model.method.predictions[-1],dtype=np.float32).reshape(-1).copy()
            gt=np.asarray(model.method.gts[-1],dtype=np.uint8).reshape(-1).copy()
            assert len(pred)==len(gt)==pc.shape[1] and np.isfinite(pred).all()
            row=dict(index=i,path=path[0],label=int(label.item()),points=pc.shape[1],
                object_score=float(model.method.image_preds[-1]),feature_s=feature_s,
                score_s=score_s,inference_s=feature_s+score_s)
            rows.append(row)
            common.append(out/'test_timings.csv',[row])
            progress('save',i,ntest)
            common.observed('point_scores_save',lambda:np.savez_compressed(asset/f'{i:05d}.npz',
                scores=pred,labels=gt),'cpu_wall','raw point scores')
            common.flush(out)
            del pred,gt,feat,raw,dense,centers
            model.method.init_para()
            print('TEST',opts.dataset,opts.category,i+1,ntest,flush=True)
        peak=torch.cuda.max_memory_allocated()
        reserved=torch.cuda.max_memory_reserved()
    metrics=[]
    if not opts.smoke:
        for level in (['easy','medium','hard','ALL'] if opts.dataset=='minishift' else ['ALL']):
            progress('metrics_'+level,0,1)
            chosen=[r for r in rows if r['label']==0 or level=='ALL' or '/'+level+'/' in r['path']]
            def calculate():
                scores=[];labels=[]
                for r in chosen:
                    with np.load(asset/f"{r['index']:05d}.npz") as z:
                        scores.append(z['scores']);labels.append(z['labels'])
                p=np.concatenate(scores);g=np.concatenate(labels)
                return dict(object_auroc=float(common.roc_auc_score(
                    [r['label'] for r in chosen],[r['object_score'] for r in chosen])),
                    point_auroc=float(common.roc_auc_score(g,p)),
                    point_ap=float(common.average_precision_score(g,p)))
            metric=common.observed('metrics_'+level,calculate,'cpu_wall','raw reload and CPU AUROC/AP')
            metrics.append(dict(mode=opts.mode,dataset=opts.dataset,category=opts.category,level=level,**metric))
            common.flush(out)
        common.append(out/'metrics.csv',metrics)
    values=np.asarray([r['inference_s'] for r in rows])*1000
    summary=dict(status='passed_smoke' if opts.smoke else 'complete',mode=opts.mode,
        dataset=opts.dataset,category=opts.category,train_count=len(train),test_count=ntest,
        fit_wall_s=None,memory_bank=env['memory_bank'],inference_mean_ms=float(values.mean()),
        inference_median_ms=float(np.median(values)),inference_p95_ms=float(np.percentile(values,95)),
        peak_torch_allocated_bytes=peak,peak_torch_reserved_bytes=reserved,
        elapsed_wall_s=time.perf_counter()-start_all,metrics=metrics,raw_assets=str(asset))
    grouped={}
    with (out/'stage_timings.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            grouped.setdefault(tuple(row[k] for k in ('phase','stage','device','detail','clock')),[]).append(float(row['seconds']))
    common.append(out/'stage_summary.csv',[dict(zip(('phase','stage','device','detail','clock'),key),
        calls=len(group),mean_ms=float(np.mean(group)*1000),total_s=sum(group))
        for key,group in grouped.items()])
    common.dump(out/'summary.json',summary)
    progress('complete',ntest,ntest)
    print('CATEGORY COMPLETE',opts.dataset,opts.category,flush=True)


if __name__=='__main__':
    main()
