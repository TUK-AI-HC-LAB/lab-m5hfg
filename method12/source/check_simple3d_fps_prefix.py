"""Check exact FPS prefix equivalence and hybrid-vs-exact divergence."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path('/mnt/c/Users/test/Desktop/Codex/Project/Simple3D-official-compatible-20261104')
sys.path[:0] = [str(HERE),str(REPO)]

import torch
from data.MiniShiftAD import get_minishift_loader
from pointnet2_ops import pointnet2_utils as ops
from simple3d_flashfps_random25_feature50 import install as hybrid_install

OUT = HERE/'results/capsule_smoothing_cache_20261129/prefix_check.json'
CASES = (0,4,125,129)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    dataset = get_minishift_loader('test','capsule','ALL').dataset
    hybrid,_ = hybrid_install(ops.furthest_point_sample)
    results=[]
    with torch.inference_mode():
        for index in CASES:
            pc,_,label,path = dataset[index]
            cloud=torch.from_numpy(pc)[None].to('cuda:0').contiguous()
            exact4096=ops.furthest_point_sample(cloud,4096)
            exact1024=ops.furthest_point_sample(cloud,1024)
            hybrid4096=hybrid(cloud,4096)
            exact_equal=bool(torch.equal(exact4096[:,:1024],exact1024))
            hybrid_equal=bool(torch.equal(hybrid4096[:,:1024],exact1024))
            results.append(dict(index=index,path=path,label=int(label),
                exact_prefix_equal=exact_equal,hybrid_prefix_equals_exact1024=hybrid_equal,
                exact_same_position_count=int((exact4096[:,:1024]==exact1024).sum().item()),
                hybrid_same_position_count=int((hybrid4096[:,:1024]==exact1024).sum().item())))
            print(index,exact_equal,hybrid_equal,flush=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(dict(cases=results,all_exact_prefix_equal=all(r['exact_prefix_equal'] for r in results),
        all_hybrid_prefix_equal=all(r['hybrid_prefix_equals_exact1024'] for r in results)),indent=2))


if __name__=='__main__':
    main()
