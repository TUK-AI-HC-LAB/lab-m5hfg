"""ABBA full-capsule FPS benchmark with the same saved memory bank.

Four separate processes prevent accumulated monkey-patches and GPU allocator
state from crossing passes. Reverse order reduces monotonic time-of-run bias.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE/'results/radiusfps_repeated_ab_capsule_20261130'
WORKER = HERE/'measure_simple3d_radiusfps_repeated_ab.py'
SEQUENCE = ((1,'native'),(1,'radius'),(2,'radius'),(2,'native'))


def load(path):
    return json.loads(path.read_text())


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    source = (Path(__file__), WORKER, HERE/'run_simple3d_radiusfps_repeated_ab.sh',
              HERE/'simple3d_radiusfps.py', HERE/'simple3d_radiusfps.cu',
              HERE/'simple3d_shapenet_hybrid_fps.py',
              HERE/'verify_simple3d_radiusfps_repeated_ab.py')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source}
    plan=ROOT/'plan.json'
    if plan.exists():
        assert load(plan)['source_sha256']==hashes
    else:
        plan.write_text(json.dumps(dict(source_sha256=hashes,order=list(SEQUENCE),
            dataset='MiniShift capsule',test_count=130,
            question='Does paper-derived RadiusFPS reduce end-to-end time when only smoothing FPS changes?',
            reference_bank='W46 hybrid 4096 bank',
            measurement='four full passes ABBA, same source, same bank, same test order'),indent=2))
    for repeat,variant in SEQUENCE:
        folder=ROOT/f'run_{repeat:02d}_{variant}'/'gpu_kdtree/minishift/capsule'
        summary=folder/'summary.json'
        if summary.exists():
            assert load(summary)['status']=='complete'
            print('SKIP COMPLETE',repeat,variant,flush=True)
            continue
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError(f'Partial result preserved; inspect before retry: {folder}')
        progress=dict(status='running',repeat=repeat,variant=variant,updated_unix=time.time())
        (ROOT/'progress.json').write_text(json.dumps(progress,indent=2))
        env=os.environ.copy()
        env['SIMPLE3D_RADIUS_AB_VARIANT']=variant
        env['SIMPLE3D_RADIUS_AB_REPEAT']=str(repeat)
        print('START',repeat,variant,flush=True)
        subprocess.run([sys.executable,'-u',str(WORKER),'--mode','gpu_kdtree',
                        '--dataset','minishift','--category','capsule'],env=env,check=True)
        assert load(summary)['status']=='complete'
        print('DONE',repeat,variant,flush=True)
    (ROOT/'progress.json').write_text(json.dumps(dict(status='passes_complete',updated_unix=time.time()),indent=2))
    from verify_simple3d_radiusfps_repeated_ab import main as verify
    verify()


if __name__=='__main__':main()
