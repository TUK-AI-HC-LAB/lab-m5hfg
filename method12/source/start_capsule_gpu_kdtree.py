"""Detached capsule-only run; preserve all old results, reject collisions."""
import argparse
import json
import subprocess
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--smoke',action='store_true')
opts=parser.parse_args()
here=Path(__file__).resolve().parent
out=here/('results/capsule_gpu_kdtree_20261103'+('_smoke' if opts.smoke else ''))
out.mkdir(parents=True,exist_ok=True)
if any((out/name).exists() for name in ('launcher.json','summary.json','train_timings.csv')):
    raise RuntimeError('Refuse overwrite or duplicate start')
command=['bash',str(here/'run_capsule_devices.sh'),'--gpu-kdtree']
if opts.smoke:command.append('--smoke')
with (out/'run.log').open('ab',buffering=0) as log:
    proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                          cwd=here,start_new_session=True,close_fds=True)
record=dict(pid=proc.pid,command=command,log=str(out/'run.log'))
(out/'launcher.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record))
