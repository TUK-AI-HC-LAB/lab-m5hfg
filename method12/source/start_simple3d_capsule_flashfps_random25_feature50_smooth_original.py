"""Detach the capsule GPU KD-tree FlashFPS controller."""
import json
import subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
root=here/'results/capsule_gpu_kdtree_flashfps_random25_feature50_smooth_original_20261111'
root.mkdir(parents=True,exist_ok=True)
launcher=root/'launcher.json'
assert not launcher.exists(), 'Existing launch preserved'
shell=str(here/'run_simple3d_capsule_flashfps_random25_feature50_smooth_original.sh')
with (root/'controller.log').open('ab',buffering=0) as log:
    p=subprocess.Popen(['bash',shell],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
launcher.write_text(json.dumps(dict(pid=p.pid),indent=2))
print(p.pid)
