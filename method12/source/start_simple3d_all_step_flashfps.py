"""Launch the 52-category run in a detached WSL session."""
import os
import subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
root=here/'results/all_step_flashfps_20261114_r2'
root.mkdir(parents=True,exist_ok=True)
with (root/'launcher.pid').open('x') as marker, (root/'controller.log').open('ab',buffering=0) as log:
    proc=subprocess.Popen(['bash',str(here/'run_simple3d_all_step_flashfps.sh')],
                          stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                          start_new_session=True,close_fds=True,env=os.environ)
    marker.write(str(proc.pid)+'\n')
print(proc.pid)
