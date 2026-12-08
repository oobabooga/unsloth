"""Run gw1/job.py unchanged on a ROCm box: its one `nvidia-smi` query (check=False) raises FileNotFoundError where
no nvidia-smi exists, so that single call is answered with a no-op; everything else is job.py as written."""
import os
import runpy
import subprocess
import sys

_orig = subprocess.run


def _run(cmd, *a, **k):
    if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "nvidia-smi":
        try:
            return _orig(cmd, *a, **k)
        except FileNotFoundError:
            print("nvidia-smi: not present (ROCm host)", flush = True)
            return subprocess.CompletedProcess(cmd, 127)
    return _orig(cmd, *a, **k)


subprocess.run = _run
job = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gw1", "job.py")
sys.argv = [job] + sys.argv[1:]
runpy.run_path(job, run_name = "__main__")
