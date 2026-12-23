"""Studio's Windows ROCm packages in this venv (what the timing cells install by themselves), then a check. usage: env_win.py WORKSPACE CHECKOUT WORK"""
import subprocess, sys
from pathlib import Path
w, c, k = map(Path, sys.argv[1:]); sys.path.insert(0, str(w / "diffusion_bench" / "amd"))
import diffusion_probe as P
print(P.ensure_runtime("auto", {"vendor": "amd", "hip": None, "packages": {}}, c, k), flush=True)
sys.exit(subprocess.run([sys.executable, "-c", "import torch, diffusers, sys; print('VAEREF_VERSIONS', torch.__version__, diffusers.__version__, torch.cuda.is_available()); sys.exit(0 if torch.version.hip and torch.cuda.is_available() else 1)"]).returncode)
