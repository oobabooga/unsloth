"""The card tests named in TESTS, inside the tree under test; first whether the kernels import."""
import os, subprocess, sys, json
root = next(p for p in [*os.environ.get("PYTHONPATH", "").split(os.pathsep), *sys.path, os.getcwd()] if p and os.path.isdir(os.path.join(p, "tests")) and (os.path.isdir(os.path.join(p, "unsloth")) or os.path.isdir(os.path.join(p, "unsloth_zoo"))))
print("ROOT", root, flush = True)
try: import pytest
except ImportError: print(subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"], capture_output = True, text = True).stderr[-500:]); subprocess.run(["uv", "pip", "install", "--python", sys.executable, "-q", "pytest"]) if subprocess.run([sys.executable, "-c", "import pytest"]).returncode else None
env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", PYTHONPATH = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]))
probe = "import torch, traceback\ntry:\n import triton; print('triton', triton.__version__)\nexcept Exception as e: print('NO TRITON', repr(e))\nimport unsloth\nfrom unsloth.kernels import rocm_attention as r\nprint('kernels', r._kernels(), 'arch', r._arch_ok(0))\ntry: print('ready', r._self_check(torch.device('cuda', 0), torch.bfloat16, 128), r.ROCM_TILED_STATS)\nexcept Exception: traceback.print_exc()"
p = subprocess.run([sys.executable, "-c", probe], cwd = root, env = env, capture_output = True, text = True); print("PROBE", p.stdout[-1200:], p.stderr[-1500:], flush = True)
p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfE", "--tb=line", "-o", "addopts=", "-p", "no:cacheprovider", *os.environ["TESTS"].split(",")], cwd = root, env = env, capture_output = True, text = True)
L = p.stdout.splitlines(); print("\n".join(l[:220] for l in L if l.startswith(("FAILED", "ERROR", "E ")) or " passed" in l or " failed" in l or ": in " in l or "Error" in l)[:5500], p.stderr[-500:], flush = True); sys.exit(0 if L else 2)
