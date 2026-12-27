"""8060S Windows: the packed attention tests on the card"""
import os, subprocess, sys
import torch, unsloth; print("WIN", torch.cuda.get_device_name(), torch.__version__, unsloth.__file__, flush = True)
H = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(H, "attn_tests"); O = os.environ["TESTQ_OUT"]
os.makedirs(root, exist_ok = True); import shutil
for f in os.listdir(H):
    if f.startswith("test_") or f == "conftest.py": shutil.copy(os.path.join(H, f), root)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "--rootdir", root, root], capture_output = True, text = True, errors = "replace")
open(os.path.join(O, "attn.log"), "w", encoding = "utf-8").write(r.stdout + r.stderr); print("ATTN rc", r.returncode, r.stdout[-3500:].encode("ascii", "replace").decode(), flush = True); sys.exit(r.returncode)
