"""8060S Windows: the packed attention tests on the card"""
import os, subprocess, sys
import torch, unsloth; print("WIN", torch.cuda.get_device_name(), torch.__version__, unsloth.__file__, flush = True)
import tarfile
H = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(H, "attn"); O = os.environ["TESTQ_OUT"]
tarfile.open(os.path.join(H, "attn_tests.tgz")).extractall(root, filter = "data")
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "-o", "pythonpath=", "--rootdir", root, "tests"], cwd = root, capture_output = True, text = True, errors = "replace")
open(os.path.join(O, "attn.log"), "w", encoding = "utf-8").write(r.stdout + r.stderr); print("ATTN rc", r.returncode, r.stdout[-3500:].encode("ascii", "replace").decode(), flush = True); sys.exit(r.returncode)
