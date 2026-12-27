"""8060S Windows: the packed attention tests on the card"""
import os, subprocess, sys
import torch, unsloth; print("WIN", torch.cuda.get_device_name(), torch.__version__, unsloth.__file__, flush = True)
import tarfile
NAMES = ['test_torch_config_guard.py', 'test_hf_packed_attention_rocm_leave_block.py', 'test_large_head_attention.py', 'test_large_head_autotune_cache.py', 'test_oom_does_not_latch_fast_paths.py', 'test_rocm_tiled_attention.py']
import shutil
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; src = os.path.join(H, "attn"); root = os.path.dirname(os.path.dirname(os.path.realpath(unsloth.__file__)))
tarfile.open(os.path.join(H, "attn_tests.tgz")).extractall(src, filter = "data")   # the tests go beside the unsloth that they import
os.makedirs(os.path.join(root, "tests"), exist_ok = True)
for f in os.listdir(os.path.join(src, "tests")):
    a, b = os.path.join(src, "tests", f), os.path.join(root, "tests", f)
    if os.path.isfile(a) and not os.path.exists(b): shutil.copy(a, b)
T = ["tests/" + f for f in os.listdir(os.path.join(root, "tests")) if f in NAMES]; print("ROOT", root, len(T), "of", len(NAMES), "test files", flush = True)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "--rootdir", root, *T], cwd = root, capture_output = True, text = True, errors = "replace")
open(os.path.join(O, "attn.log"), "w", encoding = "utf-8").write(r.stdout + r.stderr); print("ATTN rc", r.returncode, r.stdout[-3500:].encode("ascii", "replace").decode(), flush = True); sys.exit(r.returncode or len(T) != len(NAMES))
