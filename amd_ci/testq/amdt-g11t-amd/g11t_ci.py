"""AMD CI, Radeon 8060S: the tile and LoRA tests of the branch on the card"""
import os, sys, subprocess
from unsloth_zoo import rocm_expert_tiles as RT
if not hasattr(RT, "_GGUF_ARCHS"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", H + "/test_rocm_expert_tiles.py", H + "/test_moe_packed_fp4_lora_rounded_once.py"], capture_output = True, text = True, env = dict(os.environ, UNSLOTH_IS_PRESENT = "1")); open(O + "/tests.log", "w").write(r.stdout + r.stderr); print("== tests", r.returncode, r.stdout[-1500:], flush = True); sys.exit(r.returncode)
