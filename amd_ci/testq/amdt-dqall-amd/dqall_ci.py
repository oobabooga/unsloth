"""AMD CI, Radeon 8060S: every GGUF type unpacked, today against other tiles"""
import os, sys, runpy
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
from unsloth_zoo.gguf_kernels import ops as o
if not hasattr(o, "_dense_q4_k"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [H + "/dqall.py", os.path.join(os.environ["TESTQ_OUT"], "dqall.json")]; runpy.run_path(H + "/dqall.py", run_name = "__main__")
