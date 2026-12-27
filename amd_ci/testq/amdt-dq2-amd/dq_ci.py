"""AMD CI, Radeon 8060S: zoo #4512's unpacker of large Q4_K matrices against the old one, in turns"""
import os, sys, runpy
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
from unsloth_zoo.gguf_kernels import ops as o
if not hasattr(o, "_dense_q4_k"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [H + "/dq.py", os.path.join(os.environ["TESTQ_OUT"], "dq.json")]; runpy.run_path(H + "/dq.py", run_name = "__main__")
