"""AMD CI: head arm only; the base arm has nothing to compare (lshare3 compares both orders itself)"""
import os, sys, runpy
import importlib.util as u
if u.find_spec("unsloth_zoo.rocm_expert_tiles") is None: print("base arm: nothing to do"); sys.exit(0)
os.environ.setdefault("LIMIT_S", "1100"); H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [H + "/lshare3.py"]; sys.path.insert(0, H); runpy.run_path(H + "/lshare3.py", run_name = "__main__")
