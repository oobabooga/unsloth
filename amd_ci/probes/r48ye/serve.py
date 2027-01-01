"""Studio's own server; only its choice which loaded model makes room is switched off: this machine has about 100 GB for both, and Studio has no memory figure for this video model."""
import os, runpy, sys
sys.path.insert(0, os.getcwd())
import core.inference.gpu_residency as g
g.coreside_locked = lambda *a, **k: None
sys.argv[0] = "run.py"; runpy.run_path("run.py", run_name = "__main__")
