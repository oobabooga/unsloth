import os, sys, json, runpy, glob, shutil, tempfile
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(os.path.dirname(os.environ["HOME"]), "hrvm"); os.environ["M"] = W
from huggingface_hub import snapshot_download as d
d("unsloth/Qwen3-0.6B-unsloth-bnb-4bit", local_dir = W + "/q4"); d("unsloth/Qwen3-0.6B", local_dir = W + "/q16")
d("unsloth/Qwen3-0.6B-GGUF", local_dir = W + "/gguf", allow_patterns = ["Qwen3-0.6B-Q4_K_M.gguf"])
core = os.environ["PYTHONPATH"].split(os.pathsep)[0]; sys.path.insert(1, core + "/studio/backend")
import unsloth, torch
print("PATHS", unsloth.__file__, torch.__version__, torch.cuda.get_device_name(0), flush = True)
try:
    import bitsandbytes as b; print("BNB", b.__version__, b.__file__, flush = True)
except Exception as e: print("BNB none", repr(e)[:200], flush = True)
sys.argv = [sys.argv[1]] + ([W + "/q4"] if "mrgfwd" in sys.argv[1] else [])
runpy.run_path(os.path.join(H, sys.argv[0]), run_name = "__main__")
