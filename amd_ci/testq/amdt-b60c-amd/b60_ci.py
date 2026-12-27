"""AMD CI, 8060S: 4-bit LoRA of Gemma 4 E2B over 60 steps: LoRA after / inside the base product against a float32 reference"""
import os, subprocess, sys
from unsloth.kernels import bnb_override as b
if not hasattr(b, "_ROCM_LORA_ADD"): print("base arm: nothing to do"); sys.exit(0)
if "obs_base" in os.environ["TESTQ_OUT"]: print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; GG = os.path.abspath("gg_b4"); T = os.path.abspath("b60"); os.makedirs(T, exist_ok = True)
for c in ([sys.executable, "-m", "pip", "install", "-q", "--target", GG, "transformers==5.18.0"], ["uv", "pip", "install", "-q", "--target", GG, "transformers==5.18.0"]):
    try: r = subprocess.run(c, capture_output = True, text = True)
    except FileNotFoundError: continue
    if r.returncode == 0: break
rc = 0
def run(name, *a, **e):
    global rc
    r = subprocess.run([sys.executable, "-u", *a], env = dict(os.environ, NEWV = "1", PYTHONPATH = os.environ.get("PYTHONPATH", "") + os.pathsep + GG, **e), stdout = open(f"{O}/{name}.log", "w"), stderr = subprocess.STDOUT); rc |= r.returncode
    print("==", name, r.returncode, "\n" + "\n".join(l[:400] for l in open(f"{O}/{name}.log", errors = "replace").read().splitlines() if l.startswith(("B60", "BASE", "CMP")) or "Error" in l), flush = True)
for m in ("ref", "new", "old"): run(f"b60_{m}", H + "/b60.py", f"{T}/b60_{m}_4bit.json", m, "4bit", UNSLOTH_COMPILE_LOCATION = O + "/c" + m)
run("cmp", H + "/b60cmp.py", T); sys.exit(rc)
