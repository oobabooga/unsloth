"""AMD CI, 8060S: whole 4-bit LoRA steps of Gemma 4 E2B, LoRA after / inside the base product, in turns"""
import os, subprocess, sys
from unsloth.kernels import bnb_override as b
if not hasattr(b, "_ROCM_LORA_ADD"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; GG = os.path.abspath("gg_b4")
for c in ([sys.executable, "-m", "pip", "install", "-q", "--target", GG, "transformers==5.18.0"], ["uv", "pip", "install", "-q", "--target", GG, "transformers==5.18.0"]):
    try: r = subprocess.run(c, capture_output = True, text = True)
    except FileNotFoundError: continue
    if r.returncode == 0: break
rc = 0
for i, a in enumerate(("0", "auto", "auto", "0")):
    r = subprocess.run([sys.executable, "-u", H + "/e2b.py", f"{O}/b4_{i}_{a}.json", "4bit"], env = dict(os.environ, FAST = "1", EXP = "lin" + a, UNSLOTH_BNB_NF4_LINEAR = a, UNSLOTH_COMPILE_LOCATION = O + "/c" + a, PYTHONPATH = os.environ.get("PYTHONPATH", "") + os.pathsep + GG), stdout = open(f"{O}/b4_{i}.log", "w"), stderr = subprocess.STDOUT)
    print("==", i, a, r.returncode, flush = True); rc |= r.returncode; print("\n".join(l[:260] for l in open(f"{O}/b4_{i}.log", errors = "replace").read().splitlines() if l.startswith("E2B") or "Error" in l), flush = True)
sys.exit(rc)
