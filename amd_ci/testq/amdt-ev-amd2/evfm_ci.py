"""AMD CI, 8060S: LoRA after / inside outside training: whole prompts and shares (FastLanguageModel), 13 layers under PEFT's forward"""
import os, subprocess, sys
from unsloth.models import gguf_packed as gp
if not hasattr(gp, "_eval_joins_lora"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; GG = os.path.abspath("gg_ev")
for c in ([sys.executable, "-m", "pip", "install", "-q", "--target", GG, "gguf==0.17.1", "transformers==5.18.0"], ["uv", "pip", "install", "-q", "--target", GG, "gguf==0.17.1", "transformers==5.18.0"]):
    try: r = subprocess.run(c, capture_output = True, text = True)
    except FileNotFoundError: continue
    if r.returncode == 0: break
e = dict(os.environ, PYTHONPATH = os.environ.get("PYTHONPATH", "") + os.pathsep + GG)
for n in ("Q4_K_M", "Q8_0"):
    r = subprocess.run([sys.executable, "-u", H + "/evfm.py"], env = dict(e, GF = f"Qwen3-4B-{n}.gguf"), stdout = open(f"{O}/evfm_{n}.log", "w"), stderr = subprocess.STDOUT); print("==", n, r.returncode, "\n".join(l[:220] for l in open(f"{O}/evfm_{n}.log", errors = "replace").read().splitlines() if l.startswith("EF") or "rror" in l[:70]), flush = True)
