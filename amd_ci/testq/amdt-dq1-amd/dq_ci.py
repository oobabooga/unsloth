"""AMD CI, Radeon 8060S: GGUF unpacker tiles by size and type, experts, whole LoRA steps of Qwen3 4B old / new"""
import os, sys, subprocess, time
from unsloth_zoo.gguf_kernels import ops as o
if not hasattr(o, "_dequant_tile"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; GG = os.path.abspath("gg_dq")
for c in ([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", GG, "gguf==0.17.1"], ["uv", "pip", "install", "-q", "--no-deps", "--target", GG, "gguf==0.17.1"]):
    try: r = subprocess.run(c, capture_output = True, text = True)
    except FileNotFoundError: continue
    if r.returncode == 0: break
os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + os.pathsep + GG
def cell(name, args, limit, **env):
    t = time.time()
    try: rc = subprocess.run([sys.executable, "-u", *args], env = dict(os.environ, **{k: str(v) for k, v in env.items()}), stdout = open(f"{O}/{name}.log", "w"), stderr = subprocess.STDOUT, timeout = limit).returncode
    except subprocess.TimeoutExpired: rc = 124
    print("==", name, "rc", rc, round(time.time() - t), "s", flush = True)
    for l in open(f"{O}/{name}.log", errors = "replace").read().replace("\r", "\n").splitlines():
        if l.startswith(("DZ", "DE", "GS")) or "rror" in l[:80]: print(l[:400], flush = True)
cell("dqsz", [H + "/dqsz.py", O + "/dqsz.json"], 900, LIMIT_S = 800, UNSLOTH_IS_PRESENT = 1, TYPES = "Q4_K,Q6_K,Q8_0,Q3_K,IQ2_XXS,MXFP4,Q5_K,Q2_K,IQ4_XS,Q2_0,Q4_1")
cell("dqe", [H + "/dqe.py", O + "/dqe.json"], 300, UNSLOTH_IS_PRESENT = 1)
for i, a in enumerate("0110"): cell(f"gs_{i}_{a}", [H + "/gstep.py", f"{O}/gs_{i}.json", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"], 500, DQ = a, EVAL = 0, UNSLOTH_COMPILE_LOCATION = O + "/cg" + a)
