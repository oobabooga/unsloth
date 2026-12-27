"""AMD CI, Radeon 8060S: GGUF expert tiles + LoRA inside. Whole LoRA steps in turns (old new new old), the kernels alone at types not seen yet, GGUF layers in evaluation, MXFP4 checks, the NVFP4 fault"""
import os, sys, subprocess, time
import importlib.util as u
z = os.path.dirname(u.find_spec("unsloth_zoo").origin)
if "_GGUF_ARCHS" not in open(z + "/rocm_expert_tiles.py").read() if os.path.exists(z + "/rocm_expert_tiles.py") else True: print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; T0 = time.time(); LIMIT = float(os.environ.get("LIMIT_S", 3000)); BAD = []
SL = os.path.abspath("sl_g11")
def cell(name, script, limit, **env):
    left = LIMIT - (time.time() - T0)
    if left < 60: print("== SKIP", name, flush = True); return
    e = dict(os.environ, **{k: str(v) for k, v in env.items()}); t = time.time(); f = open(f"{O}/{name}.log", "w")
    try: rc = subprocess.run([sys.executable, "-u", *(script if isinstance(script, list) else [f"{H}/{script}", f"{O}/{name}.json"])], env = e, stdout = f, stderr = subprocess.STDOUT, timeout = min(limit, left)).returncode
    except subprocess.TimeoutExpired: rc = 124
    print("==", name, "rc", rc, round(time.time() - t), "s", flush = True)
    keep = [l for l in open(f"{O}/{name}.log", errors = "replace") if l.startswith(("ARM", "EV", "CK", "SLICE", "GATE", "NV", "AV", "DA", "GS", "AS MAIN", "Trace")) or "rror" in l[:60]]
    print("".join(l[:700] for l in keep[-70:]), flush = True)
GATE = """
import torch, unsloth_zoo
from unsloth_zoo import mxfp4_gemm as mx, rocm_expert_tiles as RT
import triton
print("GATE", torch.cuda.get_device_name(), torch.__version__, triton.__version__, "card", RT._card(0), "mxfp4 grouped", mx.mxfp4_grouped_mm_available(), "mxfp4 dense", mx.mxfp4_gemm_available(), "gemv", mx.mxfp4_grouped_gemv_available(), "nvfp4", mx.packed_grouped_mm_available("cuda", "nvfp4"), flush = True)
for a in (torch.bfloat16, torch.float16, torch.float32):
    t = torch.full((4,), torch.finfo(a).smallest_normal / 2, dtype = a, device = "cuda"); print("GATE denormal", a, (t * (2. ** 20)).tolist(), flush = True)
"""
GG = os.path.abspath("gg_g11")
for c in ([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", GG, "gguf==0.17.1"], ["uv", "pip", "install", "-q", "--no-deps", "--target", GG, "gguf==0.17.1"]):
    try: r = subprocess.run(c, capture_output = True, text = True); print("== gguf", r.returncode, r.stderr[-200:], flush = True)
    except FileNotFoundError as e: print("== gguf", e, flush = True); continue
    if r.returncode == 0: break
os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + os.pathsep + GG
cell("fetch", [H + "/fetch.py", H + "/plan_gguf.json.gz", SL, "qwen4_q4", "gemma4_q4"], 700)
for m in ("qwen4", "gemma4"):
    for i, a in enumerate("onno"):
        on = a == "n"; env = {} if on else dict(G11 = 0)
        cell(f"w_{m}_{i}{'new' if on else 'old'}", [H + "/nqr_real.py", m, "q4"], 420, EXP = f"{i}{'new' if on else 'old'}", SLICES = SL, OUT = O, LENS = "1x512,1x2048", STEPS = 12, UNSLOTH_GC_KEEP_LAYERS = 0, UNSLOTH_COMPILE_LOCATION = O + "/cc" + a, **env)
cell("rcheck", "rcheck.py", 500, MORE = 1, ONLY = "Q4_1,Q3_K,Q2_K,IQ3_S,IQ2_S,IQ1_M", CASES = "q38_up,gemma_down,nc_down", ROWS = "4,24,96,384", PROCS = 0, UNSLOTH_IS_PRESENT = 1)
cell("dqall", "dqall.py", 700, LIMIT_S = 600, UNSLOTH_IS_PRESENT = 1)
for i, a in enumerate("0110"): cell(f"gs_{i}_{a}", [H + "/gstep.py", f"{O}/gs_{i}.json", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"], 400, DQ = a, EVAL = int(i in (1, 2)), UNSLOTH_COMPILE_LOCATION = O + "/cg" + a)
import shutil; shutil.rmtree(SL, ignore_errors = True); shutil.rmtree(GG, ignore_errors = True)
print("G11DONE", round(time.time() - T0), "s", flush = True)
