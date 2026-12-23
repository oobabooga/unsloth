import json, os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(os.getcwd(), "out"); os.makedirs(out, exist_ok=True); py, be = os.environ["STUDIO_PYTHON"], os.environ["STUDIO_BACKEND"]; T = time.time()
def run(n, *a):
    r = subprocess.run([py, "-u", *a]).returncode; print(f"=== {n} rc={r} total {(time.time()-T)/60:.1f}m", flush=True)
    if r: sys.exit(f"{n} FAILED")
if "No model.to(dtype)" not in open(be + "/core/inference/diffusion_ideogram4.py").read(): sys.exit("PATCH MISSING")
run("env", "-c", "import torch;print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info());assert torch.cuda.is_bf16_supported(including_emulation=False)")
if subprocess.run([py, "-c", "import lpips"]).returncode: subprocess.run([py, "-m", "pip", "install", "-q", "lpips"]).returncode and subprocess.run(["uv", "pip", "install", "-q", "--python", py, "lpips"], check=True)
run("te", H + "/te.py", be, out)
r = json.load(open(out + "/te.json"))   # features first: no picture is rendered unless the exact table is closer to fp32
why = "the encoder output is identical" if r["mean_main_vs_fix"] == 0 else "the exact table is not closer to the fp32 encoder" if r["mean_fix"] >= r["mean_main"] else None
if why: json.dump({"verdict": f"DROP ({why})", "mean_main": r["mean_main"], "mean_fix": r["mean_fix"]}, open(out + "/score.json", "w")); print("=== JOB DONE: DROP,", why, flush=True); sys.exit(0)
run("render", H + "/render.py", be, out); run("score", H + "/score.py", out); print("=== JOB DONE", flush=True)
