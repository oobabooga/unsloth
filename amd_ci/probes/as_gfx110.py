"""Our Radeon kernels built for another chip and run on this one: PyTorch for RX 7000 in its own environment, HSA_OVERRIDE_GFX_VERSION names the chip. Shows that they build and compute, says nothing about speed.
argv: OUT 11.0.0,11.0.2 (gfx1100, gfx1102)"""
import json, os, re, subprocess, sys, time
from pathlib import Path
out, versions = Path(sys.argv[1]), sys.argv[2].split(","); res = {"ok": False, "chips": {}}; save = lambda: out.write_text(json.dumps(res, indent = 1)); T = time.time(); save()
core = Path(next(p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p.endswith("core"))); V = core.parent.parent / "v110"; py = V / "bin" / "python"; here = Path(__file__).resolve().parent
def sh(*c, env = None, limit = 1100, cwd = None):
    try: r = subprocess.run([str(x) for x in c], env = env, capture_output = True, text = True, timeout = limit, cwd = cwd); return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e: return 124, str(e.stdout)[-2000:]
if not (V / "ok").exists():
    print(sh(sys.executable, "-m", "venv", V)); X = os.environ.get("AS_INDEX", "https://repo.amd.com/rocm/whl/gfx110X-all/"); TAG = "" if "AS_INDEX" in os.environ else "+rocm7.13.0"
    rc, t = sh(py, "-m", "pip", "install", "-q", "--ignore-installed", "--index-url", X, "torch==2.11.0" + TAG, "torchvision==0.26.0" + TAG); print("INSTALL rc", rc, round(time.time() - T), "s", t[-1500:], flush = True)
    if rc: res["error"] = t[-1500:]; save(); sys.exit(1)
    # the other packages as in the environment this runs in; that one is an environment itself, so its packages are not inherited
    rc, t = sh(sys.executable, "-m", "pip", "list", "--format", "freeze"); need = [l for l in t.splitlines() if re.match(r"^[A-Za-z0-9_.-]+==[^ ]+$", l) and not re.match(r"(?i)(torch|triton|pytorch.triton|rocm|amd|nvidia|unsloth|vllm|xformers|torchao)", l)]
    if not any(l.lower().startswith("pytest==") for l in need): need.append("pytest")
    rc, t = sh(py, "-m", "pip", "install", "-q", "--no-deps", *need); print("PACKAGES", len(need), "rc", rc, t[-1500:], flush = True)
    if rc:   # one unavailable version must not end the run
        for l in need: sh(py, "-m", "pip", "install", "-q", "--no-deps", l)
    # bitsandbytes with ROCm code is a build of its own: the same file as in the environment this runs in, else the released one. The zoo is installed for its package record; PYTHONPATH decides which tree runs
    import importlib.metadata as M
    try: u = json.loads(M.distribution("bitsandbytes").read_text("direct_url.json") or "{}").get("url")
    except Exception as e: u = None; print("bitsandbytes record", repr(e))
    for w in ([u] if u else []) + ["bitsandbytes"]:
        rc, t = sh(py, "-m", "pip", "install", "-q", "--no-deps", w); print("BNB", w, "rc", rc, t[-400:], flush = True)
        if rc == 0: break
    rc, t = sh(py, "-m", "pip", "install", "-q", "--no-deps", core.parent / "zoo"); print("ZOO rc", rc, t[-800:], flush = True)
    (V / "ok").touch()
DRY = "AS_INDEX" in os.environ; good = True   # with another index: everything but the card, on the CPU
for v in versions:
    e = dict(os.environ, HSA_OVERRIDE_GFX_VERSION = v, UNSLOTH_IS_PRESENT = "1", **{k: "all" for k in ("UNSLOTH_ROCM_SKINNY_LINEAR", "UNSLOTH_NF4_LORA_ROWS_HIP", "UNSLOTH_ROCM_TILED_ATTENTION")}); chip = res["chips"][v] = {}
    e.update(UNSLOTH_HIP_CACHE_DIR = str(out) + f"_hip{v}", TRITON_CACHE_DIR = str(out) + f"_tri{v}")
    rc, t = sh(py, "-c", "import torch, triton; p = torch.cuda.get_device_properties(0); x = torch.randn(512, 512, device = 'cuda', dtype = torch.bfloat16); y = (x @ x).float().cpu(); w = x.cpu().float(); print('CHIP', p.gcnArchName, p.name, torch.__file__, triton.__file__, 'product error', ((y - w @ w).norm() / (w @ w).norm()).item())", env = e)
    chip["torch"] = [rc, t[-600:]]; print(v, "TORCH", rc, t[-600:], flush = True); save()
    if not DRY and (rc or "gfx" + v.replace(".", "") not in t): good = False; continue
    rc, t = sh(py, "-c", "import unsloth, transformers, trl, peft, bitsandbytes, pytest; print('IMPORT ok', unsloth.__file__)", env = e, cwd = core); chip["import"] = [rc, t[-900:]]; print(v, "IMPORT", rc, t[-900:], flush = True); save()
    if rc: good = False; continue
    for name, f in (("nf4", "test_nf4_lora_rows_hip.py"), ("skinny", "test_rocm_skinny_linear.py"), ("attention", "test_rocm_tiled_attention.py")):
        s = time.time(); rc, t = sh(py, "-m", "pytest", "-q", "-rfE", "-o", "addopts=", "-p", "no:cacheprovider", *(["--collect-only"] if DRY else []), "tests/" + f, env = e, cwd = core); last = [l for l in t.splitlines() if re.search(r"passed|failed|error|collected", l)][-1:]
        chip[name] = {"rc": rc, "tail": last, "failed": [l[:250] for l in t.splitlines() if l.startswith(("FAILED", "ERROR"))][:20], "s": round(time.time() - s)}; good &= rc == 0; print(v, name, chip[name], flush = True); Path(str(out) + f".{v}.{name}.log").write_text(t); save()
    rc, t = sh(py, here / "lora_share.py", str(out) + f".{v}.share.json", env = e); chip["share"] = [l[:200] for l in t.splitlines() if l.startswith("SHARE decode") and " 0.0002 " in l] or t[-800:]; print("\n".join(chip["share"]) if isinstance(chip["share"], list) else chip["share"], flush = True); save()
res["ok"] = good; save(); print("AS done", good, round(time.time() - T), "s"); sys.exit(0 if good else 1)
