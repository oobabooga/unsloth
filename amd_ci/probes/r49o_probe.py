#!/usr/bin/env python3
"""How much commit memory (RAM + page file, which also back GPU memory) the picture engine takes on Windows, per model and placement, in a job object. "rule" is what studio/backend/core/inference/sd_cpp_windows_room.py says without its constant for the engine itself; "over_rule" is the rest and has to be the same for every model."""
import argparse, base64, hashlib, io, json, os, re, socket, subprocess, sys, time, types, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r49o"; sys.path.insert(0, str(H)); import joblimit
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--models", default = "klein,flux3,qwen21"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "rows": [], "host": {}}; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r49o"; tmp.mkdir(parents = True, exist_ok = True); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
os.environ.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUTF8 = "1")
import hubpin; os.environ["HF_ENDPOINT"] = hubpin.start()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(tmp / "py"), "huggingface_hub[hf_xet]"], check = True, timeout = 600); sys.path.insert(0, str(tmp / "py"))
from huggingface_hub import hf_hub_download
be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; sys.path.insert(0, str(be)); import importlib.util
sp = importlib.util.spec_from_file_location("room", be / "core/inference/sd_cpp_windows_room.py"); room = importlib.util.module_from_spec(sp); sp.loader.exec_module(room)
TAG = "master-982-0518b34-u948c5de"; zp = tmp / "sd.zip"; urllib.request.urlretrieve(f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-win-vulkan-x64.zip", zp)
assert hashlib.sha256(zp.read_bytes()).hexdigest() == "c1086b11c0abf225b510e537754e29aa5fcab9eb80c3d31ab066a57a1cb2d0d8", "another file"
zipfile.ZipFile(zp).extractall(tmp / "sd"); EXE = next((tmp / "sd").rglob("sd-server.exe"))
Q3 = ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"); M = {
 "klein": ("flux.2-klein", ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), Q3, ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"), ["--vae-format", "flux2"], 4, 1.0),
 "flux3": ("flux.3-klein", ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), [], 4, 1.0),
 "qwen21": ("qwen-image-2.1", ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"), ("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"), [], 8, 2.5)}
mib = lambda f: os.path.getsize(f) >> 20; OFF = ["--offload-to-cpu", "--diffusion-fa", "--vae-tiling", "--vae-tile-size", "1536", "--mmap"]
ARMS = {"auto 12 GB": ["--max-vram", "10.62"], "auto 8 GB": ["--max-vram", "6.62"], "offload": OFF, "offload, encoder on CPU": ["--offload-to-cpu", "--clip-on-cpu", *OFF[1:]]}
def rule(w, arm):
    if arm.startswith("auto"): return room.own_placement_needs(w, 11_388 if "12" in arm else 7_288, 60_000) - room.ENGINE_MIB
    return room.offload_needs(w, ARMS[arm]) - room.ENGINE_MIB
def start(model, files, arm, limit = 0):
    fam, *_x, more, steps, cfg = M[model]; w = room.Weights(mib(files[0]), mib(files[1]), mib(files[2]), int(mib(files[1]) * room._ENCODER_READ.get(fam, 1.0)), mib(files[2]) // 2); x = dict(model = model, arm = arm, limit = limit or "", drew = 0, rule = rule(w, arm), s = []); r["rows"].append(x)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    lp = tmp / f"{model}_{len(r['rows'])}.log"; job = joblimit.Job(limit or 200_000); q = job.popen([str(EXE), "--diffusion-model", files[0], "--llm", files[1], "--vae", files[2], *more, "--listen-ip", "127.0.0.1", "--listen-port", str(port), "-v", *ARMS[arm]], cwd = str(EXE.parent), stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    def ask(path, body = None, t = 600):
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = t) as z: return json.loads(z.read())
    try:
        for _ in range(600):
            if q.poll() is not None: raise RuntimeError(f"ended with {q.returncode}")
            try: ask("/v1/models", t = 5); break
            except RuntimeError: raise
            except Exception: time.sleep(0.5)
        for n, prompt in enumerate(("A lighthouse on a rocky coast at dusk, detailed photograph.", "A wooden bowl of ripe peaches on a linen cloth by a window.")):
            t = time.time(); b = ask("/sdapi/v1/txt2img", dict(prompt = prompt, width = 1024, height = 1024, steps = steps, cfg_scale = cfg, seed = 7)); im = base64.b64decode(b["images"][0].split(",")[-1]); assert len(im) > 50_000, "an empty picture"; x["s"].append(round(time.time() - t, 1)); x["drew"] += 1; (out.with_name(f"{model}_{len(r['rows'])}_{n}.png")).write_bytes(im) if not limit else None
    except Exception as e: x["error"] = f"{type(e).__name__}: {e}"[:200]
    x["peak"] = job.peak_mib(); x["over_rule"] = x["peak"] - x["rule"]
    if q.poll() is None: q.kill()
    q.wait(60); t = lp.read_text(encoding = "utf-8", errors = "replace"); x["params"] = "; ".join(re.findall(r"(?:total params memory size[^\n]{0,150}|auto-fit: --backend[^\n]{0,120})", t))[:330]; x["tail"] = [l[:220] for l in t.splitlines() if re.search(r"buffer size|segments|staged|ERROR|\[E\]|alloc", l)][-30:]; print("ROW", json.dumps({k: v for k, v in x.items() if k != "tail"}), flush = True); save(); time.sleep(3); return x
import ctypes
class MS(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_uint64) for k in ("total", "avail", "tpf", "apf", "tv", "av", "ax")]
m = MS(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); r["host"] = dict(ram = m.total >> 20, ram_free = m.avail >> 20, commit_limit = m.tpf >> 20, commit_free = m.apf >> 20, engine = TAG); print("HOST", r["host"], flush = True)
for name in a.models.split(","):
    try: files = [hf_hub_download(*f) for f in M[name][1:4]]
    except Exception as e: r["rows"].append(dict(model = name, arm = "download", error = repr(e)[:200])); save(); continue
    print("FILES", name, [mib(f) for f in files], round(time.time() - T0), "s", flush = True); x = {k: start(name, files, k) for k in ARMS}
    if name != "klein" and x["auto 12 GB"]["drew"] == 2:
        lim = (x["auto 12 GB"]["peak"] + x["offload"]["peak"]) // 2; start(name, files, "auto 12 GB", lim); start(name, files, "offload", lim)
r["host"]["minutes"] = round((time.time() - T0) / 60, 1); save()
