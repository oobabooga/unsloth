"""Windows, CPU PyTorch, a Radeon only Vulkan reaches: which parts of an image run on the card, how long an image takes. Observes only."""
import argparse, json, os, re, socket, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("--state"); a.add_argument("--checkout"); a.add_argument("--out"); a, _ = a.parse_known_args()
OUT = Path(a.out); rec = {"servers": []}; T0 = time.time()
def save(): OUT.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
def log(*x): print(f"[{time.time()-T0:6.0f}s]", *x, flush=True)
if a.state not in ("base", "head"): rec["skipped"] = 1; save(); raise SystemExit
ART = OUT.parent / f"art_{a.state}"; ART.mkdir(parents=True, exist_ok=True)
W = Path(os.environ["AMD_CI_WORK"]) / "y"; W.mkdir(parents=True, exist_ok=True); V = W / "v"; PY = V / "Scripts/python.exe"
B = Path(a.checkout).resolve() / "studio/backend"; R = B / "requirements"
ENV = {k: v for k, v in os.environ.items() if "TOKEN" not in k and k not in ("PYTHONPATH", "VIRTUAL_ENV", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
def sh(c, **k):
    r = subprocess.run([str(x) for x in c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **k)
    if r.returncode: raise RuntimeError(f"{c}\n{r.stdout[-3000:]}")
    return r.stdout
REPO, GG = "unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"
P = ["a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo",
     "a small coffee shop with a wooden sign that says \"GOOD MORNING\", a bicycle leaning on the wall, watercolor illustration",
     "portrait of an elderly fisherman with a knitted cap holding a coffee mug with both hands, overcast harbour behind him"]
class Client:
    def __init__(s, base, pw): s.base, s.pw, s.tok = base, pw, None
    def call(s, path, body=None, raw=False, timeout=1800):
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + s.tok} if s.tok else {})}
        try: d = urllib.request.urlopen(urllib.request.Request(s.base + path, json.dumps(body).encode() if body is not None else None, h), timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code == 401 and s.tok: s.tok = None; s.login(); return s.call(path, body, raw, timeout)
            raise RuntimeError(f"{path} HTTP {e.code}: {e.read()[:800]}") from None
        return d if raw else json.loads(d or b"null")
    def login(s): s.tok = s.call("/api/auth/login", {"username": "unsloth", "password": s.pw})["access_token"]
def server(arm, env, plan=False):
    import psutil
    z = {"arm": arm, "env": env, "pics": []}; rec["servers"].append(z); n = len(rec["servers"]); LOG = ART / f"server_{n}_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    pf = W / "pw.txt"; new = not pf.exists(); new and pf.write_text("y-" + os.urandom(8).hex()); pw = pf.read_text(); stop = threading.Event(); low = {"free": 1 << 60, "rss": 0}; cmd = []
    def watch():
        while not stop.is_set():
            low["free"] = min(low["free"], psutil.virtual_memory().available)
            for p in psutil.process_iter(["name"]):
                try:
                    if (p.info["name"] or "").lower().startswith(("sd-server", "sd-cli")):
                        low["rss"] = max(low["rss"], p.memory_info().rss)
                        if p.info["name"].lower().startswith("sd-server"): c = p.cmdline(); c and c not in cmd and cmd.append(c)
                except psutil.Error: pass
            stop.wait(.5)
    e = {**ENV, "UNSLOTH_STUDIO_HOME": str(W / "home"), **({"UNSLOTH_STUDIO_PASSWORD": pw} if new else {}), "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "LOG_LEVEL": "DEBUG", "UNSLOTH_DISABLE_AUTO_UPDATES": "1", **env}
    srv = subprocess.Popen([str(PY), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd=B, env=e, stdout=open(LOG, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    threading.Thread(target=watch, daemon=True).start(); c = Client(f"http://127.0.0.1:{port}", pw); I = "/api/inference/images/"
    try:
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError("server died " + LOG.read_text(errors="replace")[-3000:])
            try: c.call("/api/health", timeout=5); break
            except Exception: time.sleep(1)
        c.login()
        if n == 1: y = c.call("/api/system"); rec["system"] = {k: y.get(k) for k in ("gpu", "inference_gpu", "memory", "device_backend")}
        t = time.time(); c.call(I + "load", {"model_path": REPO, "gguf_filename": GG})
        while True:
            pr = c.call(I + "load-progress") or {}; st = c.call(I + "status") or {}
            if pr.get("phase") == "error" or pr.get("error"): raise RuntimeError(pr.get("error"))
            if st.get("loaded") and pr.get("phase") in ("ready", None, "done", "idle"): break
            if time.time() - t > 2400: raise RuntimeError(f"load over 40 min: {pr}")
            time.sleep(.5)
        z.update(load_s=round(time.time() - t, 1), engine=st.get("engine"), device=st.get("device"), file=st.get("gguf_filename")); log(arm, "loaded", z["load_s"], z["engine"], z["device"])
        for size in (512, 1024):
            for i in range(3):
                t = time.time(); o = c.call(I + "generate", {"prompt": P[i], "width": size, "height": size, "seed": 42 + i}); s = time.time() - t; im = o["images"][0]
                (ART / f"{n}_{arm}_{size}_{i}.png").write_bytes(c.call(f"{I}gallery/{im['id']}/file", raw=True)); z["pics"].append({"size": size, "i": i, "s": round(s, 2), "steps": im.get("steps")}); log(arm, size, i, round(s, 2)); save()
    except Exception: z["error"] = traceback.format_exc()[-2500:]; log(z["error"])
    stop.set(); z["cmd"] = cmd; z["low_free_gib"] = round(low["free"] / 2**30, 2); z["peak_rss_gib"] = round(low["rss"] / 2**30, 2)
    try:
        for p in [*psutil.Process(srv.pid).children(recursive=True), psutil.Process(srv.pid)]:
            try: p.kill()
            except psutil.Error: pass
    except psutil.Error: pass
    t = LOG.read_text(encoding="utf-8", errors="replace")
    keep = [l for l in t.replace("\r", "\n").splitlines() if re.search(r"sampling completed|get_learned_condition|decode_first|decoding|sd_cpp\.|starting sd-server|ErrorDeviceLost|device lost|out of memory|alloc.*fail|ggml_vulkan", l)]
    z["lines"] = keep[:400]; z["lost"] = bool(re.search(r"ErrorDeviceLost|device lost", t, re.I)); save(); time.sleep(3)
    print(*[l[:260] for l in keep[-70:]], sep="\n", flush=True); log("cmd", cmd)
PLAN = r'''
import json, sys, types
sys.path.insert(0, ".")
import core.inference.sd_cpp_backend as bk
from core.inference.llama_cpp import LlamaCppBackend as L
cmd = json.load(open(sys.argv[1])); b = cmd[0]
def arg(*n): return next((cmd[cmd.index(x) + 1] for x in n if x in cmd), None)
f = types.SimpleNamespace(diffusion_model=arg("--diffusion-model"), vae=arg("--vae"), llm=arg("--llm", "--qwen2vl"))
r = {"real": L._run_vulkan_probe(b), "files": vars(f), "listed": bk.sd_cpp_listed_device(b), "spare": bk._offload_host_spare_mib(f), "plans": {}}
def row(i, free, total, ig=False): return {"index": i, "free_mib": free, "total_mib": total, "is_igpu": ig, "type_known": True, "name": "made up"}
cases = {"4 GB, 3400 free": [row(0, 3400, 4096)], "4 GB, all free": [row(0, 4096, 4096)], "6 GB, 5400 free": [row(0, 5400, 6144)], "8 GB, 7300 free": [row(0, 7300, 8192)], "8 GB, all free": [row(0, 8192, 8192)], "8 GB, 3000 free": [row(0, 3000, 8192)], "16 GB": [row(0, 15200, 16384)],
  "iGPU, 2 GB free": [row(0, 2048, 8192, True)], "iGPU + 8 GB card": [row(0, 9000, 16000, True), row(1, 7300, 8192)], "unread": []}
for k, rows in cases.items():
    L._run_vulkan_probe = staticmethod(lambda binary=None, rows=rows: rows)
    r["plans"][k] = {fam: bk._offload_vae_flags("model", f, b, "vulkan", None, "AMD Radeon", fam) for fam in ("flux.2-klein", "qwen-image-2.1")}
json.dump(r, open(sys.argv[2], "w"), indent=1, default=str)
'''
CMP = r'''
import glob, itertools, json, os, re, sys, torch, lpips, numpy as np
from PIL import Image
d = sys.argv[1]; m = lpips.LPIPS(net="alex", verbose=False); r = {}; g = {}
def T(p): return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
for p in glob.glob(d + "/*.png"):
    n, arm, s, i = re.match(r"(\d+)_(\w+?)_(\d+)_(\d)\.png", os.path.basename(p)).groups(); g.setdefault((s, i), []).append((int(n), arm, T(p)))
for (s, i), v in sorted(g.items()):
    for (n1, a1, x), (n2, a2, y) in itertools.combinations(sorted(v, key=lambda q: q[0]), 2):
        with torch.no_grad(): r[f"{s} prompt{i} {n1}{a1}-{n2}{a2}"] = [round(float(m(x, y)), 5), round(float((x - y).abs().max() * 127.5), 1), round(float((x - y).abs().mean() * 127.5), 3)]
json.dump(r, open(sys.argv[2], "w"), indent=1)
'''
try:
    rec["host"] = sh(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name; Get-CimInstance Win32_VideoController | select Name,DriverVersion | Format-List | Out-String; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)"]); log(rec["host"], "HF_ENDPOINT", os.environ.get("HF_ENDPOINT"), "HF_HOME", os.environ.get("HF_HOME"))
    if not (W / "ok").exists():
        sh([sys.executable, "-m", "pip", "install", "-q", "uv", "psutil"]); u = [sys.executable, "-m", "uv"]; sh([*u, "venv", "-q", "--clear", "-p", sys.executable, V]); pip = [*u, "pip", "install", "-q", "--python", PY]; cpu = "https://download.pytorch.org/whl/cpu"
        sh([*pip, "torch", "torchvision", "--index-url", cpu]); log("torch")
        sh([*pip, "--index-strategy", "unsafe-best-match", "--extra-index-url", cpu, "-r", R / "studio.txt", "-r", R / "diffusers-pin.txt", "transformers==5.5.4", "accelerate", "peft==0.18.1", "torchao==0.18.0", "psutil", "sentencepiece", "protobuf", "lpips", "unsloth_zoo"]); sh([*pip, "--no-deps", "unsloth"]); (W / "ok").write_text("1")
    rec["versions"] = sh([PY, "-c", "import torch, importlib.metadata as m; print('torch', torch.__version__, 'cuda/hip', torch.cuda.is_available(), torch.version.hip, *[x + ' ' + m.version(x) for x in ('transformers','diffusers','peft','torchao','unsloth_zoo')])"]); log("installed", rec["versions"]); save()
    if a.state == "base": server("main", {})
    else:
        S = "UNSLOTH_SD_CPP_VULKAN_CARD_READING"
        for arm in os.environ.get("R25Y_ARMS", "off,on,on,off,vae").split(","): server(arm, {"off": {S: "0"}, "on": {}, "vae": {"UNSLOTH_SD_CPP_TE_GPU": "0"}}[arm])
        (W / "plan.py").write_text(PLAN); (W / "cmp.py").write_text(CMP)
        c = next(z["cmd"][-1] for z in rec["servers"] if z.get("cmd")); (W / "cmd.json").write_text(json.dumps(c))
        for name, args in (("plan", [W / "plan.py", W / "cmd.json", W / "plan.json"]), ("lpips", [W / "cmp.py", ART, W / "lpips.json"])):
            try: sh([PY, *args], cwd=B, env={**ENV, "UNSLOTH_STUDIO_HOME": str(W / "home"), "PYTHONPATH": str(B)}); rec[name] = json.loads((W / f"{name}.json").read_text()); print(name, json.dumps(rec[name], indent=0), flush=True)
            except Exception as e: rec[name + "_error"] = str(e)[-2500:]; log(name, rec[name + "_error"])
except Exception: rec["error"] = traceback.format_exc()[-4000:]; log(rec["error"])
save()
