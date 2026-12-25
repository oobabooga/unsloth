"""Windows, CPU PyTorch, a Radeon only Vulkan reaches: which parts of an image run on the card, how long an image takes. Observes only."""
import argparse, json, os, re, socket, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("--state"); a.add_argument("--checkout"); a.add_argument("--out"); a.add_argument("--part", default="1"); a, _ = a.parse_known_args()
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
d = sys.argv[1]; tl = torch.load; torch.load = lambda *x, **k: tl(*x, **{**k, "weights_only": False}); m = lpips.LPIPS(net="alex", verbose=False); r = {}; g = {}
def T(p): return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
for p in glob.glob(d + "/*.png"):
    n, arm, s, i = re.match(r"(\d+)_(\w+?)_(\d+)_(\d)\.png", os.path.basename(p)).groups(); g.setdefault((s, i), []).append((int(n), arm, T(p)))
for (s, i), v in sorted(g.items()):
    for (n1, a1, x), (n2, a2, y) in itertools.combinations(sorted(v, key=lambda q: q[0]), 2):
        with torch.no_grad(): r[f"{s} prompt{i} {n1}{a1}-{n2}{a2}"] = [round(float(m(x, y)), 5), round(float((x - y).abs().max() * 127.5), 1), round(float((x - y).abs().mean() * 127.5), 3)]
json.dump(r, open(sys.argv[2], "w"), indent=1)
'''
TEF32 = r'''
import sys, numpy as np, gguf
r = gguf.GGUFReader(sys.argv[1]); w = gguf.GGUFWriter(sys.argv[2], r.fields["general.architecture"].contents())
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name in ("general.architecture", "general.file_type"): continue
    w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
T = gguf.GGMLQuantizationType; data = []; n = {}
for t in r.tensors: n[t.tensor_type.name] = n.get(t.tensor_type.name, 0) + 1; assert t.tensor_type in (T.BF16, T.F32, T.F16), t.name; sh = [int(x) for x in t.shape][::-1]; w.add_tensor_info(t.name, sh, np.dtype(np.float32), int(np.prod(sh)) * 4); data.append((t, sh))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t, sh in data:
    raw = np.asarray(t.data); 
    if t.tensor_type == T.BF16: raw = (raw.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    w.write_tensor_data(raw.astype(np.float32).reshape(sh))
w.close(); print("te types", n)
'''
FAKE = '''
import os, sys
f = os.environ.get("R25Y_FAKE")
if f: print("0\\t%d\\t0\\t%d\\tmade up card\\t1\\t" % tuple(int(x) << 20 for x in f.split(","))); sys.exit(0)
'''
P2 = P + ["a glass bottle with a tiny sailing ship inside on a windowsill, rain outside, macro photograph", "isometric illustration of a small island with a lighthouse, two boats and a pine forest",
          "a street market in the evening, paper lanterns, a woman selling oranges, film grain", "a robot reading a newspaper with the headline \"RAIN TOMORROW\" on a park bench", "a bowl of ramen with egg and spring onions on a dark wooden table, top view"]
def fake_reading():
    q = B / "core/inference/_vulkan_probe.py"; t = q.read_text(encoding="utf-8")
    if "R25Y_FAKE" not in t: q.write_text(t.replace("import ctypes\n", FAKE + "import ctypes\n", 1), encoding="utf-8")
def part2():
    fake_reading()
    for arm in ("off", "f4", "f6", "f8", "on"): server(arm, {"off": {"UNSLOTH_SD_CPP_VULKAN_CARD_READING": "0"}, "on": {}, "f4": {"R25Y_FAKE": "3400,4096"}, "f6": {"R25Y_FAKE": "5400,6144"}, "f8": {"R25Y_FAKE": "8100,8192"}}[arm])
    (W / "cmp.py").write_text(CMP); (W / "te.py").write_text(TEF32); c = next(z["cmd"][-1] for z in rec["servers"] if z.get("cmd"))
    def lp(name, d):
        try: sh([PY, W / "cmp.py", d, W / f"{name}.json"], env=ENV); rec[name] = json.loads((W / f"{name}.json").read_text()); log(name, json.dumps(rec[name]))
        except Exception as e: rec[name + "_error"] = str(e)[-2500:]; log(name, rec[name + "_error"])
        save()
    lp("lpips", ART)
    g = lambda k: c[c.index(k) + 1]
    exe = Path(c[0]).with_name("sd-cli.exe"); te = g("--llm"); f32 = W / "te_f32.gguf"
    sh([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY, "gguf"]); log(sh([PY, W / "te.py", te, f32]))
    base = [str(exe), "--diffusion-model", g("--diffusion-model"), "--vae", g("--vae"), "--vae-format", "flux2", "--threads", g("--threads"), "--cfg-scale", "1", "--sampling-method", "euler", "--flash-attn", "off,diffusion=on,te=auto", "--offload-to-cpu", "-W", "1024", "-H", "1024", "-v"]
    def cli(tag, te, extra, prompt, seed, steps, png):
        t = time.time(); p = subprocess.run([*base, "--llm", str(te), "--steps", str(steps), "-s", str(seed), "-p", prompt, "-o", str(png), *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=exe.parent, env=ENV, timeout=900)
        y = p.stdout; k = [l[:220] for l in y.replace("\r", "\n").splitlines() if re.search(r"compute buffer size|completed, taking|decoded|DeviceLost|fail|error|tile", l, re.I)]
        z = {"tag": tag, "seed": seed, "rc": p.returncode, "wall": round(time.time() - t, 2), "lines": k[-14:]}; rec.setdefault("cli", []).append(z); print(json.dumps(z), flush=True); save()
        if p.returncode: print(y[-1500:], flush=True)
    for n in (256, 512, 768, 1024, 1536): cli(f"tile{n}", te, ["--clip-on-cpu", "--vae-tiling", "--vae-tile-size", str(n)], P[0], 1, 1, ART.parent / "x.png")
    d = ART.parent / "te"; d.mkdir(exist_ok=True); V2 = ["--vae-tiling", "--vae-tile-size", "2048"]
    for i, pr in enumerate(P2):
        for n, (tag, tt, ex) in enumerate((("ref", f32, ["--clip-on-cpu"]), ("cpu", te, ["--clip-on-cpu"]), ("gpu", te, []), ("gpuf32", f32, []))): cli(tag, tt, ex + V2, pr, 42 + i, 4, d / f"{n}_{tag}_1024_{i}.png")
    lp("te_lpips", d)
    r = {}
    for k, v in (rec.get("te_lpips") or {}).items(): r.setdefault(k.split()[-1], []).append(v[0])
    rec["te_mean"] = {k: [round(sum(v) / len(v), 5), max(v)] for k, v in r.items()}; log("TE", rec["te_mean"]); f32.unlink(missing_ok=True)
try:
    rec["host"] = sh(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name; Get-CimInstance Win32_VideoController | select Name,DriverVersion | Format-List | Out-String; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)"]); log(rec["host"], "HF_ENDPOINT", os.environ.get("HF_ENDPOINT"), "HF_HOME", os.environ.get("HF_HOME"))
    if not (W / "ok").exists():
        sh([sys.executable, "-m", "pip", "install", "-q", "uv", "psutil"]); u = [sys.executable, "-m", "uv"]; sh([*u, "venv", "-q", "--clear", "-p", sys.executable, V]); pip = [*u, "pip", "install", "-q", "--python", PY]; cpu = "https://download.pytorch.org/whl/cpu"
        sh([*pip, "torch", "torchvision", "--index-url", cpu]); log("torch")
        sh([*pip, "--index-strategy", "unsafe-best-match", "--extra-index-url", cpu, "-r", R / "studio.txt", "-r", R / "diffusers-pin.txt", "transformers==5.5.4", "accelerate", "peft==0.18.1", "torchao==0.18.0", "psutil", "sentencepiece", "protobuf", "lpips", "unsloth_zoo"]); sh([*pip, "--no-deps", "unsloth"]); (W / "ok").write_text("1")
    rec["versions"] = sh([PY, "-c", "import torch, importlib.metadata as m; print('torch', torch.__version__, 'cuda/hip', torch.cuda.is_available(), torch.version.hip, *[x + ' ' + m.version(x) for x in ('transformers','diffusers','peft','torchao','unsloth_zoo')])"]); log("installed", rec["versions"]); save()
    if a.part == "2" and a.state == "base": pass
    elif a.part == "2": part2()
    elif a.state == "base": server("main", {})
    else:
        fake_reading(); F = lambda x: {"R25Y_FAKE": x}
        S = "UNSLOTH_SD_CPP_VULKAN_CARD_READING"
        for arm in os.environ.get("R25Y_ARMS", "off,on,on,off,f4,f8").split(","): server(arm, {"off": {S: "0"}, "on": {}, "f4": F("3400,4096"), "f8": F("7300,8192")}[arm])
        (W / "plan.py").write_text(PLAN); (W / "cmp.py").write_text(CMP)
        c = next(z["cmd"][-1] for z in rec["servers"] if z.get("cmd")); (W / "cmd.json").write_text(json.dumps(c))
        for name, args in (("plan", [W / "plan.py", W / "cmd.json", W / "plan.json"]), ("lpips", [W / "cmp.py", ART, W / "lpips.json"])):
            try: sh([PY, *args], cwd=B, env={**ENV, "UNSLOTH_STUDIO_HOME": str(W / "home"), "PYTHONPATH": str(B)}); rec[name] = json.loads((W / f"{name}.json").read_text()); print(name, json.dumps(rec[name], indent=0), flush=True)
            except Exception as e: rec[name + "_error"] = str(e)[-2500:]; log(name, rec[name + "_error"])
except Exception: rec["error"] = traceback.format_exc()[-4000:]; log(rec["error"])
save()
