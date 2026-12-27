#!/usr/bin/env python3
"""A Radeon 8060S (gfx1151) whose PyTorch holds the kernels of a gfx1030 only, as on a PC with several AMD cards: one GPU operation, chat, a picture through PyTorch, a picture through the native engine; at the end both kernel packs side by side."""
import argparse, json, os, re, secrets, socket, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "i27136"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); R = {"state": a.state, "steps": []}; O = out.parent / "i27136"; O.mkdir(exist_ok = True)
def save(): out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save(); tree = Path(os.path.abspath(a.checkout)); tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "i27136"; tmp.mkdir(parents = True, exist_ok = True); WIN = os.name == "nt"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", HF_ENDPOINT = hubpin.start())
IDX = "https://repo.amd.com/rocm/whl-multi-arch/"; TAG = "rocm7.14.0"
def add(name, **k): x = {"name": name, "at_min": round((time.time() - T0) / 60, 1), **k}; R["steps"].append(x); print(json.dumps(x)[:1200], flush = True); save(); return x
def py(name, code, limit = 300):
    t = time.time(); q = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, errors = "replace", timeout = limit); return add(name, rc = q.returncode, s = round(time.time() - t, 1), out = (q.stdout[-700:] + " | " + q.stderr[-500:]))
OP = "import torch, pathlib; print(torch.__version__, torch.cuda.get_device_properties(0).gcnArchName, sorted(f.name for f in (pathlib.Path(torch.__file__).parent / '.kpack').glob('*')), flush=True); print(torch.arange(10, device='cuda').sum().item(), (torch.ones(64,64,device='cuda') @ torch.ones(64,64,device='cuda')).sum().item())"
def pip(*c):
    uv = env.get("UV") or "uv"; t = time.time()
    for cmd in ([sys.executable, "-m", "pip"], [uv, "pip"]):
        try: q = subprocess.run([*cmd, *c, *(["-y"] if c[0] == "uninstall" and cmd[0] != uv else []), *(["--python", sys.executable] if cmd[-1] == "pip" and cmd[0] == uv else [])], env = env, capture_output = True, text = True, errors = "replace", timeout = 1500)
        except FileNotFoundError: continue
        if q.returncode == 0: break
    return add("pip " + " ".join(c)[:120], rc = q.returncode, s = round(time.time() - t, 1), out = (q.stdout + q.stderr)[-500:])
def packs(arch, how):
    if how == "out": return pip("uninstall", f"amd-torch-device-{arch}", f"amd-torchvision-device-{arch}", f"rocm-sdk-device-{arch}")
    return pip("install", "--no-deps", "--index-url", IDX, f"amd-torch-device-{arch}==2.11.0+{TAG}", f"amd-torchvision-device-{arch}==0.26.0+{TAG}", f"rocm-sdk-device-{arch}==7.14.0")
def llama():
    n = "llama-server" + (".exe" if WIN else ""); roots = [os.environ.get("UNSLOTH_STUDIO_HOME"), Path.home() / ".unsloth", Path(sys.executable).parents[3], Path(sys.executable).parents[2]]
    for r in filter(None, roots):
        f = next(iter(sorted(Path(r).glob("**/" + n))), None) if Path(r).is_dir() else None
        if f: return str(f)
L = llama(); R["llama"] = L
if L: env["LLAMA_SERVER_PATH"] = L
GG = dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q2_K.gguf")
class Studio:
    def __init__(s, name, engine, pw = {}):
        from studio_client import StudioClient
        s.name = name; s.log = O / f"server_{a.state}_{name}.log"; home = tmp / f"home_{a.state}_{name}"; home.mkdir(parents = True, exist_ok = True); s.pw = "i27136-" + secrets.token_hex(8)
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
        e = dict(env, UNSLOTH_STUDIO_PASSWORD = s.pw, PYTHONPATH = str(tree / "studio/backend"), UNSLOTH_DIFFUSION_ENGINE = engine)
        e["UNSLOTH_STUDIO_HOME"] = str(home)
        s.f = open(s.log, "w", encoding = "utf-8"); s.q = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree / "studio/backend", env = e, stdout = s.f, stderr = subprocess.STDOUT)
        s.c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = s.pw, timeout = 2400)
        for _ in range(300):
            if s.q.poll() is not None: raise RuntimeError(f"server ended {s.q.returncode}: " + s.text()[-900:])
            try: s.c.health(); break
            except Exception: time.sleep(1)
        s.c.login()
    def text(s): return "\n".join(l for l in s.log.read_text("utf-8", "replace").splitlines() if s.pw not in l and "assword" not in l)
    def do(s, name, f):
        t = time.time(); x = {}
        try: x["out"] = str(f())[:600]
        except Exception as e: x["error"] = str(getattr(e, "detail", None) or e)[:900]
        time.sleep(3); x["server_exit"] = s.q.poll(); L = s.text()
        if x["server_exit"] is not None: x["log"] = L[-1800:]
        return add(name, s = round(time.time() - t, 1), **x)
    def chat_load(s): return {k: v for k, v in s.c.post("/api/inference/load", {"model_path": "unsloth/gemma-3-270m-it-GGUF", "gguf_variant": "Q8_0", "max_seq_length": 2048}).items() if k in ("status", "model", "is_gguf", "display_name")}
    def chat(s): return s.c.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 12, "temperature": 0, "stream": False})["choices"][0]["message"]["content"]
    def picture(s):
        st = s.c.images_load(GG["model_path"], gguf_filename = GG["gguf_filename"], timeout = 2400); g = s.c.images_generate("a red fox in the snow", width = 512, height = 512, steps = 4, seed = 1, timeout = 1200); im = (g.get("images") or [{}])[0]
        try: (O / f"{a.state}_{s.name}.png").write_bytes(s.c.images_file(im["id"]))
        except Exception as e: print("no file", e)
        return {k: st.get(k) for k in ("engine", "device", "offload_policy", "transformer_quant")}, {k: v for k, v in im.items() if k in ("id", "seed", "width", "height")}
    def end(s):
        if s.q.poll() is None: subprocess.run(["taskkill", "/T", "/F", "/PID", str(s.q.pid)] if WIN else ["kill", str(s.q.pid)], capture_output = True)
        s.f.close(); s.log.write_text(s.text(), encoding = "utf-8")
def session(name, engine, *steps):
    if (time.time() - T0) / 60 > 75: add(name, error = "no time"); return
    s = None
    try:
        s = Studio(name, engine)
        for n, f in steps: s.do(n, lambda: f(s))
    except Exception as e: add(name, error = repr(e)[:1200])
    finally:
        if s: s.end()
        time.sleep(3)
try:
    if a.state == "base":
        py("op_own_pack", OP); packs("gfx1151", "out"); packs("gfx1030", "in"); py("op_other_pack", OP)
        session("torch", "diffusers", ("chat_load", Studio.chat_load), ("chat", Studio.chat), ("picture", Studio.picture))
        session("auto", "auto", ("picture_auto", Studio.picture))
    else:
        py("op_other_pack", OP)
        session("torch", "diffusers", ("chat_load", Studio.chat_load), ("chat", Studio.chat), ("picture", Studio.picture), ("chat_after", Studio.chat))
        session("auto", "auto", ("picture_auto", Studio.picture))
        session("native", "sd_cpp", ("picture_native", Studio.picture))
        packs("gfx1151", "in"); py("op_both_packs", OP); session("both", "diffusers", ("picture_both_packs", Studio.picture))
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-2500:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save()
