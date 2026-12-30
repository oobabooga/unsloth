# SPDX-License-Identifier: AGPL-3.0-only
"""Issue 28207: chat, eject, image, eject, again and again in the installed Studio. After every step: free RAM, memory of the backend and of its children, card memory, processes; per chat load the launch arguments and tokens/s.
  cyc.py run --home DIR --exe UNSLOTH --rounds 8 --chat FILE --images REPO:FILE,REPO:FILE --out DIR [--skip-images] [--engine auto]
  cyc.py linux --ver 943|942 ...   installs that release first (Linux)"""
import argparse, json, os, re, shutil, subprocess as sp, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
A = argparse.ArgumentParser(); A.add_argument("what", choices = ["run", "linux", "win"]); A.add_argument("--home", required = True); A.add_argument("--exe", default = ""); A.add_argument("--ver", default = "943"); A.add_argument("--rounds", type = int, default = 8); A.add_argument("--chat", required = True); A.add_argument("--ctx", type = int, default = 0); A.add_argument("--images", default = "unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_M.gguf,unsloth/FLUX.2-klein-4B-GGUF:flux-2-klein-4b-Q4_K_M.gguf"); A.add_argument("--out", required = True); A.add_argument("--no-torch", action = "store_true"); A.add_argument("--skip-images", action = "store_true"); A.add_argument("--engine", default = ""); A.add_argument("--port", type = int, default = 18977); A.add_argument("--size", type = int, default = 1024); A.add_argument("--probe", default = "", help = "rounds after which the backend's memory is broken down, e.g. 1,3"); A.add_argument("--opts", default = "{}", help = "more fields for the image load, JSON"); O = A.parse_args()
WIN = os.name == "nt"; T0 = time.time(); H = Path(O.home).resolve(); OUT = Path(O.out).resolve(); OUT.mkdir(parents = True, exist_ok = True); URL = f"http://127.0.0.1:{O.port}"; PW = "Correct-horse-28207"; TOK = [None]; ROWS = []
def say(*a): print(f"[{time.time()-T0:7.1f}]", *a, flush = True)
def call(path, body = None, method = None, t = 1800):
    r = urllib.request.Request(URL + path, data = None if body is None else json.dumps(body).encode(), method = method, headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + TOK[0]} if TOK[0] else {})})
    try:
        with urllib.request.urlopen(r, timeout = t) as f: return json.loads(f.read() or b"null")
    except urllib.error.HTTPError as e: raise RuntimeError(f"{path} {e.code} {e.read()[:500]}") from None
def install():
    tag = f"v0.1.{O.ver}-beta"; sh = OUT / "install.sh"; urllib.request.urlretrieve(f"https://raw.githubusercontent.com/unslothai/unsloth/{tag}/install.sh", sh)
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(H), "UNSLOTH_UNATTENDED": "1", "UNSLOTH_SKIP_AUTOSTART": "1"}
    if WIN:
        sh = OUT / "install.ps1"; urllib.request.urlretrieve(f"https://raw.githubusercontent.com/unslothai/unsloth/{tag}/install.ps1", sh); env.pop("PYTHONPATH", None)
        if O.no_torch: env["UNSLOTH_NO_TORCH"] = "1"
        with open(OUT / "install.log", "w", encoding = "utf-8") as f: rc = sp.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(sh)], env = env, stdin = sp.DEVNULL, stdout = f, stderr = sp.STDOUT).returncode
    else:
      with open(OUT / "install.log", "w") as f: rc = sp.run(["sh", str(sh), "--skip-autostart"], env = env, stdin = sp.DEVNULL, stdout = f, stderr = sp.STDOUT).returncode
    t = (OUT / "install.log").read_text(encoding = "utf-8", errors = "replace").splitlines(); say("INSTALL rc", rc); print("\n".join(t[-12:]), flush = True)
    if O.ver == "942":  # the installer of a tag takes the newest package, so the package of that release goes over it
        py = str(H / "unsloth_studio" / ("Scripts/python.exe" if WIN else "bin/python")); uv = shutil.which("uv") or next((str(x) for x in (H / "bin/uv", Path.home() / ".local/bin/uv", Path.home() / ".local/bin/uv.exe") if x.exists()), None)
        for c in ([[uv, "pip", "install", "--python", py]] if uv else []) + [[py, "-m", "pip", "install"]]:
            r = sp.run([*c, "--no-deps", "unsloth==2026.12.16"], capture_output = True, text = True)
            if r.returncode == 0: break
        say("PACKAGE 942 rc", r.returncode, (r.stdout + r.stderr)[-300:])
    say("VERSION", sp.run([str(H / "unsloth_studio" / ("Scripts/python.exe" if WIN else "bin/python")), "-c", "from importlib.metadata import version as v; print(v('unsloth'), v('unsloth-zoo'), v('torch') if not %r else '')" % O.no_torch], capture_output = True, text = True).stdout.strip())
def exe():
    if O.exe: return O.exe
    for p in (H / "unsloth_studio" / ("Scripts" if WIN else "bin") / ("unsloth.exe" if WIN else "unsloth"), H / "bin" / ("unsloth.exe" if WIN else "unsloth")):
        if p.exists(): return str(p)
    raise RuntimeError("no unsloth command: " + str(list(H.iterdir())[:20]))
def smi():
    try: r = sp.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.free,pstate,clocks.sm,clocks.mem", "--format=csv,noheader,nounits"], capture_output = True, text = True, timeout = 30).stdout.split(","); return [x.strip() for x in r]
    except Exception: return ["-1", "-1"]
def status_mib(pid):
    """Linux: anonymous, file, shared and locked memory of a process."""
    try: t = open(f"/proc/{pid}/status").read(); return {k: int((re.search(k + r":\s+(\d+)", t) or [0, 0])[1]) >> 10 for k in ("RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin")}
    except Exception: return {}
def mem(tag):
    import psutil
    v = psutil.virtual_memory(); me = psutil.Process(PROC.pid); row = {"tag": tag, "avail": v.available >> 20, "used%": v.percent, "card": smi(), "procs": []}
    for p in [me, *me.children(recursive = True)]:
        try:
            m = p.memory_info(); c = " ".join(p.cmdline())
            row["procs"].append({"pid": p.pid, "name": p.name(), "rss": m.rss >> 20, "private": (getattr(m, "private", 0) or 0) >> 20, "thr": p.num_threads(), "nice": str(p.nice()), "cmd": c[-60:], **status_mib(p.pid)})
        except psutil.Error: pass
    if WIN:
        import ctypes
        class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("total", "avail", "tp", "ap", "tv", "av", "ae")]
        m = M(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); row["commit_free"] = m.ap >> 20
    big = max(row["procs"], key = lambda p: p["rss"], default = {}); row["backend"] = big; ROWS.append(row); json.dump(ROWS, open(OUT / "rows.json", "w"), indent = 1)
    say("MEM", f"{tag:26s}", "| free RAM", row["avail"], "| commit free", row.get("commit_free", "-"), "| card used/free", *row["card"][:2], "| biggest", big.get("name"), {k: big.get(k) for k in ("rss", "private", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin") if big.get(k)}, "|", len(row["procs"]), "procs:", ", ".join(f"{p['name']}:{p['rss']}" for p in row["procs"] if p["rss"] > 60)); return row
def command():
    if not O.probe: return [exe()]
    d = OUT / "probe"; d.mkdir(exist_ok = True); os.environ["ZZ_PROBE"] = str(d); py = Path(H / "unsloth_studio" / ("Scripts/python.exe" if WIN else "bin/python"))
    return [str(py), "-c", f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); sys.argv[0] = 'unsloth'; import zz_probe; zz_probe.launch()"]
def probe(r):
    d = OUT / "probe"; (d / f"r{r}.go").write_text(""); t = d / f"r{r}.txt"
    for _ in range(240):
        time.sleep(1)
        if t.exists() and "PROBE END" in t.read_text(errors = "replace"): break
    say(f"PROBE round {r}\n" + (t.read_text(errors = "replace") if t.exists() else "no answer")); mem(f"{r} after the probe")
def start():
    global PROC
    first = command()
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(H), "UNSLOTH_API_ONLY": "1", "PYTHONUTF8": "1", "UNSLOTH_LOG_LEVEL": "INFO"}; log = open(OUT / "studio.log", "ab")
    PROC = sp.Popen([*first, "studio", "-H", "127.0.0.1", "-p", str(O.port)], stdout = log, stderr = sp.STDOUT, stdin = sp.DEVNULL, env = env)
    for _ in range(400):
        if PROC.poll() is not None: raise RuntimeError("Studio ended: " + (OUT / "studio.log").read_text(errors = "replace")[-3000:])
        try: call("/api/health", t = 5); break
        except Exception: time.sleep(1)
    boot = H / "auth/.bootstrap_password"; L = lambda p: call("/api/auth/login", {"username": "unsloth", "password": p})["access_token"]
    if boot.exists(): old = boot.read_text().strip(); TOK[0] = L(old); TOK[0] = call("/api/auth/change-password", {"current_password": old, "new_password": PW})["access_token"]
    else: TOK[0] = L(PW)
def login(): TOK[0] = call("/api/auth/login", {"username": "unsloth", "password": PW})["access_token"]
def logs(at):
    t = (OUT / "studio.log").read_text(errors = "replace")[at:]
    for l in t.splitlines():
        if re.search(r"Starting llama-server|REGISTER_HOST|expert cache|MoE cache|Load mode|fit-target|slower mode|raising --fit|Traceback|out of memory|MODEL.*evict|full Python GC|leftover|still", l): say("   LOG", re.sub(r'^\{"timestamp": "[^"]*", "level": "[^"]*", "event": ', "", l)[:900])
def size(): return (OUT / "studio.log").stat().st_size
def chat(r):
    at = size(); t = time.time(); b = {"model_path": O.chat}
    if O.ctx: b["max_seq_length"] = O.ctx
    j = call("/api/inference/load", b); dt = time.time() - t; say("CHAT loaded", j.get("status"), "ctx", j.get("context_length"), f"{dt:.0f} s"); logs(at); sp_ = []
    for k in range(3):
        for _ in range(60):
            t1 = time.time()
            try: x = call("/v1/chat/completions", {"model": "default", "stream": False, "max_tokens": 300, "temperature": 0, "enable_thinking": False, "messages": [{"role": "user", "content": f"Round {r}, story {k}: write a long story about a harbour and the people who work there."}]}); break
            except RuntimeError as e:
                if "model_indexing" not in str(e): raise
                time.sleep(2)
        y = x.get("timings") or {}; sp_.append(round(y.get("predicted_per_second") or (x.get("usage") or {}).get("completion_tokens", 0) / max(0.01, time.time() - t1), 1))
    say(f"SPEED round {r} | tok/s", sp_, "| load", round(dt, 1), "s"); ROWS.append({"tag": f"speed {r}", "toks": sp_, "ctx": j.get("context_length"), "load_s": dt}); mem(f"{r} chat loaded")
    call("/api/inference/unload", {"model_path": O.chat}); time.sleep(6); mem(f"{r} chat ejected")
def image(r):
    repo, f, *eng = O.images.split(",")[(r - 1) % len(O.images.split(","))].split(":"); at = size(); t = time.time(); b = {"model_path": repo, "gguf_filename": f}
    if eng or O.engine: b["engine"] = (eng or [O.engine])[0]
    b.update(json.loads(O.opts)); call("/api/inference/images/load", b); s = {}
    for _ in range(1500):
        s = call("/api/inference/images/status")
        if s.get("loaded"): break
        p = call("/api/inference/images/load-progress")
        if p.get("error") or p.get("phase") == "error": raise RuntimeError("image load: " + json.dumps(p)[:600])
        time.sleep(2)
    say("IMAGE loaded", repo, f"{time.time()-t:.0f} s", {k: s.get(k) for k in ("engine", "device", "offload_policy", "transformer_quant", "speed_mode", "memory_mode", "resident_mib")}); t = time.time()
    for k in range(2):
        g = call("/api/inference/images/generate", {"prompt": f"a red lighthouse on a rock, sunset, number {r}.{k}", "width": O.size, "height": O.size, "seed": r * 10 + k})
    say("IMAGE two pictures", f"{time.time()-t:.0f} s", str(g)[:80]); mem(f"{r} image drawn"); logs(at); call("/api/inference/images/unload", {}); time.sleep(6); mem(f"{r} image ejected")
    if str(r) in O.probe.split(","): probe(r)
def main():
    try:
        start(); mem("start"); time.sleep(20); mem("start + 20 s")
        for r in range(1, O.rounds + 1):
            login(); chat(r)
            if not O.skip_images:
                try: image(r)
                except Exception as e:
                    say("IMAGE FAILED", str(e)[:700]); logs(max(0, size() - 6000))
                    try: call("/api/inference/images/unload", {})
                    except Exception: pass
        time.sleep(30); mem("end + 30 s"); say("CYCLE DONE")
    finally:
        print("\nTABLE free RAM | backend rss / private / anon | card used")
        for x in ROWS:
            if "avail" in x: b = x["backend"]; print(f"{x['tag']:26s} {x['avail']:7d} | {b.get('rss', 0):6d} {b.get('private', 0):6d} {b.get('RssAnon', 0):6d} | {x['card'][0]}")
            else: print(f"{x['tag']:26s} tok/s {x['toks']}")
        sys.stdout.flush()
        try:
            import psutil; kids = psutil.Process(PROC.pid).children(recursive = True)
            if WIN: sp.run(["taskkill", "/T", "/F", "/PID", str(PROC.pid)], capture_output = True)
            else: PROC.terminate(); PROC.wait(60)
            for k in kids:
                try: k.kill()
                except psutil.Error: pass
        except Exception as e: say("stop:", e)
if O.what in ("linux", "win") and not (H / "auth").exists(): install()
main()
