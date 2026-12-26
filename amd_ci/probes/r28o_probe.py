#!/usr/bin/env python3
"""stable-diffusion.cpp Windows CPU bundles compared: pictures per build on this machine's processor. CPU only, base state only."""
import argparse, hashlib, json, os, platform, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path
B = json.loads("""{"A": ["r28o_old.zip", "384aa73896024335b5dfd69e2f21059f6dc544e44a8f9e3616ec686ad288608e"], "B": ["r28o_new.zip", "06491f0249f1edf3e81b349c571652976ae52075e8b416a8effcd081a8dda01d"], "C": ["r28o_clang.zip", "f039f75a395f5756af7f12237e08163bbc250666afa6bca62f57a649cf5aab8a"]}"""); PLAN = "klein3:16:3:ABCCBA,zimage:8:3:ABCCBA,klein4b:4:3:ACCA"; H = Path(__file__).resolve().parent; URL = "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r28o-bins/"
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "sum": []}
    def save(): out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    def say(x): rec["sum"].append(x); print(x, flush=True); save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(os.environ.get("RUNNER_TEMP") or os.environ["TEMP"]) / "r28o"; W.mkdir(parents=True, exist_ok=True); art = out.parent / "r28o"; art.mkdir(exist_ok=True)
    env = dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HOME=str(W / "hf"))
    def run(c, **e):
        q = subprocess.Popen([str(x) for x in c], cwd=W, env=dict(env, **e), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"); tail = []
        for l in q.stdout:
            l = l.rstrip(); tail = (tail + [l])[-40:]
            if l.startswith(("REC", "FETCH", "DONE")): say(l)
        return q.wait(), "\n".join(tail)
    try:
        say(f"CPU {platform.processor()} {os.cpu_count()}"); arms = []
        for k, (n, sha) in B.items():
            z = W / n; urllib.request.urlretrieve(URL + n, z); assert hashlib.sha256(z.read_bytes()).hexdigest() == sha, "other build " + n
            zipfile.ZipFile(z).extractall(W / k); d = next((W / k).rglob("sd-server.exe")).parent; arms.append(f"{k}={d}")
        rc, t = run([sys.executable, "-m", "pip", "install", "-q", "pillow", "huggingface_hub"]); say(f"pip rc {rc} {t[-200:] if rc else ''}")
        f = "import sys, runpy; sys.path.insert(0, %r); import hubpin, os; os.environ['HF_ENDPOINT'] = hubpin.start(); sys.argv = ['b', %r, %r, 'fetch=1']; runpy.run_path(%r, run_name='__main__')" % (str(H), str(art), PLAN, str(H / "r28o_bench.py"))
        t0 = time.time(); rc, t = run([sys.executable, "-c", f]); say(f"fetch rc {rc} {time.time() - t0:.0f} s")
        if rc: raise RuntimeError(t[-1500:])
        rc, t = run([sys.executable, "-u", H / "r28o_bench.py", art, PLAN, *arms], HF_ENDPOINT="https://huggingface.co")
        if rc: raise RuntimeError(t[-2500:])
    except Exception: rec["error"] = traceback.format_exc()[-3500:]; print(rec["error"], flush=True)
    save(); return 0
sys.exit(main())
