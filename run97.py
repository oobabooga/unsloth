"""run97.py --kind 0|1 --shard K --procs N [--timeout-min M]: unsloth main's test files, then the failing files with the public tree on the same machine. CPU only."""
import argparse, json, os, re, shutil, subprocess, sys, time
ap = argparse.ArgumentParser()
for k, v in (("kind", 0), ("shard", 0), ("procs", 10), ("timeout-min", 85), ("full", 0)): ap.add_argument("--" + k, type=int, default=v)
a = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); WIN = os.name == "nt"
W = os.path.join(os.environ["AMD_CI_WORK"], "m"); OUT = os.path.join(os.environ["AMD_CI_WORK"], "out"); os.makedirs(W, exist_ok=True); os.makedirs(OUT, exist_ok=True)
print(sys.version, os.cpu_count(), "cores", shutil.disk_usage(W).free >> 30, "GB free", flush=True)
env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "UV_", "HF_", "TORCH", "TRITON", "AMD_CI_", "PYTHONPATH", "VIRTUAL_ENV"))}
env.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", UV_NO_CONFIG="1", UV_DEFAULT_INDEX="https://pypi.org/simple", PIP_CONFIG_FILE=os.devnull, STG_OS="windows-latest" if WIN else "ubuntu-latest", PYTHONUTF8="1", UV_CACHE_DIR=os.path.join(W, "uvc"), HOME=os.path.join(W, "home"), CI="true", UV_PYTHON_INSTALL_DIR=os.path.join(W, "py"))
if WIN: env.update(USERPROFILE=env["HOME"], LOCALAPPDATA=os.path.join(env["HOME"], "AppData", "Local"), APPDATA=os.path.join(env["HOME"], "AppData", "Roaming"))
for k in ("HOME", "LOCALAPPDATA", "APPDATA"):
    if k in env and env[k].startswith(W): os.makedirs(env[k], exist_ok=True)
def sh(c, **k): print("+", " ".join(c)[:300], flush=True); return subprocess.run(c, env=k.pop("env", env), **k).returncode
uv = shutil.which("uv")
if not uv:
    b = os.path.join(W, "boot"); sh([sys.executable, "-m", "venv", b]); p = os.path.join(b, "Scripts" if WIN else "bin", "python.exe" if WIN else "python")
    if sh([p, "-m", "pip", "install", "-q", "uv"]) == 0: uv = os.path.join(os.path.dirname(p), "uv.exe" if WIN else "uv")
    else: sh(["bash", "-c", "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=%s sh" % W]); uv = os.path.join(W, "uv")
assert sh([uv, "venv", "--seed", "--python", "3.12", os.path.join(W, "venv")]) == 0
py = os.path.join(W, "venv", "Scripts", "python.exe") if WIN else os.path.join(W, "venv", "bin", "python"); env["PATH"] = os.path.dirname(py) + os.pathsep + env["PATH"]
assert sh([py, "-m", "pip", "install", "-q", "uv"]) == 0
S = json.load(open(os.path.join(HERE, "payload", "spec.json"))); T0 = time.time()
def go(name, arm, files, minutes):
    d = os.path.join(W, name); shutil.copytree(os.path.join(HERE, "payload"), os.path.join(d, "payload")); json.dump(dict(S, shards=[files], procs=a.procs, timeout_min=minutes, **({"with": S["withs"][arm]} if "withs" in S else {})), open(os.path.join(d, "payload", "spec.json"), "w"))
    p = subprocess.Popen([py, "payload/driver.py", "--arm", str(arm), "--env", str(a.kind), "--shard", "0"], cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    with open(os.path.join(OUT, name + ".log"), "w", encoding="utf-8") as f:
        for l in p.stdout: f.write(l); f.flush(); l.startswith(" + ") or print(l, end="", flush=True)
    p.wait(); o = os.path.join(d, "out")
    for f in ("files.json", "summary.json"):
        if os.path.exists(os.path.join(o, f)): shutil.copy(os.path.join(o, f), os.path.join(OUT, name + "_" + f))
    f = os.path.join(o, "files.json"); return json.load(open(f)) if os.path.exists(f) else None
F = S["shards"][a.shard]; d = go("main", 0, F, a.timeout_min)
if d is None: print("NO RESULT"); sys.exit(1)
n = {}
for x in d.values():
    for v in x["t"].values(): n[v[0]] = n.get(v[0], 0) + 1
print("SB_DONE", len(d), "files", n, "minutes", round((time.time() - T0) / 60, 1), flush=True)
bad = [f for f, x in d.items() if any(v[0] == "failed" for v in x["t"].values()) and not x.get("end")]; print("AGAIN WITH THE FROZEN ZOO", len(bad), bad, flush=True)
B = go("public", 1, F if a.full else bad, 40) or {} if bad or a.full else {}
if a.full:
    c = {}
    for x in B.values():
        for v in x["t"].values(): c[v[0]] = c.get(v[0], 0) + 1
    print("OLD ARM", len(B), "files", c); print("RAN NOTHING", [f for f in F if not any(v[0] != "skipped" for v in d.get(f, {"t": {}})["t"].values())])
for f, x in d.items():
    if x.get("end"): print("RANOUT", f, repr(x["end"][-120:]))
    for t, v in x["t"].items():
        if v[0] == "failed":
            o = B.get(f, {"t": {}}); w = o["t"].get(t, ["cut off" if o.get("end") else "no such test"])[0]
            print("FAILS-BOTH" if w == "failed" else "NEWFAIL", t, "| frozen:", w, "|", re.sub(r"\s+", " ", v[2])[-700:])
print("SB_END", flush=True)
