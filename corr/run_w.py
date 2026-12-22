#!/usr/bin/env python3
"""run_w.py --work DIR: does the SHIPPED r14.2 Windows ROCm gfx1151 prebuilt start Inkling-2-Mini with Studio's launch argv? + fa_probe on the shipped dlls."""
import argparse, concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
W = a.work; O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); PORT = 18533; S = {}
def save(): json.dump(S, open(os.path.join(O, "summary.json"), "w"), indent=1)
ex = cf.ThreadPoolExecutor(6); MD = os.path.join(W, "m"); f = {k: ex.submit(fetch, k, os.path.join(W, "dl") if k == "win" else MD) for k in ("win", "ink", "inkd", "inkm")}
ship = os.path.join(W, "ship"); zipfile.ZipFile(f["win"].result()).extractall(ship)
srv = glob.glob(os.path.join(ship, "**", "llama-server.exe"), recursive=True)[0]; ship = os.path.dirname(srv)
rc, t = run([sys.executable, os.path.join(H, "fa_probe.py"), ship, "--tag", "ship-win", "--heads", "256,128", "--out", O + "/fa_ship.json"], O + "/fa_ship.log", None, 2400)
S["fa_ship"] = [l for l in t.splitlines() if "FA_PROBE" in l]; log(*S["fa_ship"]); save()
sys32 = os.path.join(W, "ship_sys32"); shutil.copytree(ship, sys32)
for n in ("amdhip64_7.dll", "amd_comgr.dll"):
    p = os.path.join(sys32, n)
    if os.path.exists(p): os.remove(p)
m = f["ink"].result(); [f[k].result() for k in ("inkd", "inkm")]
argv = [x.replace("{m}", MD) for x in json.load(open(os.path.join(H, "caps.json")))["caps"]["windows/ink"]["argv"]]
def drop(v, *flags):
    o = []; i = 0
    while i < len(v):
        if v[i] in flags: i += 2; continue
        o.append(v[i]); i += 1
    return o
def http(path, body=None, to=600):
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=to))
def serve(tag, d, args):
    lf = open(os.path.join(O, "srv_%s.log" % tag), "wb"); t0 = time.time()
    env = dict(os.environ); env["PATH"] = d + os.pathsep + env["PATH"]
    p = subprocess.Popen([os.path.join(d, "llama-server.exe"), "-m", m, "--host", "127.0.0.1", "--port", str(PORT)] + args, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=d)
    r = {"up": False, "replies": []}
    while time.time() - t0 < 420 and p.poll() is None:
        try:
            if http("/health", to=5).get("status") == "ok": r["up"] = True; break
        except Exception: time.sleep(2)
    r["load_s"] = round(time.time() - t0, 1)
    if r["up"]:
        q = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Process -Id %d -Module | Where-Object {$_.ModuleName -match 'amdhip|rocblas|hipblas'}).FileName" % p.pid], capture_output=True, text=True); r["dlls"] = q.stdout.split("\n")[:6]
        for pr in ("What is the capital of France? Answer in one word.", "Summarize this in one sentence: " + "The quick brown fox jumps over the lazy dog near the river bank. " * 150):
            try:
                j = http("/v1/chat/completions", {"messages": [{"role": "user", "content": pr}], "max_tokens": 96, "temperature": 0})
                c = j["choices"][0]["message"]; r["replies"].append([(c.get("reasoning_content") or "")[:80], (c.get("content") or "")[:80], {k: j["timings"].get(k) for k in ("predicted_per_second", "draft_n", "draft_n_accepted", "prompt_n")}])
            except Exception as e: r["replies"].append(repr(e)); break
        time.sleep(1)
    r["rc_before_kill"] = p.poll()
    if p.poll() is None: p.kill()
    p.wait(); lf.close()
    x = open(os.path.join(O, "srv_%s.log" % tag), encoding="utf-8", errors="replace").read().splitlines()
    r["crash"] = [l[:200] for l in x if "Exception Code" in l or l.startswith(" #0") or l.startswith(" #6")][:4]
    S[tag] = r; save(); log(tag, json.dumps(r)[:900]); return r
ok = lambda r: r["up"] and r["rc_before_kill"] is None and all(isinstance(x, list) for x in r["replies"])
A = [serve("ship_studio_%d" % i, ship, argv) for i in range(2)]
B = serve("sys32_hip", sys32, argv)
if not all(ok(x) for x in A) or not ok(B):
    d = sys32 if all(ok(x) for x in A) else ship; n = "sys32_" if d == sys32 else "ship_"
    spec = drop(argv, "--model-draft", "--spec-type", "--spec-draft-n-max", "--spec-draft-n-ubatch")
    serve(n + "nowarmup", d, argv + ["--no-warmup"]); serve(n + "nodspark", d, spec); serve(n + "nommproj", d, drop(argv, "--mmproj")); serve(n + "nodspark_nommproj", d, drop(spec, "--mmproj"))
S["verdict"] = "SHIP_OK" if all(ok(x) for x in A) else "SHIP_CRASH"; save(); log("RUN_W DONE", S["verdict"])
