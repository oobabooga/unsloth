#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Probe: Studio's own launch on a Windows PC with an AMD GPU, ROCm and Vulkan: planned by the state's tree (hotcap_amd.py), then really started. Observes only."""
import argparse, ctypes, hashlib, json, os, re, socket, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
WIN = os.name == "nt"; EXE = ".exe" if WIN else ""; HERE = Path(__file__).resolve().parent; T0 = time.time()
TAG = "b13729-mix-8561dd4"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-%%s.zip" % (TAG, TAG)
ZIPS = {"rocm": ("rocm-gfx1151", "e2154f865c5af073fea7526fc78738f7dd7b31310bfb63c729764d36c2c85c84"), "vulkan": ("vulkan", "581dd3039cd3cd91abf3603fd4ee9eaa27c68a7dedef6091e5edbf436568d21d")}
MODEL = ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf")
def log(*a): print("[%4ds]" % (time.time() - T0), *a, file=sys.stderr, flush=True)
class PERF(ctypes.Structure): _fields_ = [("cb", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in ("ct", "cl", "cp", "pt", "pa", "sc", "kt", "kp", "kn", "page")] + [(n, ctypes.c_uint32) for n in ("h", "p", "t")]
def mem():
    if not WIN: return dict(ram=60000, commit=20000, limit=90000)
    p = PERF(); p.cb = ctypes.sizeof(p); ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(p), p.cb); k = p.page / 1048576; return dict(ram=int(p.pa * k), commit=int(p.ct * k), limit=int(p.cl * k))
def get(url, dst, sha=None):
    if not dst.exists():
        t = dst.with_suffix(".part")
        for i in range(4):
            try: urllib.request.urlretrieve(url, t); break
            except OSError as e:
                log("download again", e); time.sleep(5 * i)
        if sha and hashlib.sha256(t.read_bytes()).hexdigest() != sha: raise SystemExit("sha256 of " + url)
        os.replace(t, dst)
    return dst
def start(exe, plan, lf):
    v, w, i = plan["argv"][1:], [], 0
    while i < len(v):
        if v[i] in ("--port", "--host", "--api-key-file"): i += 2; continue
        w.append(v[i])
        if v[i] == "--slot-save-path": i += 1; d = lf.parent / "slots"; d.mkdir(exist_ok=True); w.append(str(d))
        i += 1
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {k: x for k, x in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; env.update({k: x for k, x in (plan["env"] or {}).items() if k.upper() != "PATH"}); env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", ""); base = mem(); r = dict(argv=w, before=base, guard=None); t = time.time()
    with open(lf, "w") as f: p = subprocess.Popen([str(exe), *w, "--host", "127.0.0.1", "--port", str(port)], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(exe.parent))
    def guard():
        while p.poll() is None:
            m = mem()
            if m["ram"] < 4096 or m["limit"] - m["commit"] < 3072: r["guard"] = m; p.kill()
            time.sleep(.1)
    threading.Thread(target=guard, daemon=True).start()
    def post(text, n): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(dict(messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, seed=1)).encode(), {"Content-Type": "application/json"}), timeout=400))
    try:
        while True:
            if p.poll() is not None: r["ended"] = p.returncode; break
            if time.time() - t > 240: r["ended"] = "no health after 240 s"; break
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3)).get("status") == "ok": r["load_s"] = round(time.time() - t, 1); break
            except OSError: pass
            time.sleep(.2)
        if "load_s" in r:
            time.sleep(1); m = mem(); r["ready"] = {k: m[k] - base[k] for k in m}; x = post("What is the capital of France? Answer in one sentence.", 400); c = x["choices"][0]["message"]; r["answer"] = ((c.get("content") or "") or (c.get("reasoning_content") or ""))[-300:]; r["write"] = round(x["timings"]["predicted_per_second"], 1)
            y = post("".join("Line %d: the ferry to island %d leaves at %d past %d.\n" % (i, i * 7 % 31, i * 13 % 60, i % 24) for i in range(260)) + "\nWhen does the ferry of line 5 leave?", 64); r["prompt"] = (y["timings"]["prompt_n"], round(y["timings"]["prompt_per_second"])); r["write_long"] = round(y["timings"]["predicted_per_second"], 1); m = mem(); r["after_prompt"] = {k: m[k] - base[k] for k in m}
    except Exception as e: r["failed"] = repr(e)[:300]  # noqa: BLE001
    if p.poll() is None:
        p.terminate()
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    time.sleep(2); m = mem(); r["after_end"] = {k: m[k] - base[k] for k in m}; L_ = open(lf, encoding="utf-8", errors="replace").read(); r["refused"] = [l[:240] for l in L_.splitlines() if re.search(r"does not fit|not loading the model|failed to load model|out of memory|failed to allocate", l, re.I)][:6]; r["layers"] = (re.findall(r"offloaded (\d+/\d+) layers", L_) or [None])[-1]; r["devices"] = sorted(set(re.findall(r"(?:ROCm|Vulkan)\d+ *(?:\(|: )[^\n]{0,60}", L_)))[:3]; r["tail"] = L_.splitlines()[-6:] if "load_s" not in r else []; return r
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path); ap.add_argument("--cache", type=Path); a = ap.parse_args(); C = a.cache or Path(os.environ.get("AMD_CI_WORK") or a.out.parent) / "hot943"; C.mkdir(parents=True, exist_ok=True); obs = dict(state=a.state, before=mem(), cases={})
    model = Path(os.environ["HOT_MODEL"]) if os.environ.get("HOT_MODEL") else get("https://huggingface.co/%s/resolve/main/%s" % MODEL, C / MODEL[1]); obs["model"] = [model.name, model.stat().st_size]
    for kind, (z, sha) in ZIPS.items():
        d = Path(os.environ["HOT_PKG_" + kind]) if os.environ.get("HOT_PKG_" + kind) else C / ("%s_%s" % (kind, a.state))
        if not d.exists(): zipfile.ZipFile(get(REL % z, C / (z + ".zip"), sha)).extractall(d)
        exe = next(d.rglob("llama-server" + EXE))
        for case in ("real", "filled"):
            o = C / ("%s_%s_%s.json" % (a.state, kind, case)); r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "hotcap_amd.py"), str(a.checkout / "studio" / "backend"), str(exe), str(model), kind, case, str(o)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=400); plan = json.loads(o.read_text(encoding="utf-8")) if o.exists() else {}; x = dict(plan_error=plan.get("err"), warning=plan.get("warning"), seen=plan.get("seen"), studio=plan.get("studio"))
            if plan.get("argv"): log(a.state, kind, case, " ".join(plan["argv"][3:])); x["run"] = start(exe, plan, C / ("srv_%s_%s_%s.log" % (a.state, kind, case)))
            else: x["plan_error"] = x["plan_error"] or (r.stdout + r.stderr)[-1500:]
            obs["cases"][kind + " " + case] = x; log(a.state, kind, case, json.dumps({k: v for k, v in (x.get("run") or x).items() if k not in ("argv", "tail")})[:900]); a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
