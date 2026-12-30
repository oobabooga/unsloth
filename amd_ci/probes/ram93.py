#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ram93.py (issue 28293): how much RAM and commit (RAM + page file) does a launch with the experts in page-locked RAM take on Windows with HIP, while it loads and in long prompts?
Launches: plans93.json, Studio's own plans for an RX 7900 GRE 16 GB, 48 GB RAM, 34.6 GB of it free: N = load mode none (with pull request 28343), M = mapped (today). This GPU shares the RAM and llama.cpp's fitter counts it differently, so the placement is fixed: all layers on the GPU, all experts in RAM, expert cache 4,096 MiB; a second process fills the RAM until the free part is 34.6 GB plus that amount.
Written before the run. ANSWERS: (a) load peak = lowest free RAM while loading against free RAM when ready; a margin for the load is needed only if the peak is more than 512 MiB below; (b) RAM taken at the worst moment against Studio's sum for N; (c) RAM of the filler moved to the page file (more than 512 MiB = other programs would have suffered). GUARD: ends the server below 3 GiB of free RAM or 3 GiB of free commit. VOID: N and M not different, layers of the model not on the GPU, no 20,000-token prompt."""
import argparse, ctypes, hashlib, json, os, re, socket, subprocess, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
WIN = os.name == "nt"; EXE = ".exe" if WIN else ""; HERE = Path(__file__).resolve().parent; T0 = time.time(); K = ctypes.WinDLL("kernel32") if WIN else None
TAG = "b13729-mix-2232914"; ZIP = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-rocm-gfx1151.zip" % (TAG, TAG); SHA = "c24858995003cdb03149e77201f012cef475b3d26ca6d007f3bd1b9174f7d94c"
REPO = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
CARD = 13876; AVAIL = 35430
def log(*a): print("[%4ds]" % (time.time() - T0), *a, file=sys.stderr, flush=True)
class PERF(ctypes.Structure): _fields_ = [("cb", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in ("ct", "cl", "cp", "pt", "pa", "sc", "kt", "kp", "kn", "page")] + [(n, ctypes.c_uint32) for n in ("h", "p", "t")]
class PMC(ctypes.Structure): _fields_ = [("cb", ctypes.c_uint32), ("f", ctypes.c_uint32)] + [(x, ctypes.c_size_t) for x in ("pw", "ws", "a", "b", "c", "d", "pf", "pp", "private")]
def mem():
    if not WIN: return dict(ram=60000, commit=20000, limit=90000)
    p = PERF(); p.cb = ctypes.sizeof(p); ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(p), p.cb); k = p.page / 1048576; return dict(ram=int(p.pa * k), commit=int(p.ct * k), limit=int(p.cl * k))
def proc(p):
    if not WIN: return dict(ws=0, private=0)
    c = PMC(); c.cb = ctypes.sizeof(c); f = ctypes.WinDLL("psapi").GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]; f(int(p._handle), ctypes.byref(c), c.cb); return dict(ws=c.ws >> 20, private=c.private >> 20)
def get(url, dst, size=None, sha=None):
    if dst.exists() and (not size or dst.stat().st_size == size): return dst
    if not size:
        for i in range(4):
            try: urllib.request.urlretrieve(url, dst); break
            except OSError as e: log("again", e); time.sleep(5 * i + 1)
        if sha and hashlib.sha256(dst.read_bytes()).hexdigest() != sha: raise SystemExit("sha256 of " + url)
        return dst
    t = dst.with_suffix(".part"); step = 64 << 20
    with open(t, "wb") as f: f.truncate(size)
    def part(o):
        for i in range(8):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (o, min(size, o + step) - 1)}), timeout=60); b = r.read()
                if len(b) != min(size, o + step) - o: raise OSError("short")
                with open(t, "r+b") as f: f.seek(o); f.write(b)
                return
            except OSError as e:
                if i == 7: raise
                time.sleep(2 * i + 1)
    with ThreadPoolExecutor(12) as x: list(x.map(part, range(0, size, step)))
    os.replace(t, dst); return dst
FILL = r"""
import ctypes, os, sys, time
mib = int(sys.argv[1]); blk = [os.urandom(1 << 20) for _ in range(8)]; keep = []
for i in range(mib // 256):
    b = bytearray(256 << 20)
    for j in range(256): b[j << 20:(j + 1) << 20] = blk[(i + j) % 8]; b[j << 20:(j << 20) + 8] = (i * 256 + j).to_bytes(8, "little")
    keep.append(b)
print("READY", flush=True); sys.stdin.read()
"""
def filler(avail):
    m = mem()["ram"] - avail
    if m < 1024: return None
    p = subprocess.Popen([getattr(sys, "_base_executable", None) or sys.executable, "-c", FILL, str(m)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); p.stdout.readline(); time.sleep(2); return p
def text(k, n): return "".join("Log %d-%d: the ferry to island %d leaves pier %d at %d past %d with %d crates of %s.\n" % (k, i, i * 7 % 31, i * k % 19, i * 13 % 60, i % 24, i * 17 % 97, ("salt", "rope", "glass", "tea", "paper")[(i + k) % 5]) for i in range(n))
def devfree(exe):
    o = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=90, env=dict(os.environ, PATH=str(exe.parent) + os.pathsep + os.environ["PATH"])); o = o.stdout + o.stderr; m = re.search(r"ROCm0\s*:.*\((\d+) MiB, (\d+) MiB free\)", o)
    if not m: raise SystemExit("no ROCm0: " + o[-600:])
    return int(m[2]), m[0]
def run(exe, name, plan, files, lf):
    fl = filler(AVAIL + CARD) if name != "R" else None; free, _ = devfree(exe); v, w, i = plan["argv"], [], 0
    while i < len(v):
        a = v[i]; i += 1
        if a in ("--port", "--host", "--api-key-file", "--slot-save-path", "--alias"): i += 1; continue
        if a in ("--fit", "--fit-target", "--fit-ctx", "--moe-cache-mib"): i += 1; continue
        w.append(str(files[a.rsplit("/", 1)[1]]) if "@MODELS@" in a else a)
    w += ["--fit", "off", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4096", "--lazy-mode", "on"] + ([] if name == "N" or name == "R" else ["--load-mode", "mmap"])   # a shared GPU keeps the lookup table in RAM and llama.cpp leaves the map by itself; a separate card does neither
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {k: x for k, x in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; env.update({k: x for k, x in plan["env"].items() if k != "LLAMA_MAR"}); env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    b = mem(); fw = proc(fl)["ws"] if fl else 0; r = dict(name=name, driver_free=free, argv=w, before=b, filler_ws=fw, guard=None, phases={}); ph = ["load"]; t = time.time(); log(name, "start", b, "driver free", free, "filler", fw)
    with open(lf, "w") as f: p = subprocess.Popen([str(exe), *w, "--host", "127.0.0.1", "--port", str(port)], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(exe.parent))
    def watch():
        while p.poll() is None:
            m = mem(); q = proc(p); x = r["phases"].setdefault(ph[0], dict(low_ram=1 << 30, peak_commit=0, peak_ws=0, peak_private=0, filler_low=1 << 30)); x["low_ram"] = min(x["low_ram"], m["ram"]); x["peak_commit"] = max(x["peak_commit"], m["commit"]); x["peak_ws"] = max(x["peak_ws"], q["ws"]); x["peak_private"] = max(x["peak_private"], q["private"]); x["limit"] = m["limit"]
            if fl: x["filler_low"] = min(x["filler_low"], proc(fl)["ws"])
            if m["ram"] < 3072 or m["limit"] - m["commit"] < 3072: r["guard"] = dict(m, phase=ph[0]); p.kill()
            time.sleep(.05)
    threading.Thread(target=watch, daemon=True).start()
    def post(msgs, n): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(dict(messages=msgs, max_tokens=n, temperature=0, seed=1, chat_template_kwargs=dict(enable_thinking=False))).encode(), {"Content-Type": "application/json"}), timeout=900))
    try:
        while True:
            if p.poll() is not None: r["ended"] = p.returncode; break
            if time.time() - t > 420: r["ended"] = "no health"; break
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3)).get("status") == "ok": r["load_s"] = round(time.time() - t, 1); break
            except OSError: pass
            time.sleep(.1)
        if "load_s" in r:
            ph[0] = "ready"; time.sleep(3); r["ready"] = mem(); r["at_ready"] = proc(p); r["reqs"] = []
            for name_, k, n in (("short", 0, 0), ("20K a", 3, 650), ("20K b", 5, 650), ("40K c", 7, 1300), ("short again", 0, 0), ("20K d", 11, 650)):
                ph[0] = name_; y = post([dict(role="user", content=(text(k, n) + "\n" if n else "") + "Write a story of about 250 words about a lighthouse.")], 256); q = y["timings"]; r["reqs"].append((name_, q["prompt_n"], round(q["prompt_per_second"]), round(q["predicted_per_second"], 1), mem()["ram"])); log(name, r["reqs"][-1])
            ph[0] = "end"; r["at_end"] = dict(mem(), **proc(p))
    except Exception as e: r["failed"] = repr(e)[:300]  # noqa: BLE001
    if p.poll() is None:
        p.terminate()
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    if fl: r["filler_end"] = proc(fl)["ws"]; fl.kill(); fl.wait()
    time.sleep(3); o = open(lf, encoding="utf-8", errors="replace").read(); r["log"] = [l[:260] for l in o.splitlines() if re.search(r"buffer size|reserve|MoE cache|moe cache|load_mode|out of memory|failed|error|prompt cache|not support", l)][:70]; r["checkpoints"] = len(re.findall("created context checkpoint", o)); r["tail"] = o.splitlines()[-8:] if "load_s" not in r else []; return r
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path); ap.add_argument("--cache", type=Path); a = ap.parse_args(); C = a.cache or Path(os.environ.get("AMD_CI_WORK") or a.out.parent) / "ram93"; C.mkdir(parents=True, exist_ok=True); obs = dict(state=a.state, before=mem(), runs=[])
    import shutil; log("disk free GB", shutil.disk_usage(C).free >> 30, mem()); files = {n: get(REPO + u, C / n, s) for u, n, s in FILES}; log("files ready")
    d = C / "pkg"
    if not d.exists(): zipfile.ZipFile(get(ZIP, C / "p.zip", None, SHA)).extractall(d)
    exe = next(d.rglob("llama-server" + EXE)); obs["device"] = devfree(exe)[1]; log(obs["device"])
    plans = json.loads((HERE / "plans93.json").read_text(encoding="utf-8"))
    for i, n in enumerate("RN" if a.state == "base" else "MN"):   # R = N without the filler
        r = run(exe, n, plans["N" if n == "R" else n], files, C / ("srv_%s_%d_%s.log" % (a.state, i, n))); obs["runs"].append(r); a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8"); log("RESULT", n, json.dumps({k: v for k, v in r.items() if k not in ("argv", "log")})[:2500])
    return 0
FILES = [('UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 25096552544), ('UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf', 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf', 11520258240), ('mmproj-BF16.gguf', 'mmproj-BF16.gguf', 902822144)]
if __name__ == "__main__": sys.exit(main())
