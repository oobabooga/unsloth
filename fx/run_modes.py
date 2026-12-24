#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Load modes of a model that is larger than the free memory, on an integrated GPU under Windows (Vulkan).

Qwen4-35B-A3B UD-IQ1_S: 9.1 GiB of weights and a 10.7 GiB lookup table. A second process holds locked memory so that a set amount is left:
 all = nothing held; 16 GiB = the weights fit, weights and table do not; 7 GiB = not even the weights fit.
For every load mode: does it load, how long, what is left, and how fast it writes. Order is rotated between the rounds."""
import argparse, concurrent.futures as cf, ctypes, hashlib, json, os, socket, statistics, subprocess, sys, time, urllib.request, zipfile
HOLD = r'''
import ctypes, ctypes.wintypes as w, sys, time
k = ctypes.WinDLL("kernel32", use_last_error=True); keep = int(float(sys.argv[1]) * 2**30)
class M(ctypes.Structure): _fields_ = [("n", w.DWORD), ("load", w.DWORD)] + [(x, ctypes.c_uint64) for x in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
def mem(): m = M(); m.n = ctypes.sizeof(M); k.GlobalMemoryStatusEx(ctypes.byref(m)); return m
k.VirtualAlloc.restype = ctypes.c_void_p; k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, w.DWORD, w.DWORD]; k.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
k.GetCurrentProcess.restype = w.HANDLE; k.SetProcessWorkingSetSize.argtypes = [w.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
C = 512 << 20; held = locked = 0
while mem().ap > keep + C // 2:
    p = k.VirtualAlloc(None, C, 0x3000, 4)
    if not p: break
    ctypes.memset(p, 0x5a, C); held += C
    k.SetProcessWorkingSetSize(k.GetCurrentProcess(), held + (256 << 20), held + (512 << 20))
    locked += bool(k.VirtualLock(p, C))
print("HELD %.1f GiB locked %.1f GiB left %.1f GiB" % (held / 2**30, locked * C / 2**30, mem().ap / 2**30), flush=True)
while True: time.sleep(60)
'''
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; os.makedirs(O, exist_ok=True); os.makedirs(W + "/dl", exist_ok=True); T0 = time.time(); R = {"runs": []}
for x in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(x, None)
def log(*x): print("%6.0f" % (time.time() - T0), *x, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
RL = "https://github.com/unslothai/llama.cpp/releases/download/"; HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-0000%d-of-00002.gguf"
EN = {"b13171": (RL + "b13171-mix-036ab38/app-b13171-mix-036ab38-windows-x64-vulkan.zip", "d2f37e8814f283af8f75ec906319995f8c0a18666cd93e35207f2776a6864280"),
      "b13656": (RL + "b13656-mix-68a3149/app-b13656-mix-68a3149-windows-x64-vulkan.zip", "0cce8051b4b5573e91754bc45fbbc81b1e243f7578e7adf5c3bfdec547e48b32")}
MO = [(HF % 1, "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"), (HF % 2, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
def fetch(u, sha):
    d = W + "/dl/" + u.rsplit("/", 1)[1]
    for i in range(8):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(d, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""): o.write(b); h.update(b)
            if h.hexdigest() == sha: log("fetched", os.path.basename(d)); return d
            log("sha mismatch", d)
        except Exception as e: log("retry", repr(e)[:200]); time.sleep(10)
    raise SystemExit("DL_FAIL " + u)
class M(ctypes.Structure): _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(x, ctypes.c_uint64) for x in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
def mem():
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return {"ram": round(m.ap / 2**30, 1), "commit": round(m.apf / 2**30, 1), "total": round(m.tp / 2**30, 1)}
with cf.ThreadPoolExecutor(4) as ex: f = [ex.submit(fetch, *x) for x in list(EN.values()) + MO]; P = [x.result() for x in f]
EXE = {}
for n, z in zip(EN, P):
    zipfile.ZipFile(z).extractall(W + "/b/" + n)
    EXE[n] = next(os.path.join(d, x) for d, _, fs in os.walk(W + "/b/" + n) for x in fs if x == "llama-server.exe")
G = P[2]; R["host"] = mem(); log("host", R["host"], EXE)
for n in EXE:
    o = subprocess.run([EXE[n], "--help"], capture_output=True, text=True, errors="replace"); t = o.stdout + o.stderr
    R["flags_" + n] = [l.strip()[:200] for l in t.splitlines() if "--load-mode" in l or "--lazy-mode" in l]; log(n, R["flags_" + n])
TXT = "The river town kept a careful record of every boat, every storm and every harvest. " * 40 + "\n\nWrite a long, detailed story about the person who kept that record."
def post(port, body, t): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/completion" % port, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=t))
def one(tag, eng, args, left, rnd):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); lf = "%s/%s_%s_%s_%d.log" % (O, eng, tag.replace(" ", "_"), left, rnd)
    r = {"engine": eng, "mode": tag, "left": left, "round": rnd, "before": mem()}; t = time.time(); low = 1e9
    with open(lf, "w") as L:
        p = subprocess.Popen([EXE[eng], "-m", G, "-ngl", "99", "-c", "16384", "-np", "1", "-fa", "on", "--fit", "off", "--no-warmup", "--port", str(port)] + args, stdout=L, stderr=L)
        ok = False
        while time.time() - t < 420 and p.poll() is None:
            low = min(low, mem()["ram"])
            try:
                if urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5).status == 200: ok = True; break
            except Exception: time.sleep(0.5)
        r["load_s"] = round(time.time() - t, 1); r["loaded"] = ok; r["rc"] = p.poll()
        if ok:
            r["after_load"] = mem(); r["write"] = []; r["prompt"] = []
            try:
                for i in range(3):
                    j = post(port, {"prompt": TXT + " %d" % i, "n_predict": 160, "ignore_eos": True, "temperature": 0, "cache_prompt": False}, 420)["timings"]
                    r["write"].append(round(j["predicted_per_second"], 2)); r["prompt"].append(round(j["prompt_per_second"], 1)); low = min(low, mem()["ram"])
            except Exception as e: r["error"] = repr(e)[:200]; r["rc"] = p.poll()
            r["after"] = mem()
        r["lowest_ram"] = low; p.kill(); p.wait()
    t = open(lf, errors="replace").read(); r["log"] = [l.strip()[:220] for l in t.splitlines() if any(x in l for x in ("load_mode", "lazy read enabled", "model buffer size", "KV buffer size", "rror", "failed", "splits"))][:14]
    R["runs"].append(r); save(); log(json.dumps({x: r[x] for x in r if x != "log"})); time.sleep(4)
Q = ["-ctk", "q8_0", "-ctv", "q8_0"]
A = {"none": ["--load-mode", "none"], "none, table on disk": ["--load-mode", "none", "--lazy-mode", "on"], "mmap": ["--load-mode", "mmap"], "mmap, table on disk": ["--load-mode", "mmap", "--lazy-mode", "on"], "dio": ["--load-mode", "dio"]}
CELLS = [("b13656", m, Q + x) for m, x in A.items()] + [("b13171", m, Q + A[m]) for m in ("none", "none, table on disk", "mmap, table on disk")]
KV = [("b13656", "f16 KV, none", A["none"]), ("b13171", "f16 KV, none", A["none"])]
for left in ("all", "16", "7"):
    h = None
    if left != "all":
        open(W + "/hold.py", "w").write(HOLD); h = subprocess.Popen([sys.executable, W + "/hold.py", left], stdout=subprocess.PIPE, text=True); l = h.stdout.readline().strip(); R["hold_" + left] = l; log(l)
    try:
        for rnd in range(2):
            C = [(e, m.replace(",", ""), x) for e, m, x in CELLS + (KV if left == "all" else [])]
            for e, m, x in (C if rnd == 0 else C[::-1]):
                if time.time() - T0 > 90 * 60: log("TIME"); break
                one(m, e, x, left, rnd)
    finally:
        if h: h.kill(); h.wait(); time.sleep(5)
T = {}
for r in R["runs"]: T.setdefault((r["left"], r["engine"], r["mode"]), []).append(r)
print("%-5s %-8s %-24s %-8s %-14s %-22s %s" % ("left", "engine", "mode", "loaded", "load s", "writing tok/s", "free after load"))
for k, v in T.items(): print("%-5s %-8s %-24s %-8s %-14s %-22s %s" % (*k, "%d/%d" % (sum(x["loaded"] and not x.get("error") for x in v), len(v)), [x["load_s"] for x in v], [statistics.median(x["write"]) if x.get("write") else None for x in v], [x.get("after_load", {}).get("ram") for x in v]))
save(); print("RUN_A DONE")
