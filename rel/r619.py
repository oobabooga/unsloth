#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r619.py WORK: Q4_K / Q5_K prompt kernels on gfx1151 without the row check in the loops over the scales.
Published llama.cpp package b13656-mix-d67e382. libs.tar.xz = libggml-hip.so for gfx1151 built from the published source of that release (Ubuntu 24.04, ROCm nightly of the release, Release):
base = unchanged, all = all.patch (no check at any tile width), tiles = tiles.patch (check only at 128 columns); plus test-backend-ops and mmqb.cpp of the same build.
Steps: kernel times by number of columns, matrices at the end of a buffer, MUL_MAT / MUL_MAT_ID against the CPU, first token of short and long prompts."""
import concurrent.futures as cf, http.client, json, os, random, re, shutil, signal, socket, statistics as st, subprocess, sys, time, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas(); H = os.path.dirname(os.path.abspath(__file__))
T = "b13656-mix-d67e382"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
s = json.load(urllib.request.urlopen(REL + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % T
with cf.ThreadPoolExecutor(4) as ex: [xe.log(f.result()) for f in [ex.submit(xe.fetch, *j) for j in [(REL + n, W + "/dl/" + n, s[n]["sha256"])] + xe.model_jobs(W, ["q59"], False)[0]]]
P = xe.unpack(W + "/dl/" + n, W + "/bins/pub"); L = W + "/libs"; os.makedirs(L, exist_ok=True); B = {}
subprocess.run("xz -dc --memlimit=2GiB %s/libs.tar.xz | tar xf - -C %s && cd %s && sha256sum -c SHA" % (H, L, L), shell=True, check=True)
for k in ("base", "all", "tiles"):
    d = W + "/bins/" + k; shutil.copytree(P, d, symlinks=True)
    for a, b in (("hip_%s.so" % k, "libggml-hip.so"), ("test-backend-ops", "test-backend-ops"), ("mmqb", "mmqb")):
        if os.path.lexists(d + "/" + b): os.unlink(d + "/" + b)
        shutil.copy2(L + "/" + a, d + "/" + b)
    B[k] = d
E = {k: dict(xe.env_for(d), CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0") for k, d in B.items()}
o = subprocess.run("ldd libggml-hip.so | grep 'not found'; ./llama-server --list-devices 2>&1 | tail -4", shell=True, cwd=B["base"], env=E["base"], capture_output=True, text=True).stdout; say("devices", o.replace("\n", " | "))
if "ROCm0" not in o: say("NO CARD IN USE"); sys.exit(3)
M = W + "/m/q59/" + os.path.basename(xe.MODELS["q59"][0][2]); K = {}; COLS = "8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,192,256,384,512"
for r in range(2):
    for k in (("base", "all", "tiles", "tiles", "all", "base") if r == 0 else ("all", "base", "tiles", "tiles", "base", "all")):
        o = subprocess.run(["./mmqb", "ROCm0", "speed"], cwd=B[k], env=dict(E[k], COLS=COLS), capture_output=True, text=True, timeout=1500).stdout
        for m in re.finditer(r"MMQ (\S+)\s+(\d+)\s+(\d+) cols\s+(\d+)\s+([\d.]+) us", o): K.setdefault((m[1], int(m[2]), int(m[3]), int(m[4])), {}).setdefault(k, []).append(float(m[5]))
    json.dump([[*a, b] for a, b in K.items()], open(O + "/kernels.json", "w")); say("kernel round", r, "done", len(K), "cells")
for a, b in sorted(K.items()):
    q = {k: st.median(v) for k, v in b.items()}; v = b["base"]
    say("KERNEL %-5s %5d x %5d cols %3d | base %.1f us (%.1f to %.1f) | all %.1f = %.3fx | tiles %.1f = %.3fx" % (*a, q["base"], min(v), max(v), q["all"], q["base"] / q["all"], q["tiles"], q["base"] / q["tiles"]))
for k in ("all", "tiles"):
    o = subprocess.run(["./mmqb", "ROCm0", "end"], cwd=B[k], env=E[k], capture_output=True, text=True, timeout=1500); say("END OF BUFFER", k, "rc", o.returncode, o.stdout.strip().splitlines()[-1:])
F = {}
for op in ("MUL_MAT", "MUL_MAT_ID"):
    for k in ("base", "tiles", "all"):
        try: o = subprocess.run(["./test-backend-ops", "test", "-b", "ROCm0", "-o", op], cwd=B[k], env=E[k], capture_output=True, text=True, timeout=1500); t, rc = o.stdout + o.stderr, o.returncode
        except subprocess.TimeoutExpired: t, rc = "", "timeout"
        t = re.sub(r"\x1b\[[0-9;]*m", "", t); open(O + "/ops_%s_%s.log" % (op, k), "w").write(t); F[op, k] = {l.strip() for l in t.splitlines() if l.rstrip().endswith("FAIL") and "(" in l}
        new = sorted(re.sub(r"^\[.*?\]\s*", "", x) for x in F[op, k] - F[op, "base"]); say("OPS", op, k, "rc", rc, "|", next((l.strip() for l in t.splitlines() if "tests passed" in l), "NO SUMMARY LINE"), "| FAIL", len(F[op, k]), "new against base", len(new), new[:2])
ARGV = "--parallel 4 --flash-attn on --no-context-shift -c 262144 --cache-ram 14624 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-default --reasoning off --load-mode none --threads 16".split()
ARMS = [("base", "base", 31), ("tiles", "tiles", 31), ("all", "all", 31), ("base2", "base", 31)]; SH = [(24, 10), (46, 10), (100, 10), (500, 4), (2000, 3), (8192, 2)]; ROUNDS = 6
def http_(port, path, body=None, t=900):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=t); c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"}); b = c.getresponse().read(); c.close(); return b
def start(d, ck, log, env={}):
    k = socket.socket(); k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]; k.close()
    p = subprocess.Popen([d + "/llama-server", "-m", M, *ARGV, "--ctx-checkpoints", str(ck), "--host", "127.0.0.1", "--port", str(port)], stdout=open(log, "w"), stderr=subprocess.STDOUT, env=dict(xe.env_for(d), CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0", **env), start_new_session=True); t = time.time()
    while time.time() - t < 400:
        if p.poll() is not None: raise RuntimeError("server ended rc %s" % p.returncode)
        try:
            if json.loads(http_(port, "/health", None, 3)).get("status") == "ok": return p, port
        except Exception: pass
        time.sleep(0.25)
    raise RuntimeError("no server")
def stop(p):
    try: os.killpg(p.pid, signal.SIGTERM); p.wait(60)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
        p.wait()
ids = lambda g, n: [g.randrange(1000, 90000) for _ in range(n)]
def ask(port, x, n=1): return json.loads(http_(port, "/completion", {"prompt": x, "n_predict": n, "temperature": 0, "ignore_eos": True, "cache_prompt": False, "return_tokens": True}))
R, X = {}, {}
for r in range(ROUNDS):
    for i in range(len(ARMS)):
        name, b, ck = ARMS[(i + r) % len(ARMS)] if r % 2 == 0 else ARMS[(-1 - i - r) % len(ARMS)]; log = O + "/srv_%s_r%d.log" % (name, r); p = None
        try:
            p, port = start(B[b], ck, log); g = random.Random(1000 + r); ask(port, ids(g, 35), 8); ask(port, ids(g, 600), 8)
            for n, k in SH:
                for _ in range(k): z = ask(port, ids(g, n), 4); R.setdefault((name, n), []).append(z["timings"]["prompt_ms"]); X.setdefault(name, []).append(z["tokens"])
            stop(p)
            if r: os.unlink(log)
        except Exception as e:
            say("ARM", name, r, "FAILED", repr(e)[:300], open(log, errors="replace").read()[-600:])
            if p: stop(p)
    say("round", r, "done"); json.dump([[*k, v] for k, v in R.items()], open(O + "/rows.json", "w"))
for n, k in SH: say("n = %4d, median ms (quartiles)" % n, " | ".join("%s %.2f (%.2f %.2f)" % (a[0], st.median(v), *(lambda q: (q[0], q[2]))(st.quantiles(v, n=4))) for a in ARMS for v in [R.get((a[0], n), [])] if len(v) > 1))
say("same tokens as base:", {k: v == X["base"] for k, v in X.items()}); say("DONE")
