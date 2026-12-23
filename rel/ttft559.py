#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ttft559.py WORK: first token of short prompts, two published llama.cpp packages, Qwen3.5-9B on gfx1151. Which part got slower: the card, the state copy of a checkpoint, or the host?
Arms: O / N = old / new package as Studio starts them; ck0 = no context checkpoints; NoH / OnH = the ROCm library of the other package; nf = GGML_CUDA_DISABLE_FUSION=1. Every round starts every arm once, order turned by one."""
import concurrent.futures as cf, glob, gzip, http.client, json, os, random, re, shutil, signal, socket, statistics as st, subprocess, sys, time, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas(); ROUNDS = int(os.environ.get("ROUNDS", "6"))
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; TAG = {"O": "b13559-mix-79559e3", "N": "b13656-mix-d67e382"}
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
jobs = []
for k, t in TAG.items():
    s = json.load(urllib.request.urlopen(REL % t + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % t; jobs.append((REL % t + n, W + "/dl/" + n, s[n]["sha256"]))
with cf.ThreadPoolExecutor(4) as ex: [xe.log(f.result()) for f in [ex.submit(xe.fetch, *j) for j in jobs + xe.model_jobs(W, ["q59"], False)[0]]]
B = {k: xe.unpack(jobs[i][1], W + "/bins/" + k) for i, k in enumerate(TAG)}
for n, base, lib in (("NoH", "N", "O"), ("OnH", "O", "N")):
    d = W + "/bins/" + n; shutil.copytree(B[base], d, symlinks=True)
    for f in glob.glob(d + "/libggml-hip*"): os.unlink(f)
    for f in glob.glob(B[lib] + "/libggml-hip*"): shutil.copy2(f, d, follow_symlinks=False)
    B[n] = d
M = W + "/m/q59/" + os.path.basename(xe.MODELS["q59"][0][2])
ARGV = "--parallel 4 --flash-attn on --no-context-shift -c 262144 --cache-ram 14624 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-default --reasoning off --load-mode none --threads 16".split()
NF = {"GGML_CUDA_DISABLE_FUSION": "1"}
ARMS = [("O", "O", 31, {}), ("N", "N", 31, {}), ("O_ck0", "O", 0, {}), ("N_ck0", "N", 0, {}), ("NoH", "NoH", 31, {}), ("OnH", "OnH", 31, {}), ("O_nf", "O", 31, NF), ("N_nf", "N", 31, NF), ("O2", "O", 31, {}), ("N2", "N", 31, {})]
SH = [(24, 10), (46, 10), (100, 10), (500, 5), (2000, 3), (8190, 1)]
def http_(port, path, body=None, t=900):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=t); c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"}); b = c.getresponse().read(); c.close(); return b
def start(d, ck, env, log, pre=()):
    k = socket.socket(); k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]; k.close(); f = open(log, "w")
    p = subprocess.Popen([*pre, d + "/llama-server", "-m", M, *ARGV, "--ctx-checkpoints", str(ck), "--host", "127.0.0.1", "--port", str(port)], stdout=f, stderr=subprocess.STDOUT, env=dict(xe.env_for(d), CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0", **env), start_new_session=True); t = time.time()
    while time.time() - t < 400:
        if p.poll() is not None: raise RuntimeError("server ended rc %s" % p.returncode)
        try:
            if json.loads(http_(port, "/health", None, 3)).get("status") == "ok": return p, port
        except Exception: pass
        time.sleep(0.25)
    raise RuntimeError("no server")
def stop(p, sig=signal.SIGTERM, t=60):
    try: os.killpg(p.pid, sig); p.wait(t)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
        p.wait()
def ids(rng, n): return [rng.randrange(1000, 90000) for _ in range(n)]
def ask(port, x, n=1): return json.loads(http_(port, "/completion", {"prompt": x, "n_predict": n, "temperature": 0, "ignore_eos": True, "cache_prompt": False}))["timings"]
R = {}; bad = {}
for r in range(ROUNDS):
    for i in range(len(ARMS)):
        name, b, ck, env = ARMS[(i + r) % len(ARMS)] if r % 2 == 0 else ARMS[(-1 - i - r) % len(ARMS)]
        if name in bad: continue
        try:
            p, port = start(B[b], ck, env, O + "/srv_%s_r%d.log" % (name, r)); rng = random.Random(1000 + r); ask(port, ids(rng, 35), 8); ask(port, ids(rng, 600), 8)
            for n, k in SH:
                for _ in range(k): R.setdefault((name, n), []).append(ask(port, ids(rng, n))["prompt_ms"])
            R.setdefault((name, "dec"), []).append(ask(port, ids(rng, 40), 128)["predicted_per_token_ms"]); stop(p)
        except Exception as e:
            bad[name] = repr(e)[:300]; say("ARM", name, "FAILED", bad[name], open(O + "/srv_%s_r%d.log" % (name, r), errors="replace").read()[-600:])
            try: stop(p)
            except Exception: pass
    say("round", r, "done"); json.dump([[*k, v] for k, v in R.items()], open(O + "/rows.json", "w"))
for n in [x[0] for x in SH] + ["dec"]:
    say("n = %s, median ms (quartiles)" % n, " | ".join("%s %.2f (%.2f %.2f)" % (a[0], st.median(v), *(lambda q: (q[0], q[2]))(st.quantiles(v, n=4))) for a in ARMS for v in [R.get((a[0], n), [])] if len(v) > 1))
roc = shutil.which("rocprofv3") or next(iter(sorted(glob.glob("/opt/rocm*/bin/rocprofv3"))), None); say("rocprofv3", roc)
if roc:
    for name in ("O", "N"):
        for k in range(2):
            D = O + "/tr_" + name; shutil.rmtree(D, ignore_errors=True); env = {} if k == 0 else {"LD_LIBRARY_PATH": "/opt/rocm/lib:/opt/rocm/lib/llvm/lib:" + B[name]}
            try:
                p, port = start(B[name], 31, env, O + "/srv_tr_%s.log" % name, [roc, "--kernel-trace", "--memory-copy-trace", "-d", D, "-o", "%pid%_run", "--output-format", "csv", "--"]); rng = random.Random(7); ask(port, ids(rng, 35), 8); mk = []
                for n in (24, 24, 24, 100, 100, 100, 500, 500): x = ids(rng, n); a = time.monotonic_ns(); t = ask(port, x); mk.append((n, a, time.monotonic_ns(), t["prompt_ms"])); time.sleep(0.2)
                json.dump(mk, open(O + "/marks_%s.json" % name, "w")); stop(p, signal.SIGINT, 300)
            except Exception as e: say("trace", name, repr(e)[:300])
            f = [x for x in glob.glob(D + "/**/*.csv", recursive=True) if os.path.getsize(x) > 1000]; say("trace", name, [(os.path.basename(x), os.path.getsize(x)) for x in f])
            if any("kernel_trace" in x for x in f):
                for x in f: gzip.open(x + ".gz", "wb").write(open(x, "rb").read()); os.unlink(x)
                break
say("DONE")
