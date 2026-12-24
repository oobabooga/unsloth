#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ck618.py WORK: first token of short prompts on gfx1151 with and without change.patch (server: get the memory of a context checkpoint before waiting for the device).
Published llama.cpp package b13656-mix-d67e382; before.so / after.so are libllama-server-impl.so built from the published source of that release without and with change.patch (Ubuntu 22.04, g++ 11, Release).
Arms: B, A, ck0 (no checkpoints), B2, A2 = repeats, pub = the published library. At the end one start of B and A with LLAMA_STATE_TRACE_MS=0: what each checkpoint waits for."""
import concurrent.futures as cf, glob, http.client, json, lzma, os, random, re, shutil, signal, socket, statistics as st, subprocess, sys, time, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas(); MK = os.environ.get("MODEL618", "q59"); ROUNDS = int(os.environ.get("ROUNDS", "8")); H = os.path.dirname(os.path.abspath(__file__))
T = "b13656-mix-d67e382"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
s = json.load(urllib.request.urlopen(REL + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % T
with cf.ThreadPoolExecutor(4) as ex: [xe.log(f.result()) for f in [ex.submit(xe.fetch, *j) for j in [(REL + n, W + "/dl/" + n, s[n]["sha256"])] + xe.model_jobs(W, [MK], False)[0]]]
P = xe.unpack(W + "/dl/" + n, W + "/bins/pub"); B = {"pub": P}
for k in ("before", "after"):
    d = W + "/bins/" + k; shutil.copytree(P, d, symlinks=True); f = d + "/libllama-server-impl.so"; assert os.path.exists(f); os.unlink(f); open(f, "wb").write(lzma.open(H + "/%s.so.xz" % k).read()); os.chmod(f, 0o755); B[k] = d
M = W + "/m/%s/" % MK + os.path.basename(xe.MODELS[MK][0][2])
ARGV = "--parallel 4 --flash-attn on --no-context-shift -c 262144 --cache-ram 14624 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-default --reasoning off --load-mode none --threads 16".split()
ARMS = [("B", "before", 31), ("A", "after", 31), ("ck0", "before", 0), ("B2", "before", 31), ("A2", "after", 31), ("pub", "pub", 31)]; SH = [tuple(map(int, x.split(":"))) for x in os.environ.get("SHAPES618", "24:10,46:10,100:10,500:4").split(",")]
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
        name, b, ck = ARMS[(i + r) % len(ARMS)] if r % 2 == 0 else ARMS[(-1 - i - r) % len(ARMS)]; log = O + "/srv_%s_r%d.log" % (name, r)
        try:
            p, port = start(B[b], ck, log); g = random.Random(1000 + r); ask(port, ids(g, 35), 8); ask(port, ids(g, 600), 8)
            for n, k in SH:
                for _ in range(k): z = ask(port, ids(g, n), 4); R.setdefault((name, n), []).append(z["timings"]["prompt_ms"]); X.setdefault(name, []).append(z["tokens"])
            stop(p)
            if r: os.unlink(log)
        except Exception as e: say("ARM", name, r, "FAILED", repr(e)[:300], open(log, errors="replace").read()[-600:]); stop(p)
    say("round", r, "done"); json.dump([[*k, v] for k, v in R.items()], open(O + "/rows.json", "w"))
for n, k in SH: say("n = %4d, median ms (quartiles)" % n, " | ".join("%s %.2f (%.2f %.2f)" % (a[0], st.median(v), *(lambda q: (q[0], q[2]))(st.quantiles(v, n=4))) for a in ARMS for v in [R.get((a[0], n), [])] if len(v) > 1))
say("same tokens as B:", {k: v == X["B"] for k, v in X.items()})
for q in ("enabled", "defrag"): say("huge pages", q, open("/sys/kernel/mm/transparent_hugepage/" + q).read().strip())
for name in ("before", "after"):
    log = O + "/srv_trace_%s.log" % name; p, port = start(B[name], 31, log, {"LLAMA_STATE_TRACE_MS": "0"}); g = random.Random(5); ask(port, ids(g, 35), 8)
    for _ in range(int(os.environ.get("NTRACE", "20"))): ask(port, ids(g, SH[-1][0] if MK != "q59" else 24))
    stop(p); L = [l.split("slow state copy", 1)[1][:260] for l in open(log, errors="replace") if "slow state copy (checkpoint" in l]
    for l in L[1:4] + L[-4:]: say(name, l.strip())
say("DONE")
