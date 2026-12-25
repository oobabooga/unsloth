#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ttft559b.py WORK: first token and 8K prompts, three published llama.cpp packages, Qwen3.5-9B on gfx1151, every package twice per round (A = b13559-mix-79559e3, L = b13656-mix-4a00bd3, N = b13683-mix-ca6b126).
Rule, fixed before the run: per size the median of both arms of a package. "Later" = more than 1% above the other package AND more than twice the gap between the two arms of one package; a first token more than 5% later than L or A = report at once."""
import concurrent.futures as cf, glob, gzip, http.client, json, os, random, re, shutil, signal, socket, statistics as st, subprocess, sys, time, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas(); ROUNDS = int(os.environ.get("ROUNDS", "6"))
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; TAG = {"A": "b13559-mix-79559e3", "L": "b13656-mix-4a00bd3", "N": "b13683-mix-ca6b126"}
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
jobs = []
for k, t in TAG.items():
    s = json.load(urllib.request.urlopen(REL % t + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % t; jobs.append((REL % t + n, W + "/dl/" + n, s[n]["sha256"]))
with cf.ThreadPoolExecutor(4) as ex: [xe.log(f.result()) for f in [ex.submit(xe.fetch, *j) for j in jobs + xe.model_jobs(W, ["q59"], False)[0]]]
B = {k: xe.unpack(jobs[i][1], W + "/bins/" + k) for i, k in enumerate(TAG)}
M = W + "/m/q59/" + os.path.basename(xe.MODELS["q59"][0][2])
ARGV = "--parallel 4 --flash-attn on --no-context-shift -c 262144 --cache-ram 14624 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-default --reasoning off --load-mode none --threads 16".split()
NF = {"GGML_CUDA_DISABLE_FUSION": "1"}
ARMS = [("A", "A", 31, {}), ("L", "L", 31, {}), ("N", "N", 31, {}), ("A2", "A", 31, {}), ("L2", "L", 31, {}), ("N2", "N", 31, {})]
SH = [(24, 10), (46, 10), (100, 10), (500, 5), (2000, 3), (8190, 2)]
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
for n in [x[0] for x in SH] + ["dec"]:
    m = {k: st.median(R.get((k, n), []) + R.get((k + "2", n), [])) for k in "ALN"}; g = {k: abs(st.median(R[k, n]) / st.median(R[k + "2", n]) - 1) for k in "ALN"}; z = max(g.values())
    say("RESULT n = %s: A %.2f L %.2f N %.2f ms | N against L %+.2f%% | N against A %+.2f%% | same package twice up to %.2f%% | %s" % (n, m["A"], m["L"], m["N"], 100 * (m["N"] / m["L"] - 1), 100 * (m["N"] / m["A"] - 1), 100 * z, ", ".join("later than " + o for o in "LA" if m["N"] / m[o] - 1 > max(0.01, 2 * z)) or "not later"))
say("DONE", "failed arms:", bad)
