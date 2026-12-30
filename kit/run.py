# SPDX-License-Identifier: AGPL-3.0-only
"""run.py BIN MODEL_DIR SRC OUT MODEL.gguf NDEV CTX ROUNDS: one Radeon as NDEV devices (GGML_CUDA_DEVICES), arms P / F in turns; LIMITS.txt"""
import glob, hashlib, json, os, re, signal, statistics as st, subprocess as sp, sys, threading, time, urllib.request
B, MD, SRC, O, MODEL, ND, CTX, NR = sys.argv[1:9]; ND = int(ND); NR = int(NR); os.makedirs(O, exist_ok=True); T0 = time.time(); m0 = f"{MD}/{MODEL}"
def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def env(arm):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    e.update(LD_LIBRARY_PATH=B, GGML_CUDA_DEVICES=str(ND), GGML_ALLOC_PLANS_TRACE="1", GGML_CUDA_POOL_CROSS_FLUSH="1", LLAMA_GRAMMAR_INDEX="1", LLAMA_GRAMMAR_TILES="1")
    if arm == "F": e["GGML_ALLOC_PLANS_COPIES"] = "1"
    return e
MI = [d for d in glob.glob("/sys/class/drm/card*/device") if os.path.exists(d + "/mem_info_vram_used")]
class Mem:
    def __enter__(s): s.m = 0; s.b = s.now(); s.on = True; s.t = threading.Thread(target=s.r, daemon=True); s.t.start(); return s
    def now(s): return sum(int(open(d + "/mem_info_" + k).read()) for d in MI for k in ("vram_used", "gtt_used")) / 1048576
    def r(s):
        while s.on: s.m = max(s.m, s.now()); time.sleep(0.05)
    def __exit__(s, *a): s.on = False; s.t.join()
def plans(t): return dict(made=len(re.findall(r"plan made: ", t)), switched=[int(x) for x in re.findall(r"switched = (\d+)", t)], kept=[int(x) for x in re.findall(r"plans kept = (\d+)", t)], pipe=t.count("pipeline parallelism enabled"), devs=sorted(set(re.findall(r"((?:ROCm|CUDA|HIP)\d)(?= model buffer size)", t))), err=re.findall(r".*(?:HSA_STATUS|hipError|out of memory|failed to allocate|GPU Hang).*", t)[:3])
R = []
def rec(**k): R.append(k); open(O + "/results.jsonl", "a").write(json.dumps(k) + "\n"); print("RES", json.dumps({x: y for x, y in k.items() if x != "texts"}), flush=True)
def bench(arm, n):
    f = f"{O}/bench_{arm}{n}.log"; c = [B + "/llama-bench", "-m", m0, "-ngl", "99", "-fa", "1", "-r", "2", "-o", "jsonl", "-v", "-p", "0", "-n", "0", "-pg", "8192,1", "-pg", "512,128"]; v = {}
    with Mem() as m, open(f, "w") as e: q = sp.run(c, env=env(arm), stdout=sp.PIPE, stderr=e, text=True, timeout=1200)
    for l in q.stdout.splitlines():
        if l.startswith("{"): j = json.loads(l); v["%d+%d" % (j["n_prompt"], j["n_gen"])] = [round(x, 1) for x in j["samples_ts"]]
    t = open(f, errors="replace").read(); rec(what="bench", arm=arm, run=n, rc=q.returncode, ts=v, mem=round(m.m), base=round(m.b), plans=plans(t)); os.system(f"tail -c 300000 {f} | gzip > {f}.gz; rm {f}")
    if q.returncode or not v: say("BENCH FAILED", t[-2500:])
TXT = "\n".join(open(p, errors="replace").read() for p in sorted(glob.glob(SRC + "/src/llama-*.cpp"))); assert len(TXT) > 300000
TURNS = [("A", 26000, 64), ("A", 26000, 64), ("A", 26000, 64), ("A", 0, 256), ("A", 26000, 64), ("A", 3000, 128), ("B", 12000, 128), ("A", 3000, 64), ("B", 12000, 64), ("A", 0, 256)]
def post(d): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18432/v1/chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=900))
def server(arm, n):
    f = f"{O}/srv_{arm}{n}.log"; lf = open(f, "w"); t0 = time.time(); turns = []; texts = []; fail = ""
    c = [B + "/llama-server", "-m", m0, *("--parallel 1 --flash-attn on --no-context-shift -c %s --cache-ram %s --video-fps 1 --video-timestamp-interval 2000 -ngl -1 --fit off --metrics --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic --reasoning on" % (CTX, os.environ.get("CACHE_RAM", "14693"))).split(), "--chat-template-kwargs", '{"preserve_thinking": true}', "--mmproj", MD + "/mmproj-BF16.gguf", *os.environ.get("LOAD", "--load-mode none --lazy-mode off").split(), *"--port 18432 --host 127.0.0.1".split()]
    with Mem() as m:
        p = sp.Popen(c, env=env(arm), stdout=lf, stderr=sp.STDOUT)
        try:
            while True:
                if p.poll() is not None or time.time() - t0 > 900: raise RuntimeError("server did not start")
                try: urllib.request.urlopen("http://127.0.0.1:18432/health", timeout=2); break
                except Exception: time.sleep(1)
            say("server", arm, n, "up after %.0f s" % (time.time() - t0)); chats = {"A": [], "B": []}; at = {"A": 0, "B": 200000}
            for who, chars, gen in TURNS:
                msg = chats[who]; q = TXT[at[who]:at[who] + chars]; at[who] += chars; msg.append({"role": "user", "content": (q + "\n\n" if q else "") + ("Name the most important functions of this code and say what each of them does." if q else "Now explain the second one in more detail.")})
                lf.flush(); s0 = os.path.getsize(f); j = post(dict(messages=msg, max_tokens=gen, temperature=0, top_k=1, seed=1, cache_prompt=True)); time.sleep(0.2); o = j["choices"][0]["message"]; g = j["timings"]
                with open(f, errors="replace") as h: h.seek(s0); z = plans(h.read())
                msg.append({"role": "assistant", "content": o.get("content") or "", **({"reasoning_content": o["reasoning_content"]} if o.get("reasoning_content") else {})}); texts.append((o.get("reasoning_content") or "") + "|" + (o.get("content") or ""))
                turns.append(dict(chat=who, pn=g["prompt_n"], pps=round(g["prompt_per_second"], 1), gn=g["predicted_n"], gps=round(g["predicted_per_second"], 2), made=z["made"], sha=hashlib.sha1(texts[-1].encode()).hexdigest()[:10]))
        except Exception as x: fail = repr(x)[:300]; say("SERVER FAILED", fail, open(f, errors="replace").read()[-2500:])
        p.terminate()
        try: p.wait(60)
        except sp.TimeoutExpired: p.kill(); fail += " no end"
    lf.close(); t = open(f, errors="replace").read(); rec(what="server", arm=arm, run=n, fail=fail, turns=turns, mem=round(m.m), base=round(m.b), plans=plans(t), texts=texts); os.system(f"gzip -f {f}")
say("model", MODEL, "devices", ND, "context", CTX); bench("P", 0); R.clear(); say("the run above only warms up")
for n in range(1, NR + 1):
    for a in "PF": server(a, n)
for n in (1, 2):
    for a in "PF": bench(a, n)
med = st.median; ok = True; S = {a: [r for r in R if r["what"] == "server" and r["arm"] == a] for a in "PF"}; Q = {a: [r for r in R if r["what"] == "bench" and r["arm"] == a] for a in "PF"}
def chk(name, good, *a):
    global ok; ok = ok and bool(good); print("CHECK", "PASS" if good else "MISS", name, *a, flush=True)
chk("all requests answered", all(not r["fail"] and len(r["turns"]) == len(TURNS) for a in "PF" for r in S[a]) and all(r["rc"] == 0 and len(r["ts"]) == 2 for a in "PF" for r in Q[a]))
chk("no driver error", not any(r["plans"]["err"] for r in R), [r["plans"]["err"] for r in R if r["plans"]["err"]][:2])
chk("every device holds a part, pipeline on", all(len(r["plans"]["devs"]) == ND and r["plans"]["pipe"] for r in R), {(tuple(r["plans"]["devs"]), r["plans"]["pipe"]) for r in R})
try:
    for i, t in enumerate(TURNS):
        for k, w in (("pps", "prompt"), ("gps", "writing")):
            x = {a: [r["turns"][i][k] for r in S[a]] for a in "PF"}; q = med(x["F"]) / med(x["P"]); chk("turn %d %s %s %d tokens" % (i, t[0], w, S["P"][0]["turns"][i]["pn" if k == "pps" else "gn"]), q >= 0.98, "%.3fx" % q, x, "plans", {a: [r["turns"][i]["made"] for r in S[a]] for a in "PF"} if k == "pps" else "")
    chk("same words", len({tuple(t["sha"] for t in r["turns"]) for a in "PF" for r in S[a]}) == 1)
    chk("plans of the server", med([r["plans"]["made"] for r in S["F"]]) <= 0.5 * med([r["plans"]["made"] for r in S["P"]]), {a: [r["plans"]["made"] for r in S[a]] for a in "PF"})
    for k in Q["P"][0]["ts"]: x = {a: [v for r in Q[a] for v in r["ts"][k]] for a in "PF"}; q = med(x["F"]) / med(x["P"]); chk("bench " + k, q >= 0.98, "%.3fx" % q, x, "plans", {a: [r["plans"]["made"] for r in Q[a]] for a in "PF"})
    for n, D in (("server", S), ("bench", Q)): x = {a: [r["mem"] - r["base"] for r in D[a]] for a in "PF"}; chk("memory " + n, max(x["F"]) - max(x["P"]) <= 32, x)
except Exception as x: chk("table", False, repr(x))
print("VERDICT", "PASS" if ok else "NOT PASSED", "| %.0f min" % ((time.time() - T0) / 60), flush=True)
