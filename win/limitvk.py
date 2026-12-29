#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""limitvk.py WORKDIR [MODELDIR] : Qwen4-35B-A3B UD-Q4_K_XL, Vulkan, Strix Halo, Linux and Windows: LLAMA_QSA_ALLFIT_MAX_TOKENS=64 (limit) against the same launch without it (today), new start for every run, turned order.
Limits, written before the run: prompts and writing of the limit >= 0.98x of today, or inside the spread of today's own two starts. No reply lost."""
import concurrent.futures as cf, hashlib, json, lzma, os, re, statistics as st, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
W = os.path.abspath(sys.argv[1]); WIN = sys.platform == "win32"; M = sys.argv[2] if len(sys.argv) > 2 else W + "/m"; O = W + "/out"; PORT = 18188; [os.makedirs(x, exist_ok=True) for x in (O, M, W + "/slots", W + "/k")]; H = os.path.dirname(os.path.abspath(__file__))
TAG = "b13729-mix-2232914"; PK = ("app-%s-windows-x64-vulkan.zip" % TAG, "3914664b9c0fb5f75aa46f1a6a8cfc457a3b7f2b9f6dbadc48593a86601d8b13") if WIN else ("app-%s-linux-x64-vulkan.tar.gz" % TAG, "c4d3aa4d4edaa5baa5fe243d90aa2ae0f1388f6438d4ff8d32a3f68b2deb0a8e")
Q = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/b068eeccbecff93347583944ec4d42bca763b8ce/"; F = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"), ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"), ("mmproj-F16.gguf", None)]
def say(*a): x = " ".join(map(str, a)); print(x, flush=True); open(O + "/run.log", "a", encoding="utf-8").write(x + "\n")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def get(u, p, want):
    if os.path.exists(p + ".ok") or os.path.exists(p) and (not want or sha(p) == want): open(p + ".ok", "w").write("ok"); return
    for i in range(6):
        if subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "5", "-o", p + ".part", u]).returncode == 0: break
        time.sleep(15)
    if want and sha(p + ".part") != want: os.remove(p + ".part"); raise SystemExit("STOP: checksum of " + p)
    os.replace(p + ".part", p); open(p + ".ok", "w").write("ok")
get("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, PK[0]), W + "/" + PK[0], PK[1]); os.makedirs(W + "/p", exist_ok=True); (zipfile.ZipFile(W + "/" + PK[0]).extractall(W + "/p") if WIN else tarfile.open(W + "/" + PK[0]).extractall(W + "/p", filter="tar"))
EXE = next(os.path.join(d, f) for d, _, fs in os.walk(W + "/p") for f in fs if f == "llama-server" + (".exe" if WIN else "")); L = os.path.dirname(EXE)
with cf.ThreadPoolExecutor(3) as ex: list(ex.map(lambda x: get(Q + x[0], M + "/" + os.path.basename(x[0]), x[1]), F))
say("files ready", round(time.monotonic()), "|", TAG, "| gguf", [os.path.getsize(M + "/" + os.path.basename(f)) for f, _ in F])
ARGV = ["-m", M + "/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "1048576", "--ubatch-size", "1024", "--cache-ram", "0", "-ngl", "-1", "--fit", "off", "--metrics", "--slot-save-path", W + "/slots", "--kv-unified", "--jinja", "--verbosity", "4", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-sampling", "probabilistic", "--reasoning", "on", "--mmproj", M + "/mmproj-F16.gguf", "--ctx-checkpoints", "6", "--device", "Vulkan0"]
ENV = {"GGML_VK_KERNEL_CACHE_DIR": W + "/k", "LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1"}
def post(p, b, t=1800): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, p), json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
def comp(ids, n, slot, keep=False): return post("completion", dict(prompt=ids, n_predict=n, temperature=0, top_k=1, seed=1, cache_prompt=keep, id_slot=slot, ignore_eos=True, return_tokens=True))
TOP = ["a lighthouse", "a clock maker", "the tides", "bread", "a night train", "a bee keeper", "volcanoes", "paper", "a ferry", "wool", "an orchard", "salt"]
def chat(t, k): return post("v1/chat/completions", dict(messages=[dict(role="user", content="Write a text of 400 words about %s." % t)], max_tokens=k, temperature=0, seed=1))["timings"]["predicted_per_second"]
def many(fs):
    with cf.ThreadPoolExecutor(len(fs)) as ex: return [f.result() for f in [ex.submit(f) for f in fs]]
text = lzma.open(H + "/wiki.txt.xz").read().decode("utf-8"); R = []
def start(arm, i):
    log = O + "/srv_%s_%d.log" % (arm, i); e = {k: v for k, v in os.environ.items() if not re.match(r"(LLAMA_|GGML_)", k)}; e.update(ENV); arm == "limit" and e.update(LLAMA_QSA_ALLFIT_MAX_TOKENS="64"); e["PATH" if WIN else "LD_LIBRARY_PATH"] = L + (os.pathsep + e["PATH"] if WIN else "")
    r = {"arm": arm, "i": i}; t0 = time.time(); f = open(log, "w"); s = subprocess.Popen([EXE] + ARGV + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=f, stderr=f, env=e)
    try:
        while True:
            if s.poll() is not None or time.time() - t0 > 900: say("STOP: server", s.returncode, open(log, errors="replace").read()[-1200:]); return
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2); break
            except Exception: time.sleep(.5)
        r["load"] = round(time.time() - t0, 1); T = post("tokenize", {"content": text})["tokens"]; pp = lambda j: round(j["timings"]["prompt_per_second"], 1); wr = lambda j: round(j["timings"]["predicted_per_second"], 1)
        def beside(H_):
            res = {}; j = comp(H_, 1, 0, True); res["fill"] = pp(j)
            with cf.ThreadPoolExecutor(1) as ex:
                lg = ex.submit(lambda: comp(H_ + T[70000:70200], 2500, 0, True)); time.sleep(3); res["new"] = [pp(comp(T[30000 + 9000 * k:38000 + 9000 * k], 60, 1)) for k in range(3)]; g = lg.result(); res["long_writes"] = wr(g)
            return res
        r["beside30"] = beside(T[:30000]); r["alone8k"] = [pp(comp(T[60000 + 9000 * k:68000 + 9000 * k], 60, 2)) for k in range(3)]
        r["write1"] = [round(chat(t, 300), 1) for t in TOP[:4]]
        for k in (2, 4):
            r["write%d" % k] = [round(sum(many([lambda t=t: chat(t, 300) for t in TOP[a:a + k]])), 1) for a in (0, 4, 8)]
            t1 = time.time(); many([lambda x=x: comp(T[2000 + 8500 * x:10000 + 8500 * x], 1, x) for x in range(k)]); r["prompts%d" % k] = round(8000 * k / (time.time() - t1), 1)
        r["beside90"] = beside(T[45000:98000] + T[500:37500]); R.append(r)
    except Exception as x: r["LOST"] = repr(x)[:300]; R.append(r)
    finally: s.terminate(); s.wait(); f.close(); time.sleep(5); say("START", json.dumps(r))
for i, a in enumerate(sys.argv[3].split(",") if len(sys.argv) > 3 else ("today", "limit", "limit", "today")): start(a, i)
flat = lambda r: {"fill 30K": r["beside30"]["fill"], "new 8K beside 30K": st.mean(r["beside30"]["new"]), "long chat writes": r["beside30"]["long_writes"], "8K alone": st.mean(r["alone8k"]), "writing, 1 chat": st.mean(r["write1"]), "writing, 2 chats": st.mean(r["write2"]), "writing, 4 chats": st.mean(r["write4"]), "two 8K": r["prompts2"], "four 8K": r["prompts4"], "fill 90K": r["beside90"]["fill"], "new 8K beside 90K": st.mean(r["beside90"]["new"]), "long chat of 90K writes": r["beside90"]["long_writes"]}
G = {a: [flat(r) for r in R if r["arm"] == a and "LOST" not in r] for a in ("today", "limit")}; bad = [r for r in R if "LOST" in r]
if len(G["today"]) < 2 or len(G["limit"]) < 2: say("VERDICT VOID, starts:", {a: len(x) for a, x in G.items()}, bad); sys.exit(1)
miss = []; [os.remove(W + "/" + PK[0])] 
for k in G["today"][0]:
    t, l = [x[k] for x in G["today"]], [x[k] for x in G["limit"]]; q = st.mean(l) / st.mean(t); sp = max(t) / min(t) - 1; ok = q >= .98 or q >= 1 - sp; ok or miss.append(k); say("| %-24s | today %s | limit %s | %.3fx | spread of today %.1f%% |" % (k, [round(x, 1) for x in t], [round(x, 1) for x in l], q, sp * 100))
say("VERDICT", "WIN32" if WIN else "LINUX", "PASS" if not miss and not bad else "MISS %s %s" % (miss, bad))
