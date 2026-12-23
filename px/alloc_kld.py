#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""alloc_kld.py '{"flavor": "rocm-gfx1151"}' : what does the allocator fix (one commit) change on real models? Published package b13559-mix-79559e3; only
libggml-base is rebuilt from its published source, without the patch (base, base2) and with it (fix). pkg = the package as it is.
Both rebuilt libraries print a line when the allocator plans again (REPLAN); the fixed one also when its new check asks for it (LAYOUT).
Rule, written before the run. PASS needs all of:
 0 test-alloc on the same libraries: stops with base, passes with fix, and the new check fires (else the counters prove nothing: VOID);
 1 pkg, base and base2 give the same logit files (else the rebuild or the card is not deterministic: VOID);
 2 fix gives the same logit files as base on Qwen3.5-4B and Gemma-4-E4B. If not, LAYOUT must have fired there: then the fault is real on that model;
 3 llama-bench: fix not slower than base by more than max(1%, base against base2), step 512 and step 16, prompts and writing;
 4 a chat text -> picture -> text, 4 times: replies and log probabilities equal to base, or LAYOUT fired in that request; time of each turn not more than
   max(2%, base against base2) above base."""
import base64, glob, hashlib, json, math, os, re, shutil, statistics as st, struct, subprocess, sys, tarfile, time, urllib.request as U, zipfile, zlib
C = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; HERE = os.path.dirname(os.path.abspath(__file__)); T0 = time.time(); TAG = "b13559-mix-79559e3"; FL = C.get("flavor", "cuda12-older")
def log(*a): print("[%6.0f]" % (time.time() - T0), *a, flush=True)
T = os.environ.get("PX_TMP", "/tmp/alloc233"); os.makedirs(T, exist_ok=True); T = os.path.realpath(T); OUT = dict(cfg=C, tag=TAG); LD = os.path.abspath("logs_alloc"); os.makedirs(LD, exist_ok=True)
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def save(): json.dump(OUT, open("result_alloc.json", "w"), indent=1)
def stop(m): log("VOID", m); OUT["void"] = m; save(); print("ALLOC DONE", flush=True); sys.exit(4)
find = lambda n: os.path.abspath(next(iter(glob.glob(HERE + "/**/" + n, recursive=True) + glob.glob("./**/" + n, recursive=True))))
def sh(c, env=None, t=3600, must=True):
    p = subprocess.run(c if isinstance(c, list) else ["bash", "-o", "pipefail", "-c", c], capture_output=True, text=True, errors="replace", timeout=t, env=dict(os.environ, **(env or {})))
    if p.returncode and must: print((p.stdout + p.stderr)[-3000:], flush=True); stop("command %s" % str(c)[:200])
    return p.returncode, p.stdout, p.stderr
def get(u, d, sha=None):
    for k in range(6):
        try:
            h = hashlib.sha256()
            with U.urlopen(U.Request(u, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(d, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""): o.write(b); h.update(b)
            if sha in (None, h.hexdigest()): log("fetched", os.path.basename(d)); return d
            log("sha", d, h.hexdigest())
        except Exception as e: log("retry", repr(e)[:150]); time.sleep(8)
    stop("download " + u)
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
get(REL + "app-%s-linux-x64-%s.tar.gz" % (TAG, FL), T + "/app.tgz"); os.makedirs(T + "/app", exist_ok=True); tarfile.open(T + "/app.tgz").extractall(T + "/app", filter="data"); os.remove(T + "/app.tgz"); APP = os.path.dirname(glob.glob(T + "/app/**/llama-server", recursive=True)[0])
get(REL + "llama.cpp-source-%s.tar.gz" % TAG, T + "/src.tgz", "6800cdf702e20f750820c6efc9139dcbd7baa1f7207671100162f43aa5646005"); os.makedirs(T + "/src", exist_ok=True); sh("tar xzf %s/src.tgz -C %s/src --strip-components=1" % (T, T))
CU = []
if FL.startswith("cuda12"):
    sh([sys.executable, "-m", "pip", "install", "-q", "--target", T + "/cu12", "--no-deps", "nvidia-cuda-runtime-cu12==12.8.90", "nvidia-cublas-cu12==12.8.4.1"]); CU = sorted({os.path.dirname(p) for p in glob.glob(T + "/cu12/nvidia/**/*.so*", recursive=True)})
os.environ["PATH"] = os.path.dirname(sys.executable) + ":" + os.environ["PATH"]
if not (shutil.which("cmake") and shutil.which("ninja")): sh([sys.executable, "-m", "pip", "install", "-q", "cmake", "ninja"], must=False)
if not (shutil.which("cmake") and shutil.which("ninja")): sh("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (T, T)); os.environ["PATH"] = T + "/vb/bin:" + os.environ["PATH"]
F = T + "/src/ggml/src/ggml-alloc.c"
def edit(a, b): s = open(F).read(); (s.count(a) == 1) or stop("source line " + a[:60]); open(F, "w").write(s.replace(a, b))
edit("    if (ggml_gallocr_needs_realloc(galloc, graph)) {\n", '    if (ggml_gallocr_needs_realloc(galloc, graph)) {\n        fprintf(stderr, "R233_REPLAN %d nodes\\n", graph->n_nodes);\n')
sh("cmake -G Ninja -S {0}/src -B {0}/b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_WERROR=OFF".format(T))
REAL = os.path.basename(os.path.realpath(APP + "/libggml-base.so.1")); BIN = {"pkg": APP}
for n in ("base", "base2", "fix"):
    if n == "fix":
        sh("cd %s/src && patch -p1 -F3 < %s" % (T, find("pub_alloc1.patch")))
        edit("            if (src == NULL || !ggml_are_same_layout(node, src) || (ggml_impl_is_view(src) && src->view_offs != 0)) {\n", '            if (src == NULL || !ggml_are_same_layout(node, src) || (ggml_impl_is_view(src) && src->view_offs != 0)) {\n                fprintf(stderr, "R233_LAYOUT %s src %d\\n", node->name, node_alloc->inplace_src);\n')
    sh("ninja -C %s/b ggml-base" % T); lib = os.path.realpath(glob.glob(T + "/b/**/libggml-base.so", recursive=True)[0]); d = BIN[n] = "%s/arm_%s" % (T, n); sh("rm -rf %s && cp -al %s %s && rm %s/%s && cp %s %s/%s" % (d, APP, d, d, REAL, lib, d, REAL))
marks = {n: [open(d + "/" + REAL, "rb").read().count(m) for m in (b"R233_REPLAN", b"R233_LAYOUT")] for n, d in BIN.items()}; log("marks", marks)
if marks != {"pkg": [0, 0], "base": [1, 0], "base2": [1, 0], "fix": [1, 1]}: stop("libraries " + str(marks))
# positive control: the allocator test, linked to each arm's own library, must stop on base and pass with the fix, and the new check must fire in it
sh("cd %s/src && patch -p1 -F3 < %s" % (T, find("pub_alloc_tests.patch"))); d = BIN["fix"]
sh("g++ -std=c++17 -O1 -I{0}/include -I{0}/ggml/include -I{0}/ggml/src -I{0}/src {0}/tests/test-alloc.cpp -o {1}/test-alloc {2}/libggml-base.so.1 {2}/libggml.so.1 -Wl,--allow-shlib-undefined".format(T + "/src", T, d))
OUT["control"] = {}
for n in ("base", "fix"): rc, o, e = sh([T + "/test-alloc"], {"LD_LIBRARY_PATH": ":".join([BIN[n]] + CU)}, 600, False); OUT["control"][n] = [rc, (o + e).count("R233_REPLAN"), (o + e).count("R233_LAYOUT")] + re.findall(r".*GGML_ASSERT.*", e)[-1:]
log("CONTROL", OUT["control"]); save()
if not (OUT["control"]["base"][0] != 0 and OUT["control"]["fix"][0] == 0 and OUT["control"]["fix"][2] > 0): stop("control " + str(OUT["control"]))
def env(n): return {"LD_LIBRARY_PATH": ":".join([BIN[n]] + CU + [os.environ.get("LD_LIBRARY_PATH", "")]), "CUDA_VISIBLE_DEVICES": "0"} if CU else {"LD_LIBRARY_PATH": ":".join([BIN[n], os.environ.get("LD_LIBRARY_PATH", "")])}
H = "https://huggingface.co/"
Q = get(H + "unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", T + "/q.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")
G = get(H + "unsloth/gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-UD-Q4_K_XL.gguf", T + "/g.gguf", "3cf61de12daa015ee0f7b68e7b7c541405bf220e1e942bad8b47cab827d7df80")
MM = get(H + "unsloth/gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3/mmproj-F16.gguf", T + "/mm.gguf", "ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51")
get(H + "datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", T + "/w.zip", "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"); z = zipfile.ZipFile(T + "/w.zip"); TXT = T + "/wiki.txt"; open(TXT, "wb").write(z.read([n for n in z.namelist() if n.endswith("wiki.test.raw")][0]))
cnt = lambda s: [s.count("R233_REPLAN"), s.count("R233_LAYOUT")]
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""): h.update(b)
    return h.hexdigest()
OUT["kld"] = {}
for name, m in (("Qwen3.5-4B", Q), ("Gemma-4-E4B", G)):
    r = OUT["kld"][name] = {}
    for n in ("pkg", "base", "base2", "fix"):
        f = "%s/l_%s" % (T, n); rc, o, e = sh([BIN[n] + "/llama-perplexity", "-m", m, "-f", TXT, "-c", "512", "-b", "512", "-ub", "512", "--chunks", str(C.get("chunks", 10)), "-ngl", "99", "--fit", "off", "-lv", "4", "--save-all-logits", f], env(n)); open(LD + "/ppl_%s_%s.log" % (name, n), "w").write(o + e)
        r[n] = dict(sha=fsha(f)[:16], mib=os.path.getsize(f) >> 20, counts=cnt(o + e), ppl=re.findall(r"PPL = ([\d.]+)", o + e)[-1:], card=len(re.findall(r"(?:CUDA0|ROCm0) model buffer", o + e))); log("KLD", name, n, r[n])
        if n in ("pkg", "base2"): os.remove(f)
    rc, o, e = sh([BIN["fix"] + "/llama-perplexity", "-m", m, "-f", TXT, "-c", "512", "-b", "512", "-ub", "512", "--chunks", str(C.get("chunks", 10)), "-ngl", "99", "--fit", "off", "--kl-divergence", "--kl-divergence-base", T + "/l_base"], env("fix"), must=False)
    r["KL(base||fix)"] = re.findall(r"(Mean|Maximum)\s+KLD:\s+([-\d.naif]+)", o + e); log("KLD", name, r["KL(base||fix)"]); [os.remove(p) for p in glob.glob(T + "/l_*")]; save()
OUT["bench"] = {}; raw = {}
for ub, p in ((512, 2048), (16, 512)):
    for k in range(C.get("rounds", 4)):
        for n in (("base", "fix", "base2"), ("fix", "base2", "base"), ("base2", "base", "fix"))[k % 3]:
            rc, o, e = sh([BIN[n] + "/llama-bench", "-m", Q, "-p", str(p), "-n", "128", "-b", "2048", "-ub", str(ub), "-ngl", "99", "-fa", "1", "-r", "2", "-o", "json"], env(n))
            for x in json.loads(o[o.index("["):]): raw.setdefault("ub%d %s" % (ub, "prompts" if x["n_prompt"] else "writing"), {}).setdefault(n, []).append(x["avg_ts"])
for c, v in raw.items():
    md = {n: st.median(x) for n, x in v.items()}; b = (md["base"] + md["base2"]) / 2; OUT["bench"][c] = dict(tok_s={n: round(x, 2) for n, x in md.items()}, fix_pct=round(100 * (md["fix"] / b - 1), 2), aa_pct=round(100 * abs(md["base"] / md["base2"] - 1), 2)); log("BENCH", c, OUT["bench"][c])
save()
def png(w, h):   # a red disc, a blue square and a green bar on white
    rows = b""
    for y in range(h):
        row = bytearray(b"\xff" * (3 * w))
        for x in range(w):
            c = (220, 30, 30) if (x - w * .28) ** 2 + (y - h * .32) ** 2 < (w * .17) ** 2 else (30, 60, 220) if .58 * w < x < .88 * w and .16 * h < y < .46 * h else (20, 150, 60) if .15 * w < x < .85 * w and .7 * h < y < .8 * h else None
            if c: row[3 * x:3 * x + 3] = bytes(c)
        rows += b"\0" + bytes(row)
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d)); return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(rows)) + ch(b"IEND", b"")
PIC = "data:image/png;base64," + base64.b64encode(png(768, 768)).decode(); LONG = " ".join(open(TXT, encoding="utf-8").read().split()[:700])
def chat(n, rounds, extra=()):
    port = 8300 + len(OUT.setdefault("chat", {})); lf = LD + "/server_%s.log" % n; lib = n if n in BIN else "fix"; rows = []
    pr = subprocess.Popen([BIN[lib] + "/llama-server", "-m", G, "--mmproj", MM, "--port", str(port), "-c", "8192", "-np", "1", "-ngl", "99", "--fit", "off", "--no-ui", *extra], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=dict(os.environ, **env(lib)))
    try:
        for _ in range(600):
            if pr.poll() is not None: stop("server died: " + open(lf, errors="replace").read()[-1500:])
            try: U.urlopen("http://127.0.0.1:%d/health" % port, timeout=3); break
            except Exception: time.sleep(1)
        maps = sorted({l.split()[-1] for l in open("/proc/%d/maps" % pr.pid) if "libggml-base" in l})
        if maps != [BIN[lib] + "/" + REAL]: stop("wrong library " + str(maps))
        for k in range(rounds):
            ms = [dict(role="user", content="Conversation %d. Here is a text.\n%s\n\nName its main subject in one sentence." % (k, LONG))]
            for t, q in enumerate((None, [dict(type="image_url", image_url=dict(url=PIC)), dict(type="text", text="Which shapes and colors are in this picture, and where?")], "Now write one sentence that joins the text and the picture.")):
                if q: ms.append(dict(role="user", content=q))
                a = len(open(lf, errors="replace").read()); j = json.load(U.urlopen(U.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(dict(messages=ms, temperature=0, max_tokens=48, logprobs=True, top_logprobs=10, cache_prompt=True, chat_template_kwargs=dict(enable_thinking=False))).encode(), {"Content-Type": "application/json"}), timeout=1800))
                c = j["choices"][0]; ms.append(dict(role="assistant", content=c["message"]["content"])); time.sleep(.2); new = open(lf, errors="replace").read()[a:]
                rows.append(dict(k=k, turn=("text", "picture", "text after")[t], text=c["message"]["content"], lp=[[x["logprob"]] + [y["logprob"] for y in x["top_logprobs"]] for x in c["logprobs"]["content"]], prompt_n=j["timings"]["prompt_n"], prompt_ms=j["timings"]["prompt_ms"], write_ms=j["timings"]["predicted_ms"], counts=cnt(new), layout=sorted(set(re.findall(r"R233_LAYOUT (.*)", new)))[:4]))
                log("CHAT", n, {x: rows[-1][x] for x in ("k", "turn", "prompt_n", "prompt_ms", "write_ms", "counts", "layout")}, rows[-1]["text"][:90].replace("\n", " "))
    finally: pr.kill(); pr.wait(); time.sleep(2)
    OUT["chat"][n] = dict(rows=rows, total=cnt(open(lf, errors="replace").read())); save(); return rows
R = {n: chat(n, 4) for n in ("base", "fix", "base2")}; same = lambda x, y: [a["text"] == b["text"] and a["lp"] == b["lp"] for a, b in zip(R[x], R[y])]; eq, aa = same("base", "fix"), same("base", "base2")
if not all(eq): R["cpu"] = chat("cpu", 1, ("--no-mmproj-offload", "-ngl", "0"))   # which of the two is right?
tm = {}
for t in ("text", "picture", "text after"):
    m = {n: st.median(x["prompt_ms"] for x in R[n] if x["turn"] == t) for n in ("base", "fix", "base2")}; b = (m["base"] + m["base2"]) / 2; tm[t] = dict(prompt_ms={n: round(x, 1) for n, x in m.items()}, fix_pct=round(100 * (m["fix"] / b - 1), 2), aa_pct=round(100 * abs(m["base"] / m["base2"] - 1), 2), replans={n: [x["counts"] for x in R[n] if x["turn"] == t] for n in ("base", "fix")})
J = {}; k = OUT["kld"]; J["1 pkg = base = base2"] = all(len({v[n]["sha"] for n in ("pkg", "base", "base2")}) == 1 and v["base"]["card"] > 0 for v in k.values()) and all(aa)
J["2 fix = base, logit files"] = {m: "equal" if v["fix"]["sha"] == v["base"]["sha"] else "DIFFERS, new check fired %d times" % v["fix"]["counts"][1] for m, v in k.items()}
J["3 speed"] = {c: "fix %+.2f%%, base against itself %.2f%%, %s" % (v["fix_pct"], v["aa_pct"], "ok" if v["fix_pct"] >= -max(1, v["aa_pct"]) else "SLOWER") for c, v in OUT["bench"].items()}
J["4 replies equal"] = "%d of %d (base against itself %d)" % (sum(eq), len(eq), sum(aa)); J["4 new check fired in"] = [(x["k"], x["turn"], x["counts"], x["layout"]) for x in R["fix"] if x["counts"][1]]; J["4 time"] = tm; OUT["verdict"] = J
ok = J["1 pkg = base = base2"] and all(v["fix"]["sha"] == v["base"]["sha"] or v["fix"]["counts"][1] for v in k.values()) and all("ok" in v for v in J["3 speed"].values()) and all(e or x["counts"][1] for e, x in zip(eq, R["fix"])) and all(v["fix_pct"] <= max(2, v["aa_pct"]) for v in tm.values())
save(); print(json.dumps(J, indent=1)); print("VERDICT", "PASS" if ok else "FAIL" if J["1 pkg = base = base2"] else "VOID"); print("ALLOC DONE", flush=True)
