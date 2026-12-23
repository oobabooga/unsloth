#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""muse233.py JSON: Muse Glimmer 1.5 pictures without the dense window mask, on the published package b13559-mix-79559e3 with a rebuilt libmtmd.
JSON: flavor (package), ts (tensor split), qa (every qa-th of the 72 questions), cpu (0/1: also the CPU encoder, the yardstick for the KLD).
Arms: base = package, win = window attention, both = window attention + position table like the publisher's, aa = package again.
Rule, written before the run. PASS needs all of: base and aa equal; text after the picture, 6 pictures, 40 positions with the same text: mean KL(base || win)
at 1,024 tokens at most 1.25 x KL(base || CPU encoder) (a difference that ships today); questions right: both >= base - 2 of 72 (scaled); picture of 4,096
tokens: at most 0.6 x base on Strix Halo, at most 1.02 x on NVIDIA; peak host memory at 4,096 tokens at least 1 GiB lower; card memory not higher."""
import base64, ctypes, glob, json, math, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request
C = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; HERE = os.path.dirname(os.path.abspath(__file__)); T0 = time.time(); TAG = "b13559-mix-79559e3"
def log(*a): print("[%7.1f]" % (time.time() - T0), *a, flush=True)
T = os.environ.get("PX_TMP", "/tmp/muse233"); os.makedirs(T + "/pics/photos", exist_ok=True)
find = lambda n: os.path.abspath(next(iter(glob.glob(HERE + "/**/" + n, recursive=True) + glob.glob("./**/" + n, recursive=True))))
def sh(c, t=5400):
    p = subprocess.run(["bash", "-o", "pipefail", "-c", c], capture_output=True, text=True, errors="replace", timeout=t); log("rc", p.returncode, c[:150])
    if p.returncode: print((p.stdout + p.stderr)[-3000:], flush=True); sys.exit(3)
    return p.stdout
log(shutil.disk_usage(T), os.cpu_count(), open("/proc/meminfo").readline().strip()); subprocess.check_call([sys.executable, find("gen.py"), T + "/pics/syn"]); PH = json.load(open(find("photos.json")))
def get(u, d):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "picture-test/1.0"}), timeout=120) as r, open(d, "wb") as o: shutil.copyfileobj(r, o, 16 << 20)
            return d
        except Exception as e: log("retry", u[-60:], repr(e)[:150]); time.sleep(8)
    sys.exit("download " + u)
for i in sorted({p[0] for p in PH}): get("https://picsum.photos/id/%s/2400/1600" % i[1:-4], T + "/pics/photos/" + i)
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
get(REL + "app-%s-linux-x64-%s.tar.gz" % (TAG, C.get("flavor", "cuda12-older")), T + "/app.tgz"); os.makedirs(T + "/app", exist_ok=True); tarfile.open(T + "/app.tgz").extractall(T + "/app", filter="data"); S = glob.glob(T + "/app/**/llama-server", recursive=True)[0]
get(REL + "llama.cpp-source-%s.tar.gz" % TAG, T + "/src.tgz"); os.makedirs(T + "/src", exist_ok=True); sh("tar xzf %s/src.tgz -C %s/src --strip-components=1" % (T, T))
os.environ["PATH"] = os.path.dirname(sys.executable) + ":" + os.environ["PATH"]; sh("command -v ninja && command -v cmake || %s -m pip install -q ninja cmake" % sys.executable)
sh("cmake -G Ninja -S {0}/src -B {0}/b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_WERROR=OFF".format(T))
NAMES = {os.path.basename(p) for p in glob.glob(T + "/app/**/libmtmd.so*", recursive=True)}
for i in (1, 2):
    sh("cd %s/src && patch -p1 < %s && cmake --build %s/b --target mtmd -j %d" % (T, find("muse%d.patch" % i), T, os.cpu_count())); os.makedirs("%s/lib%d" % (T, i), exist_ok=True); l = os.path.realpath(glob.glob(T + "/b/**/libmtmd.so", recursive=True)[0])
    for n in NAMES: shutil.copy(l, "%s/lib%d/%s" % (T, i, n))
log("libs", NAMES, [open(p, "rb").read().count(b"MTMD_MUSE_DENSE_MASK") for p in sorted(glob.glob(T + "/lib[12]/*"))])
from huggingface_hub import hf_hub_download
G, M = [hf_hub_download("unsloth/Muse-Glimmer-1.5-30B-GGUF", f, local_dir=T + "/m") for f in ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")]; log("model ready")
SYN = [dict(q, a=[q["a"]]) for q in json.load(open(T + "/pics/syn/qa.json"))]; QA = (SYN + [dict(img=i, px=0, kind="photo", q=q + " Answer with one or two words only.", a=a.split("|")) for i, q, a in PH])[::C.get("qa", 1)]
P = lambda i: next(p for p in (T + "/pics/syn/" + i, T + "/pics/photos/" + i) if os.path.exists(p)); B64 = {}
def b64(i): return B64.setdefault(i, base64.b64encode(open(P(i), "rb").read()).decode())
def one(kind, size): return next(q["img"] for q in SYN if q["kind"] == kind and size in q["img"])
SIX = list(dict.fromkeys(p[0] for p in PH))[:3] + [one("text", "2560x1920"), one("table", "1792x1344"), one("receipt", "1280x960")]; BIG, SMALL = SIX[3], one("text", "1280x960")
norm = lambda s: re.sub(r"\s+", " ", s.strip().strip("*`\"'").rstrip(".").replace("$", "").strip("*`\"' ")).lower(); OUT = dict(cfg=C, tag=TAG, six=SIX, arms={}, kl={}); save = lambda: json.dump(OUT, open("result.json", "w"), indent=0)
class Mem(ctypes.Structure): _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
HD = []
try:
    NV = ctypes.CDLL("libnvidia-ml.so.1"); NV.nvmlInit_v2(); cnt = ctypes.c_uint(); NV.nvmlDeviceGetCount_v2(ctypes.byref(cnt))
    for i in range(cnt.value): h = ctypes.c_void_p(); NV.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)); HD.append(h)
except OSError: pass
if len(HD) == 2: C.setdefault("ts", "4,11")   # two T4: the projector sits on the first card
def used():
    r = []
    for h in HD: m = Mem(); NV.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)); r.append(m.used >> 20)
    return r or [(int(open(p).read()) + int(open(p.replace("vram_used", "gtt_used")).read())) >> 20 for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))]
def post(port, path, body, to=1800): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=to))
FORCED = {}; MARK = "<__media__>"
def arm(name, lim, lib=None, cpu=False, quality=False, cost=False, ref="base"):
    port = 8200 + len(OUT["arms"]); lf = "server_%s.log" % name; dirs = sorted({os.path.dirname(p) for p in glob.glob(T + "/app/**/*.so*", recursive=True)}) + [os.path.dirname(S), os.environ.get("LD_LIBRARY_PATH", "")]
    cmd = [S, "-m", G, "--mmproj", M, "--port", str(port), "-c", "12288", "-np", "1", "-ngl", "99", "--fit", "off", "-lv", "4", "--no-ui", "--image-max-tokens", str(lim)] + (["-ts", C["ts"]] if C.get("ts") else []) + (["--no-mmproj-offload"] if cpu else [])
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join(dirs), "LLAMA_MEDIA_MARKER": MARK}
    if lib: env["LD_PRELOAD"] = sorted(p for p in glob.glob(lib + "/libmtmd.so*") if re.search(r"\.so\.\d+$", p))[0]   # the package's own RUNPATH may win over LD_LIBRARY_PATH; same soname, so it is the only copy
    A = OUT["arms"][name] = dict(cmd=" ".join(cmd[1:]), rows=[], cost=[]); pr = subprocess.Popen(cmd, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=env); pk = dict(anon=0, vram=[0] * 8); stop = []
    def rss():
        try: return int(re.search(r"RssAnon:\s+(\d+)", open("/proc/%d/status" % pr.pid).read())[1]) >> 10
        except Exception: return 0
    def watch():
        while not stop: pk["anon"] = max(pk["anon"], rss()); pk["vram"] = [max(a, b) for a, b in zip(pk["vram"], used() + [0] * 8)]; time.sleep(.02)
    threading.Thread(target=watch, daemon=True).start()
    try:
        for _ in range(900):
            if pr.poll() is not None: raise RuntimeError("server died: " + open(lf, errors="replace").read()[-1500:])
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3); break
            except Exception: time.sleep(1)
        maps = sorted({l.split()[-1] for l in open("/proc/%d/maps" % pr.pid) if "libmtmd" in l}); A.update(libmtmd=maps, load_anon=rss(), load_vram=used()); log(name, maps, A["load_anon"], A["load_vram"])
        if len(maps) != 1 or bool(lib) != (bool(lib) and maps[0].startswith(lib)): raise RuntimeError("wrong libmtmd " + str(maps))
        def msg(img, q): return dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/png;base64," + b64(img))), dict(type="text", text=q)])], chat_template_kwargs=dict(reasoning_effort="low"))
        tmpl = post(port, "/apply-template", msg(SIX[0], "Describe this picture in detail."))["prompt"]; tmpl = re.sub(r"<__media_[^>]*>", MARK, tmpl); K = []; A["text"] = {}
        if tmpl.count(MARK) != 1: raise RuntimeError("marker " + tmpl[:300])
        for im in SIX:
            def req(text, n, probs=0): return post(port, "/completion", dict(prompt=dict(prompt_string=tmpl + text, multimodal_data=[b64(im)]), n_predict=n, temperature=0, cache_prompt=True, n_probs=probs))
            r = req("", 160, 1); A["text"][im] = r["content"]; F = FORCED.setdefault((im, lim), [c["token"] for c in r["completion_probabilities"]][:40]); pos = []
            for k in range(len(F)): d = req("".join(F[:k]), 1, 50)["completion_probabilities"][0]; pos.append({x["id"]: x["logprob"] for x in d["top_logprobs"]})
            K.append(pos)
        A["dist"] = K; b = OUT["arms"].get(ref)
        if b is not None and b is not A and b.get("dist"):
            kls = [[sum(math.exp(lp) * (lp - q.get(t, min(q.values()))) for t, lp in p.items()) for p, q in zip(x, y)] for x, y in zip(b["dist"], K)]; fl = [v for x in kls for v in x]
            top = [max(p, key=p.get) == max(q, key=q.get) for x, y in zip(b["dist"], K) for p, q in zip(x, y)]
            OUT["kl"][name] = dict(ref=ref, mean=sum(fl) / len(fl), worst=max(fl), per_picture=[sum(x) / len(x) for x in kls], top1=sum(top) / len(top), same_text=sum(b["text"][i] == A["text"][i] for i in SIX)); log("KL", name, json.dumps(OUT["kl"][name]))
        save()
        def chat(img, q, n, cache=True): return post(port, "/v1/chat/completions", dict(msg(img, q), temperature=0, seed=1, max_tokens=n, cache_prompt=cache))
        if cost:
            for im in (BIG, SMALL):
                for k in range(4):
                    pk["anon"] = rss(); t = time.time(); j = chat(im, "Reply with the word ok.", 4, False); A["cost"].append(dict(img=im, prompt_n=j["timings"]["prompt_n"], prompt_ms=j["timings"]["prompt_ms"], wall=round(time.time() - t, 3), anon=pk["anon"], vram=pk["vram"][:2])); log("COST", name, A["cost"][-1])
            A["enc"] = re.findall(r"[^\n]*encoded in[^\n]*", open(lf, errors="replace").read())[-8:]; save()
        if quality:
            for q in QA: j = chat(q["img"], q["q"], 1200); c = j["choices"][0]["message"].get("content") or ""; A["rows"].append(dict(img=q["img"], px=q["px"], kind=q["kind"], ok=norm(c) in [norm(a) for a in q["a"]], got=c[:80], want=q["a"][0])); save()
            A["score"] = "%d/%d" % (sum(x["ok"] for x in A["rows"]), len(A["rows"])); log("SCORE", name, A["score"])
        A.update(peak_anon=pk["anon"], peak_vram=pk["vram"][:2])
    except Exception as e: A["err"] = repr(e)[:3000]; log("ERR", name, A["err"])
    finally: stop.append(1); pr.kill(); pr.wait(); save(); time.sleep(3)
L1, L2 = T + "/lib1", T + "/lib2"
arm("base1k", 1024, ref="base1k"); arm("win1k", 1024, L1, ref="base1k"); arm("both1k", 1024, L2, ref="base1k")
if C.get("cpu", 1): arm("cpu1k", 1024, cpu=True, ref="base1k")
arm("base", 4096, cost=True, quality=True); arm("win", 4096, L1, cost=True); arm("both", 4096, L2, cost=True, quality=True); arm("aa", 4096, cost=True)
def med(a, k):
    v = sorted(x[k] for x in OUT["arms"][a]["cost"] if x["img"] == BIG); return v[len(v) // 2] if v else None
AR = ("base", "win", "both", "aa"); J = {"kl mean, worst, top-1 equal, texts equal of 6": {k: [round(v["mean"], 5), round(v["worst"], 4), round(v["top1"], 4), v["same_text"]] for k, v in OUT["kl"].items()}, "right answers": {a: OUT["arms"][a].get("score") for a in ("base", "both")},
     "picture + prompt ms, 4,096 tokens": {a: med(a, "prompt_ms") for a in AR}, "host peak MiB": {a: med(a, "anon") for a in AR}, "card peak MiB": {a: OUT["arms"][a].get("peak_vram") for a in AR}, "errors": {a: v["err"][:300] for a, v in OUT["arms"].items() if v.get("err")}}
OUT["verdict"] = J
for v in OUT["arms"].values(): v.pop("dist", None)
save(); print(json.dumps(J, indent=1)); print("JOB_DONE", flush=True)
