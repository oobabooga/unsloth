"""Picture limit test on a published llama.cpp build. argv: JSON config (repo, gguf, mmproj, arms, ts, cpu_arms, kw, ref)."""
import base64, glob, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request
C = json.loads(sys.argv[1]); HERE = os.path.dirname(os.path.abspath(__file__)); T0 = time.time()
def log(*a): print(f"[{time.time() - T0:7.1f}]", *a, flush=True)
T = os.environ.get("PX_TMP", "/tmp/musepx"); os.makedirs(T, exist_ok=True); log(shutil.disk_usage(T), os.cpu_count(), open("/proc/meminfo").readline().strip())
find = lambda n: next(iter(glob.glob(HERE + "/**/" + n, recursive=True) + glob.glob("./**/" + n, recursive=True)))
subprocess.check_call([sys.executable, find("gen.py"), T + "/pics/syn"]); os.makedirs(T + "/pics/photos", exist_ok=True); shutil.copy(find("photos.json"), T + "/pics/photos.json")
for i in sorted({p[0] for p in json.load(open(T + "/pics/photos.json"))}):
    for k in range(4):
        try: open(f"{T}/pics/photos/{i}", "wb").write(urllib.request.urlopen(urllib.request.Request(f"https://picsum.photos/id/{i[1:-4]}/2400/1600", headers={"User-Agent": "picture-test/1.0"}), timeout=60).read()); break
        except Exception as e: log("photo", i, e); time.sleep(5)
from huggingface_hub import hf_hub_download
TAG = "b13171-mix-036ab38"
def eng():
    p = f"{T}/eng.tgz"; urllib.request.urlretrieve(f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-{C.get('flavor', 'cuda12-older')}.tar.gz", p)
    os.makedirs(T + "/eng", exist_ok=True); tarfile.open(p).extractall(T + "/eng", filter="data"); return glob.glob(T + "/eng/**/llama-server", recursive=True)[0]
def lib():
    return ":".join(sorted({os.path.dirname(p) for p in glob.glob(T + "/eng/**/*.so*", recursive=True)} | {os.path.dirname(S)}) + [os.environ.get("LD_LIBRARY_PATH", "")])
S = os.environ.get("PX_FAKE") or eng(); subprocess.run([S, "--version"], env={**os.environ, "LD_LIBRARY_PATH": lib()}); log("engine", S)
G, M = ("g", "m") if os.environ.get("PX_FAKE") else [hf_hub_download(C["repo"], C[k], local_dir=T + "/m") for k in ("gguf", "mmproj")]; log("model ready")
if C.get("sq"):
    from PIL import Image
    im = Image.open(sorted(glob.glob(T + "/pics/photos/*"))[0]).convert("RGB"); w, h = im.size; im.crop(((w - h) // 2, 0, (w + h) // 2, h)).resize((896, 896), Image.LANCZOS).save(T + "/pics/photos/photo896.png")
if C.get("key"):  # same projector with one more metadata entry, tensors copied as they are
    subprocess.check_call([sys.executable, find("addkey.py"), M, T + "/m/keyed.gguf", *map(str, C["key"])]); MK = T + "/m/keyed.gguf"
QA = [dict(q, a=[q["a"]]) for q in json.load(open(T + "/pics/syn/qa.json"))]; ND = len(QA)
QA += [dict(img=i, px=0, kind="photo", q=q + " Answer with one or two words only.", a=a.split("|")) for i, q, a in json.load(open(T + "/pics/photos.json"))]
OUT = dict(cfg=C, tag=TAG, arms={}); P = lambda i: next(p for p in (f"{T}/pics/syn/{i}", f"{T}/pics/photos/{i}") if os.path.exists(p))
def save(): json.dump(OUT, open("result.json", "w"), indent=0)
if C.get("ref"):
    try:
        from transformers import AutoImageProcessor; from PIL import Image
        ip = AutoImageProcessor.from_pretrained(C["ref"]); R = {}
        for i in dict.fromkeys(q["img"] for q in QA):
            o = ip(images=Image.open(P(i)).convert("RGB"), return_tensors="pt"); g = o.get("image_grid_thw", None)
            R[i] = dict(px=Image.open(P(i)).size, grid=(g[0].tolist() if g is not None else None), shapes={k: list(getattr(v, "shape", [])) for k, v in o.items()})
        OUT["ref"] = R; log("REF", json.dumps(R))
    except Exception as e: OUT["ref_err"] = repr(e); log("REF_ERR", repr(e))
norm = lambda s: re.sub(r"\s+", " ", s.strip().strip("*`\"'").rstrip(".").replace("$", "").strip("*`\"' ")).lower()
B64 = {}
def uri(i):
    if i not in B64: B64[i] = ("data:image/" + ("png" if i.endswith("png") else "jpeg") + ";base64," + base64.b64encode(open(P(i), "rb").read()).decode())
    return B64[i]
def post(port, body, to=1500):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=to))
def chat(port, img, q, cache=True, n=C.get("n", 1200)):
    c = ([dict(type="image_url", image_url=dict(url=uri(img)))] if img else []) + [dict(type="text", text=q)]
    t = time.time(); j = post(port, dict(messages=[dict(role="user", content=c)], temperature=0, seed=1, max_tokens=n, cache_prompt=cache, chat_template_kwargs=C.get("kw", {})))
    m = j["choices"][0]["message"]; return m.get("content") or "", m.get("reasoning_content") or "", j.get("timings", {}), time.time() - t, j["choices"][0]["finish_reason"]
def smi():
    d = [(int(open(p).read()) + int(open(p.replace("vram_used", "gtt_used")).read())) >> 20 for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))]
    if d: return d
    try: return [int(x) for x in subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()]
    except Exception: return []
def arm(name, lim, cpu=False, quality=True, cost=True, mm=None):
    port = 8100 + len(OUT["arms"]); lf = f"server_{name}.log"
    cmd = [S, "-m", G, "--mmproj", MK if mm == "key" else M, "--port", str(port), "-c", str(C.get("ctx", 12288)), "-np", "1", "-ngl", "99", "--fit", "off", "-lv", "4", "--no-ui"] + C.get("extra", [])
    if C.get("ts"): cmd += ["-ts", C["ts"]]
    if lim: cmd += ["--image-max-tokens", str(lim)]
    if cpu: cmd += ["--no-mmproj-offload"]
    A = OUT["arms"][name] = dict(cmd=" ".join(cmd[1:]), rows=[]); pr = subprocess.Popen(cmd, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env={**os.environ, "LD_LIBRARY_PATH": lib()})
    pk = dict(anon=0, vram=[]); stop = []
    def rss():
        try: return int(re.search(r"RssAnon:\s+(\d+)", open(f"/proc/{pr.pid}/status").read())[1]) // 1024
        except Exception: return 0
    def watch():
        k = 0
        while not stop:
            pk["anon"] = max(pk["anon"], rss()); k += 1
            if k % 25 == 0: v = smi(); pk["vram"] = [max(a, b) for a, b in zip(pk["vram"] or [0] * len(v), v)]
            time.sleep(.02)
    threading.Thread(target=watch, daemon=True).start()
    try:
        for _ in range(900):
            if pr.poll() is not None: raise RuntimeError("server died: " + open(lf, errors="replace").read()[-1500:])
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
            except Exception: time.sleep(1)
        A.update(load_anon=rss(), load_vram=smi()); log(name, "loaded", A["load_anon"], A["load_vram"])
        chat(port, None, "Say hello.", n=8); A["text_n"] = {}
        if quality:
            last = None
            for q in QA:
                c, r, t, s, fr = chat(port, q["img"], q["q"]); ok = norm(c) in [norm(a) for a in q["a"]]
                A["rows"].append(dict(img=q["img"], px=q["px"], kind=q["kind"], ok=ok, got=c[:80], want=q["a"][0], n_prompt=t.get("prompt_n", 0) + t.get("cache_n", 0), s=round(s, 2), fin=fr, r=len(r)))
                if q["img"] != last: log(name, q["img"], "n_prompt", A["rows"][-1]["n_prompt"], round(s, 1), "s"); last = q["img"]
                save()
            sc = lambda f: f"{sum(x['ok'] for x in A['rows'] if f(x))}/{sum(1 for x in A['rows'] if f(x))}"
            A["score"] = dict(small=sc(lambda x: x["px"] > 0), photo=sc(lambda x: x["px"] == 0), by_px={p: sc(lambda x: x["px"] == p) for p in (10, 13, 16, 20, 28)}, by_size={z: sc(lambda x: z in x["img"]) for z in ("1280x960", "1792x1344", "2560x1920")}, by_kind={k: sc(lambda x: x["kind"] == k) for k in ("text", "table", "screen", "receipt")}); log("SCORE", name, json.dumps(A["score"]))
        if cost:
            A["cost"] = []
            for im, reps in [("text_2560x1920.png", 1 if cpu else 4), ("text_1280x960.png", 0 if cpu else 4)] + ([("photo896.png", 0 if cpu else 6)] if C.get("sq") else []):
                for k in range(reps):
                    before = len(re.findall(r"slice encoded in|encoded in", open(lf, errors="replace").read())); c, r, t, s, fr = chat(port, im, "Reply with the word ok.", cache=False, n=4)
                    enc = [int(x) for x in re.findall(r"encoded in (\d+) ms", open(lf, errors="replace").read())][before:]
                    A["cost"].append(dict(img=im, rep=k, enc_ms=enc, prompt_n=t.get("prompt_n"), prompt_ms=t.get("prompt_ms"), wall=round(s, 2))); log("COST", name, A["cost"][-1])
        A.update(peak_anon=pk["anon"], peak_vram=pk["vram"], end_anon=rss()); log("MEM", name, {k: A[k] for k in ("load_anon", "peak_anon", "load_vram", "peak_vram")})
        L = open(lf, errors="replace").read(); A["log"] = [l[:240] for l in L.splitlines() if re.search(r"warmup with image|image_max_pix|worst-case memory|compute buffer|limited to|image-max-tokens|encoded in|flash", l)][:60]
    except Exception as e: A["err"] = repr(e)[:3000]; log("ERR", name, A["err"])
    finally:
        stop.append(1); pr.kill(); pr.wait(); save(); time.sleep(3)
for a in C["arms"]: arm(**a)
save(); print("JOB_DONE", flush=True)
