"""split2.py vulkan|cuda12 klein3|zimage: one request for a batch against one request per picture, on one graphics card without offloading.
Linux x86_64, the sd.cpp build Studio installs, public files, no token. Four blocks, each on a fresh server, order one / single / single / one.
A block: a warm-up picture, then two batches of 4 and two of 2, each with a new prompt. Prints R19N lines."""
import base64, glob, hashlib, json, os, re, shutil, subprocess, sys, tempfile, threading, time, urllib.request, zipfile
KIND, MODEL = sys.argv[1:3]; TAG = os.environ.get("TAG", "master-982-0518b34-u8eda82b"); PX = int(os.environ.get("PX", "1024")); PORT = os.environ.get("PORT", "18161")
M = {"klein3": dict(dit=("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), te=("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), vae=("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), steps=4),
     "zimage": dict(dit=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), te=("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), vae=("unsloth/FLUX.1-schnell", "ae.safetensors"), steps=8)}[MODEL]
W = tempfile.mkdtemp(prefix=f"r19n_{MODEL}_"); T0 = time.time()
def out(kind, **kw): print("R19N", kind, MODEL, json.dumps({"t": round(time.time() - T0), **kw}), flush=True)
def fetch(url, name):
    dst = f"{W}/{name}"
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=300) as r, open(dst, "wb") as f: shutil.copyfileobj(r, f, 1 << 22)
            return dst
        except OSError:
            if k == 3: raise
            time.sleep(10)
class Mem(threading.Thread):
    """Memory of the card in MiB: peak and last value, from nvidia-smi's own loop or amdgpu's sysfs (card plus shared memory)."""
    def __init__(s):
        super().__init__(daemon=True); s.now = s.peak = 0; s.p = None
        s.f = [p for q in ("vram", "gtt") for p in glob.glob(f"/sys/class/drm/card*/device/mem_info_{q}_used")]
        if KIND.startswith("cuda"): s.p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    def seen(s, v): s.now = v; s.peak = max(s.peak, v)
    def run(s):
        if s.p:
            for x in s.p.stdout:
                if x.strip().isdigit(): s.seen(int(x))
        while not s.p and s.f:
            s.seen(sum(int(open(p).read()) for p in s.f) >> 20); time.sleep(0.1)
libs = [d for d in ("/usr/lib64-nvidia", "/usr/local/nvidia/lib64") if os.path.isdir(d)]
if KIND == "cuda12":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", f"{W}/nv", "nvidia-cublas-cu12==12.8.4.1", "nvidia-cuda-runtime-cu12==12.8.90"], check=True); libs += glob.glob(f"{W}/nv/nvidia/*/lib")
zipfile.ZipFile(fetch(f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-{KIND}.zip", "sd.zip")).extractall(f"{W}/sd")
srv = glob.glob(f"{W}/sd/**/sd-server", recursive=True)[0]; os.chmod(srv, 0o755)
dit, te, va = (fetch(f"https://huggingface.co/{r}/resolve/main/{f}", k + "_" + os.path.basename(f)) for k, (r, f) in ((k, M[k]) for k in ("dit", "te", "vae")))
mem = Mem(); mem.start(); time.sleep(1); idle = mem.now
def call(path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=60).read())
def block(b, single):
    lines = []; p = subprocess.Popen([srv, "--diffusion-model", dit, "--vae", va, "--llm", te, "--listen-ip", "127.0.0.1", "--listen-port", PORT, "--diffusion-fa", "-v"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=dict(os.environ, LD_LIBRARY_PATH=":".join([os.path.dirname(srv), *libs, os.environ.get("LD_LIBRARY_PATH", "")])))
    threading.Thread(target=lambda: [lines.append(x.rstrip()) for x in p.stdout], daemon=True).start()
    def job(prompt, seed, n):
        j = call("/sdcpp/v1/img_gen", {"prompt": prompt, "negative_prompt": "", "width": PX, "height": PX, "batch_count": n, "output_format": "png", "seed": seed, "sample_params": {"sample_steps": M["steps"], "sample_method": "euler", "guidance": {"txt_cfg": 1.0, "distilled_guidance": 1.0}}}); jid = j.get("id") or j.get("job_id")
        while (s := call(f"/sdcpp/v1/jobs/{jid}")).get("status") not in ("completed", "failed", "cancelled"): time.sleep(0.05)
        if s["status"] != "completed": raise SystemExit("R19N failed " + str(s)[:600] + "\n".join(lines[-15:]))
        return [hashlib.sha256(base64.b64decode(i["b64_json"] if isinstance(i, dict) else i)).hexdigest()[:16] for i in (s.get("result") or {}).get("images") or []]
    try:
        for _ in range(900):
            if p.poll() is not None: raise SystemExit("R19N server ended: " + "\n".join(lines[-15:]))
            try: call("/sdcpp/v1/capabilities"); break
            except OSError: time.sleep(1)
        job("a blue bowl on a table", 1, 1)
        if not b: out("plan", idle_mib=idle, lines=[x[-150:] for x in lines if re.search(r"free +\d+ MiB|-> compute", x)][:8])
        rows = []
        for k, size in enumerate((4, 2, 2, 4)):
            prompt = f"a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, picture {k}"; mem.peak = mem.now; lo, t, shown, shas = len(lines), time.time(), [], []
            for i in range(size if single else 1): shas += job(prompt, 7 + i, 1 if single else size); shown.append(round(time.time() - t, 2))
            new = lines[lo:]; r = dict(block=b, single=single, batch=size, k=k, total=shown[-1], first=shown[0], peak_mib=mem.peak - idle, loads=sum("loading tensors completed" in x for x in new), px=shas); assert len(shas) == size
            rows.append(r); out("run", **r)
        return rows
    finally:
        p.terminate(); p.wait(60)
        for _ in range(100):
            if mem.now <= idle + 200: break
            time.sleep(0.2)
try:
    rows = [r for b, s in enumerate((False, True, True, False)) for r in block(b, s)]; mean = lambda v: sum(v) / len(v)
    pix = {}; [pix.setdefault((r["batch"], r["k"]), set()).add(tuple(r["px"])) for r in rows]
    for size in (4, 2):
        v = {s: [r for r in rows if r["batch"] == size and r["single"] is s] for s in (False, True)}; t = {s: [r["total"] for r in v[s]] for s in v}
        out("SUM", batch=size, one_request=t[False], single_requests=t[True], slower_pct=round(100 * (mean(t[True]) / mean(t[False]) - 1), 2), spread_pct=round(100 * max((max(x) - min(x)) / mean(x) for x in t.values()), 2), first_single=[r["first"] for r in v[True]], peak_one=[r["peak_mib"] for r in v[False]], peak_single=[r["peak_mib"] for r in v[True]], equal_pictures=all(len(x) == 1 for q, x in pix.items() if q[0] == size), loads_single=sum(r["loads"] for r in v[True]))
    out("DONE")
finally:
    if mem.p: mem.p.kill()
    shutil.rmtree(W, ignore_errors=True)
