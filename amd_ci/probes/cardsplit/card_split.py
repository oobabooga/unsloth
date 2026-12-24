"""card_split.py [vulkan|cuda12|cuda13]: four pictures in one request against four requests for one, on one graphics card without offloading.
Linux x86_64. FLUX.3 klein Q4_K_M, the sd.cpp build Studio installs, public files only (about 8 GB), no token. Order 1 4 4 1 1 4. Prints SPLIT lines."""
import base64, glob, hashlib, json, os, re, shutil, subprocess, sys, tempfile, threading, time, urllib.request, zipfile
KIND = sys.argv[1] if len(sys.argv) > 1 else "vulkan"; TAG = os.environ.get("TAG", "master-982-0518b34-u8eda82b"); PX, STEPS = int(os.environ.get("PX", "1024")), int(os.environ.get("STEPS", "4")); PORT = "18161"
W = tempfile.mkdtemp(prefix="card_split_")
def fetch(url, name):
    dst = f"{W}/{name}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=300) as r, open(dst, "wb") as f: shutil.copyfileobj(r, f, 1 << 22)
    return dst
hf = lambda repo, name: fetch(f"https://huggingface.co/{repo}/resolve/main/{name}", os.path.basename(name))
zipfile.ZipFile(fetch(f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-{KIND}.zip", "sd.zip")).extractall(f"{W}/sd")
srv = glob.glob(f"{W}/sd/**/sd-server", recursive=True)[0]; os.chmod(srv, 0o755)
dit = hf("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"); te = hf("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"); va = hf("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")
lines = []
p = subprocess.Popen([srv, "--diffusion-model", dit, "--vae", va, "--llm", te, "--listen-ip", "127.0.0.1", "--listen-port", PORT, "--diffusion-fa", "-v"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                     env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(srv) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
threading.Thread(target=lambda: [lines.append(x.rstrip()) for x in p.stdout], daemon=True).start()
def call(path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=60).read())
def out(kind, **kw): print("SPLIT", kind, json.dumps(kw), flush=True)
try:
    for _ in range(600):
        if p.poll() is not None: raise SystemExit("SPLIT server ended: " + "\n".join(lines[-15:]))
        try: call("/sdcpp/v1/capabilities"); break
        except OSError: time.sleep(1)
    def job(prompt, seed, n):
        t = time.time(); j = call("/sdcpp/v1/img_gen", {"prompt": prompt, "negative_prompt": "", "width": PX, "height": PX, "batch_count": n, "output_format": "png", "seed": seed, "sample_params": {"sample_steps": STEPS, "sample_method": "euler", "guidance": {"txt_cfg": 1.0, "distilled_guidance": 1.0}}}); jid = j.get("id") or j.get("job_id")
        while (s := call(f"/sdcpp/v1/jobs/{jid}")).get("status") not in ("completed", "failed", "cancelled"): time.sleep(0.05)
        if s["status"] != "completed": raise SystemExit("SPLIT failed " + str(s)[:600] + "\n".join(lines[-15:]))
        return time.time() - t, [hashlib.sha256(base64.b64decode(i["b64_json"] if isinstance(i, dict) else i)).hexdigest()[:16] for i in (s.get("result") or {}).get("images") or []]
    out("device", build=KIND, lines=[x[-160:] for x in lines if re.search(r"free \d+ MiB|Vulkan\d|CUDA\d|ggml_vulkan: \d", x)][:6])
    job("a blue bowl on a table", 1, 4); [job("a blue bowl on a table", 2, 1) for _ in range(2)]
    res = []
    for k, n in enumerate((1, 4, 4, 1, 1, 4)):   # requests per batch
        prompt = f"a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, picture {k}"; job(prompt, 99, 1)   # prompt cached in both ways
        lo, t = len(lines), time.time(); shown, shas = [], []
        for i in range(n): _, h = job(prompt, 7 + i, 4 // n); shas += h; shown.append(round(time.time() - t, 2))
        new = lines[lo:]; r = dict(requests=n, total=shown[-1], first=shown[0], weight_loads=sum("loading tensors completed" in x for x in new), released=sum("releas" in x.lower() for x in new), sampling=[float(m) for x in new for m in re.findall(r"sampling completed, taking ([\d.]+)s", x)]); res.append(r); out("run", **r)
    prompt = "the same prompt in both ways"; same = job(prompt, 7, 4)[1] == [h for i in range(4) for h in job(prompt, 7 + i, 1)[1]]
    one, four = ([r["total"] for r in res if r["requests"] == n] for n in (1, 4)); mean = lambda v: sum(v) / len(v)
    out("SUM", equal_pictures=same, one_request=one, four_requests=four, slower_pct=round(100 * (mean(four) / mean(one) - 1), 2), spread_pct=round(100 * max((max(v) - min(v)) / mean(v) for v in (one, four)), 2), first_of_four=[r["first"] for r in res if r["requests"] == 4])
finally:
    p.terminate(); shutil.rmtree(W, ignore_errors=True)
