import hashlib, os, subprocess, time, urllib.request
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/"
ASSETS = {
 "lin": (REL + "app-b13171-mix-036ab38-linux-x64-rocm-gfx1151.tar.gz", "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"),
 "win": (REL + "app-b13171-mix-036ab38-windows-x64-rocm-gfx1151.zip", "f38f73d4694f337200eb9eeb9203dc3e11d55cbb143e81c57155334e3e385def"),
 "src": (REL + "llama.cpp-source-b13171-mix-036ab38.tar.gz", "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2"),
 "q354": ("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
 "q38": ("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211"),
}
INK = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/"
ASSETS["ink"] = (INK + "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3")
ASSETS["inkd"] = (INK + "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")
ASSETS["inkm"] = (INK + "mmproj-F16.gguf", "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f")
def fetch(key, d):
    url, sha = ASSETS[key]; os.makedirs(d, exist_ok=True); dest = os.path.join(d, url.rsplit("/", 1)[1]); last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() == sha:
                log("SHA_OK %s %.2f GB in %.0f s" % (os.path.basename(dest), n / 1e9, time.time() - t0)); return dest
            last = "sha " + h.hexdigest()
        except Exception as e:  # noqa: BLE001
            last = repr(e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))
def run(cmd, out, env=None, timeout=1800, cwd=None):
    e = dict(os.environ); e.update(env or {}); t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=timeout, encoding="utf-8", errors="replace", cwd=cwd); txt, rc = r.stdout + "\n--- stderr\n" + r.stderr, r.returncode
    except subprocess.TimeoutExpired as te:
        txt, rc = "TIMEOUT %s\n%s" % (te, te.stdout), -9
    open(out, "w", encoding="utf-8").write(" ".join(cmd) + "\nrc %s\n" % rc + txt); log(os.path.basename(out), "rc", rc, "%.0f s" % (time.time() - t0)); return rc, txt
