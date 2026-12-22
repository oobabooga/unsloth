"""ci_job.py WORK BACKENDS(rocm,vulkan) LEGS [ROUNDS]: AMD CI (Linux / Windows) driver for the ws33 drafter legs; published r14.2 and public models only."""
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile
work, bes, legs = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","); rounds = sys.argv[4] if len(sys.argv) > 4 else "3"
K = os.path.dirname(os.path.abspath(__file__)); WIN = os.name == "nt"; TAG = "b13171-mix-036ab38"; O = os.path.join(work, "out"); M = os.path.join(work, "tmp", "m")
os.makedirs(O, exist_ok=True); os.makedirs(M, exist_ok=True); T0 = time.time()
log = lambda *a: print("[%7.1f]" % (time.time() - T0), *a, flush=True)
def dl(url, p, sha=None):   # a cut connection ends urllib's read without an error: check the length, resume, and check the sum (AMD CI run 51068725598 lost a job to this)
    size = None
    for k in range(12):
        have = os.path.getsize(p) if os.path.exists(p) else 0
        try:
            if size is None or have < size:
                h = {"User-Agent": "drafter-bench/1.0"}
                if have and size: h["Range"] = "bytes=%d-" % have
                with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                    part = r.status == 206; n = int(r.headers.get("Content-Length") or 0); size = size or n or None
                    with open(p, "ab" if part else "wb") as f: shutil.copyfileobj(r, f, 1 << 24)
                have = os.path.getsize(p)
            if size and have != size:
                log("cut at", have, "of", size); os.remove(p) if have > size else None; continue
            if sha is None: return
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 24): h.update(b)
            if h.hexdigest() == sha: return
            log("sha mismatch, again from the start", p); os.remove(p); size = None
        except Exception as e: log("retry", k, e); time.sleep(10)
    raise SystemExit("download failed: " + url)
MU = "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/"; QW = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/"
F = {"msh": [(MU + "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"), (MU + "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9"), (MU + "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057")],
     "qsh": [(QW + "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"), (QW + "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"), (QW + "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c"), (QW + "mmproj-F16.gguf", "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")]}
for l in legs:
    for u, sha in F[l]:
        p = os.path.join(M, u.rsplit("/", 1)[1])
        dl(u, p, sha)
        log("model", os.path.basename(p))
bad = 0
for be in bes:
    a = "app-%s-%s-x64-%s.%s" % (TAG, "windows" if WIN else "linux", "vulkan" if be == "vulkan" else "rocm-gfx1151", "zip" if WIN else "tar.gz"); d = os.path.join(work, "tmp", "eng_" + be); os.makedirs(d, exist_ok=True); p = os.path.join(d, a)
    dl("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, a), p); (zipfile.ZipFile(p) if WIN else tarfile.open(p)).extractall(d)
    S = glob.glob(d + "/**/llama-server" + (".exe" if WIN else ""), recursive=True)[0]; B = os.path.dirname(S); env = dict(os.environ); env["PATH" if WIN else "LD_LIBRARY_PATH"] = B + os.pathsep + env.get("PATH" if WIN else "LD_LIBRARY_PATH", "")
    dev = subprocess.run([S, "--list-devices"], env=env, capture_output=True, text=True); log(be, dev.stdout, dev.stderr[-300:]); open(os.path.join(O, "devices_%s.txt" % be), "w").write(dev.stdout)
    if ("Vulkan0" if be == "vulkan" else "ROCm0") not in dev.stdout: log("NO DEVICE", be); bad = 1; continue
    for l in legs:
        c = os.path.join(work, "tmp", "cfg_%s_%s.json" % (be, l)); o = os.path.join(O, "%s_%s" % (be, l))
        subprocess.check_call([sys.executable, os.path.join(K, "mkcfg.py"), l, S, M, c, B, rounds, be])
        rc = subprocess.run([sys.executable, "-u", os.path.join(K, "run205.py"), "run", c, o]).returncode; log("leg", be, l, "rc", rc); bad |= rc != 0
        s = subprocess.run([sys.executable, os.path.join(K, "sumd.py"), o], capture_output=True, text=True); open(os.path.join(o, "summary.txt"), "w", encoding="utf-8").write(s.stdout + s.stderr); print(s.stdout[-7000:], s.stderr[-800:], flush=True)
log("JOB_DONE bad", bad); sys.exit(bad)
