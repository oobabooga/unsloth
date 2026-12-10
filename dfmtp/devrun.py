#!/usr/bin/env python3
"""devrun.py: fetch the public b13121-mix-284758d prebuilt for one backend + public Qwen4-35B-A3B GGUFs (sha256 checked), then
run devbench.py. Standard library only; Linux and Windows. No token is used.

  python -u devrun.py --work DIR --asset ASSET_NAME --dev apu|rocm|vulkan [--iq4] [--extra "..."] [--rounds 3] [--arms ...]
"""
import argparse, concurrent.futures as cf, hashlib, os, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
TAG = "b13121-mix-284758d"
ASSETS = {
    "app-b13121-mix-284758d-linux-x64-rocm-gfx103X.tar.gz": "4d5c635f854bcdc2ed620858525399de33cc105bc300111bb691cb771541f073",
    "app-b13121-mix-284758d-linux-x64-rocm-gfx1151.tar.gz": "0ba0efc8e568f2002cd507c54ffc122fbcf7568880ec050a1f191d6ff04f0b2f",
    "app-b13121-mix-284758d-linux-x64-rocm-gfx120X.tar.gz": "fea556374c82cfb5422e623a19c0c73068bf8f19cc6fa02fb58531dbd0d75e68",
    "app-b13121-mix-284758d-linux-x64-vulkan.tar.gz": "be408a5d8f2adcc7418117650dc4ef90d3199ede6af21e7199bc680c0364b1bd",
    "app-b13121-mix-284758d-windows-x64-rocm-gfx103X.zip": "e9123606db102ffb7f825b1a9edac89e44f06258e95b6e769a49eaf9edcfa2f7",
    "app-b13121-mix-284758d-windows-x64-rocm-gfx1151.zip": "98c40ae1a887f9d42421e3ad8b172260671d2a2db1d13a7b5e2606a9b291e1b1",
    "app-b13121-mix-284758d-windows-x64-rocm-gfx120X.zip": "acc432188db9cb20cd3f0a3bc8e0cb0ff6698d1d2f71770c26e5377db91774f1",
    "app-b13121-mix-284758d-windows-x64-vulkan.zip": "04c29137304f6ae827429bdca66bc1758ada1704fb131344e90761687af9823d",
}
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"  # unsloth/Qwen4-35B-A3B-GGUF
Q4 = ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")
Q4B = ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
IQ = ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832")
DF = ("MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(8):
        try:
            if os.path.isfile(dest):
                h = hashlib.sha256()
                with open(dest, "rb") as f:
                    for b in iter(lambda: f.read(16 << 20), b""):
                        h.update(b)
                if h.hexdigest() == sha:
                    return "SHA_OK (cached) " + dest
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s got %s want %s" % (url, h.hexdigest(), sha); continue
            return "SHA_OK %s (%.2f GB in %.0f s)" % (os.path.basename(dest), n / 1e9, time.time() - t0)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--asset", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--iq4", action="store_true")
    ap.add_argument("--extra", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    W = os.path.abspath(a.work); M = os.path.join(W, "m"); O = a.out or os.path.join(W, "out", "bench")
    os.makedirs(O, exist_ok=True)
    hf = lambda p: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/%s/%s" % (REV, p)  # noqa: E731
    jobs = [("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, a.asset), os.path.join(W, "dl", a.asset),
             ASSETS[a.asset])]
    for p, s in [Q4, Q4B, DF] + ([IQ] if a.iq4 else []):
        jobs.append((hf(p), os.path.join(M, os.path.basename(p)), s))
    t0 = time.time()
    with cf.ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(fetch, *j) for j in jobs]
        for f in futs:
            log(f.result())
    log("downloads done in %.0f s" % (time.time() - t0))
    if a.iq4:  # IQ4_XS shard 2 is byte-identical to the UD-Q4_K_XL shard 2 (same sha256): link it
        d2 = os.path.join(M, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
        if not os.path.exists(d2):
            try:
                os.link(os.path.join(M, os.path.basename(Q4B[0])), d2)
            except Exception:
                import shutil; shutil.copyfile(os.path.join(M, os.path.basename(Q4B[0])), d2)
    B = os.path.join(W, "bin_" + a.dev)
    arc = os.path.join(W, "dl", a.asset)
    if a.asset.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(B)
    else:
        tarfile.open(arc).extractall(B)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    S = next(os.path.join(r, exe) for r, _, fs in os.walk(B) if exe in fs)
    env = dict(os.environ)
    bd = os.path.dirname(S)
    env["PATH"] = bd + os.pathsep + env.get("PATH", "")
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = bd + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    for args in (["--version"], ["--list-devices"]):
        r = subprocess.run([S] + args, capture_output=True, text=True, env=env, timeout=300)
        log(" ".join(args), "rc", r.returncode, "\n" + (r.stdout + r.stderr)[-1500:])
    cmd = [sys.executable, "-u", os.path.join(HERE, "devbench.py"), "--bin", S, "--model", os.path.join(M, os.path.basename(Q4[0])),
           "--draft", os.path.join(M, os.path.basename(DF[0])), "--out", O, "--dev", a.dev, "--rounds", str(a.rounds),
           "--extra", a.extra]
    if a.iq4:
        cmd += ["--iq4", os.path.join(M, os.path.basename(IQ[0]))]
    if a.arms:
        cmd += ["--arms", a.arms]
    log("bench:", " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    log("devbench rc", rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
