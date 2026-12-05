#!/usr/bin/env python3
"""win_prep.py --work DIR --models q2,q4 --bins ovk,orocm,uvk,urocm: downloads (parallel) and unzips; writes binargs.txt / vars.txt / prep.txt."""
import argparse
import concurrent.futures as cf
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile

REV = "85a51187d937d87d799be9a10fa30732ee31432c"
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + REV
OT = "b12966-mix-e49c75f"
MODELS = {
    "q2": ("UD-Q2_K_XL", [("Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", 16161538144), ("Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf", 11520258240)]),
    "q4": ("UD-Q4_K_XL", [("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144), ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]),
    "gem": ("@unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841", [("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17010980576)]),
    "mmp": ("@unsloth/Qwen4-35B-A3B-GGUF@" + REV, [("mmproj-F16.gguf", 899283200)]),
    "q38": ("@unsloth/Qwen3.8-27B-GGUF@4af51b3542f775b0a8e4b310bfb3f17e01c306c9", [("Qwen3.8-27B-UD-Q4_K_XL.gguf", 17659407264)]),
}
BINS = {
    "orocm827": "https://github.com/unslothai/llama.cpp/releases/download/b12827-mix-034de92/app-b12827-mix-034de92-windows-x64-rocm-gfx1151.zip",
    "ovk": "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-vulkan.zip" % (OT, OT),
    "orocm": "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-rocm-gfx1151.zip" % (OT, OT),
    "uvk": "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-vulkan-x64.zip",
    "urocm": "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-rocm-10.0-x64.zip",
}


def fetch(url, dest, want=None):
    """Download with resume (HTTP Range) until the size matches `want` (or the server's length); 12 attempts."""
    t0 = time.time()
    err = ""
    for attempt in range(12):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if want and have == want:
            break
        if want and have > want:
            os.remove(dest)
            have = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                total = r.headers.get("Content-Length")
                if want is None and total is not None:
                    want = int(total) + (have if r.status == 206 else 0)
                if have and r.status != 206:
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 16 << 20)
            if want is None or os.path.getsize(dest) == want:
                break
            err = "short read %d of %s" % (os.path.getsize(dest), want)
        except Exception as ex:  # noqa: BLE001
            err = repr(ex)
        time.sleep(min(60, 5 * (attempt + 1)))
    got = os.path.getsize(dest) if os.path.exists(dest) else -1
    ok = want is None or got == want
    return "%s %s %d bytes %.0f s %s" % ("ok" if ok else "FAILED", os.path.basename(dest), got, time.time() - t0, "" if ok else err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--bins", default="")
    ns = ap.parse_args()
    W = ns.work
    out = os.path.join(W, "out")
    os.makedirs(os.path.join(W, "models"), exist_ok=True)
    os.makedirs(os.path.join(W, "bins"), exist_ok=True)
    os.makedirs(out, exist_ok=True)
    log = []
    jobs = []
    vars_ = ["W=" + W, "WIKI=" + os.path.join(os.environ.get("GITHUB_WORKSPACE", "."), "q4amd", "wiki.test.raw")]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for m in filter(None, ns.models.split(",")):
            sub, files = MODELS[m]
            for fn, size in files:
                if sub.startswith("@"):
                    _, repo, rev = sub.split("@")
                    url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, fn)
                else:
                    url = "%s/%s/%s" % (HF, sub, fn)
                jobs.append(ex.submit(fetch, url, os.path.join(W, "models", fn), size))
            vars_.append("%s=%s" % (m.upper(), os.path.join(W, "models", files[0][0])))
        zips = {}
        for b in filter(None, ns.bins.split(",")):
            z = os.path.join(W, "bins", b + ".zip")
            zips[b] = (z, ex.submit(fetch, BINS[b], z))
        binargs = []
        for b, (z, fut) in zips.items():
            log.append("bin %s: %s" % (b, fut.result()))
            d = os.path.join(W, "bins", b)
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(d)
                exe = None
                for root, _, fs in os.walk(d):
                    if "llama-bench.exe" in fs or "llama-server.exe" in fs:
                        exe = root
                        break
                if exe:
                    binargs.append("--bin=%s=%s" % (b, exe))
                    log.append("bin %s dir %s" % (b, exe))
                else:
                    log.append("bin %s: no llama exe in the zip" % b)
            except Exception as e:  # noqa: BLE001
                log.append("bin %s unzip failed: %r" % (b, e))
        # orocm_sys: the shipped ROCm bin without its bundled HIP runtime, so Windows loads the driver's System32 copy
        for ba in list(binargs):
            if ba.startswith("--bin=orocm="):
                src = ba.split("=", 2)[2]
                dst = os.path.join(W, "bins", "orocm_sys")
                shutil.copytree(src, dst, dirs_exist_ok=True)
                for dll in ("amdhip64_7.dll", "amd_comgr.dll"):
                    try:
                        os.remove(os.path.join(dst, dll))
                    except OSError:
                        pass
                binargs.append("--bin=orocm_sys=" + dst)
                sysdir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
                log.append("system32 hip dlls: %s" % [f for f in os.listdir(sysdir) if f.lower().startswith(("amdhip", "amd_comgr"))])
        for j in jobs:
            log.append(j.result())
    for m in filter(None, ns.models.split(",")):
        for fn, size in MODELS[m][1]:
            p = os.path.join(W, "models", fn)
            got = os.path.getsize(p) if os.path.exists(p) else -1
            log.append("model %s size %d want %d %s" % (fn, got, size, "OK" if got == size else "MISMATCH"))
    for ba in binargs:
        d = ba.split("=", 2)[2]
        try:
            r = subprocess.run([os.path.join(d, "llama-server.exe"), "--list-devices"], capture_output=True, timeout=120, cwd=d)
            log.append("devices %s:\n%s" % (ba, (r.stdout + r.stderr).decode("utf-8", "replace")[-1500:]))
        except Exception as e:  # noqa: BLE001
            log.append("devices %s failed %r" % (ba, e))
    with open(os.path.join(W, "binargs.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(binargs) + "\n")
    with open(os.path.join(W, "vars.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(vars_) + "\n")
    with open(os.path.join(out, "prep.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
