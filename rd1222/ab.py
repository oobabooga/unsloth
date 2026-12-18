"""A/B for RD-1222: Studio main vs main + the carve-out credit, on a Strix Halo with a BIOS carve-out.

Usage: ab.py <work_dir> <target_available_gib> [--legs main,fix,main,fix]
Public inputs only, no token: unslothai/unsloth at MAIN_SHA (+ fix.patch), the unslothai/llama.cpp
release b13171-mix-8dc11a8 Vulkan asset (sha256 from the release), and unsloth/Qwen4-35B-A3B-GGUF
UD-Q4_K_XL at a pinned revision (sha256 = LFS oid).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
MAIN_SHA = "d4f87463593535ea580d42b7de880d5fb5a1b8dc"
TAG = "b13171-mix-8dc11a8"
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
ASSET = {
    "linux": ("app-b13171-mix-8dc11a8-linux-x64-vulkan.tar.gz", "95b61ca2068f6572032018b0ac28f068f73b533c2973a4fb20bd675f1e115fc4"),
    "windows": ("app-b13171-mix-8dc11a8-windows-x64-vulkan.zip", "f979bee6d93c58842e2b2e7733e0fbe7c21e5f6ea3faa15eeae056aa816930b2"),
}
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
SHARDS = [
    ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
    ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
]
T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)


def log(*a):
    print(time.strftime("%H:%M:%S"), "[%5.0fs]" % (time.time() - T0), *a, flush = True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have " + os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok = True)
    last = None
    for _ in range(5):
        try:
            h = hashlib.sha256()
            n = 0
            t = time.time()
            req = urllib.request.Request(url, headers = {"User-Agent": "ab-fetch/1.0"})
            with urllib.request.urlopen(req, timeout = 120) as r, open(dest, "wb") as o:
                for blk in iter(lambda: r.read(16 << 20), b""):
                    o.write(blk)
                    h.update(blk)
                    n += len(blk)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s" % h.hexdigest()
                continue
            open(dest + ".ok", "w").close()
            return "SHA_OK %s (%.2f GB in %.0f s)" % (os.path.basename(dest), n / 1e9, time.time() - t)
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e)
            time.sleep(10)
    raise RuntimeError("download failed %s: %s" % (url, last))


def sh(argv, cwd = None):
    log("$", " ".join(argv))
    r = subprocess.run(argv, cwd = cwd, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    if r.returncode != 0:
        raise RuntimeError("%s -> %d\n%s\n%s" % (argv, r.returncode, r.stdout[-2000:], r.stderr[-2000:]))
    return r.stdout


def states(work):
    root = os.path.join(work, "states")
    mdir = os.path.join(root, "main")
    if not os.path.isdir(os.path.join(mdir, "studio", "backend")):
        os.makedirs(mdir, exist_ok = True)
        sh(["git", "init", "-q"], mdir)
        sh(["git", "config", "core.autocrlf", "false"], mdir)
        sh(["git", "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", MAIN_SHA], mdir)
        sh(["git", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"], mdir)
    fdir = os.path.join(root, "fix")
    if not os.path.isdir(os.path.join(fdir, "studio", "backend")):
        shutil.copytree(mdir, fdir, symlinks = True)
        sh(["git", "apply", "--verbose", os.path.join(HERE, "fix.patch")], fdir)
    log("main HEAD", sh(["git", "rev-parse", "HEAD"], mdir).strip())
    log("fix diff", sh(["git", "diff", "--stat"], fdir).strip().replace("\n", " | "))
    return {"main": os.path.join(mdir, "studio", "backend"), "fix": os.path.join(fdir, "studio", "backend")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("target_gib", type = float)
    ap.add_argument("--legs", default = "main,fix,main,fix")
    ap.add_argument("--fake-host", default = "", help = "TOTAL_MIB,AVAIL_MIB Studio reads instead of the real host")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    out = os.path.join(work, "out")
    os.makedirs(out, exist_ok = True)
    osn = "windows" if WIN else "linux"
    summary = {"os": osn, "main_sha": MAIN_SHA, "llama_tag": TAG, "model": "%s@%s UD-Q4_K_XL" % (REPO, REV), "legs": []}

    st = states(work)
    asset, asha = ASSET[osn]
    arc = os.path.join(work, "dl", asset)
    log(fetch(REL + asset, arc, asha))
    bdir = os.path.join(work, "llama")
    if not os.path.isdir(bdir):
        os.makedirs(bdir)
        (zipfile.ZipFile(arc).extractall if arc.endswith(".zip") else tarfile.open(arc).extractall)(bdir)
    server = next(os.path.join(r, "llama-server" + EXE) for r, _, fs in os.walk(bdir) if "llama-server" + EXE in fs)
    log("llama-server", server)
    mdir = os.path.join(work, "models")
    gguf = os.environ.get("RD_LOCAL_GGUF")  # local dry run only
    if not gguf:
        for fn, sha in SHARDS:
            log(fetch("https://huggingface.co/%s/resolve/%s/%s" % (REPO, REV, fn), os.path.join(mdir, fn), sha))
        gguf = os.path.join(mdir, SHARDS[0][0])

    env = dict(os.environ)
    env["LLAMA_SERVER_PATH"] = server
    sdir = os.path.dirname(server)
    if WIN:
        env["PATH"] = sdir + os.pathsep + env.get("PATH", "")
    else:
        env["LD_LIBRARY_PATH"] = sdir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONUTF8"] = "1"
    if a.fake_host:
        env["RD_FAKE_TOTAL_MIB"], env["RD_FAKE_AVAIL_MIB"] = a.fake_host.split(",")
        summary["simulated_host"] = a.fake_host

    summary["ballast"] = []
    bal = None
    try:
        for i, side in enumerate(a.legs.split(",")):
            tag = "%d-%s" % (i, side)
            # A fresh ballast per leg: swap can take the previous one's pages, which would hand later
            # legs more available RAM than the first.
            ready = os.path.join(out, "ballast-%s.json" % tag)
            if a.target_gib <= 0:
                with open(ready, "w", encoding = "utf-8") as f:
                    json.dump({"status": "OFF"}, f)
            bal = None if a.target_gib <= 0 else subprocess.Popen([sys.executable, os.path.join(HERE, "ballast.py"), str(a.target_gib), ready])
            for _ in range(900):
                if os.path.exists(ready) or (bal is not None and bal.poll() is not None):
                    break
                time.sleep(1)
            time.sleep(2)
            binfo = None
            if os.path.exists(ready):
                with open(ready, encoding = "utf-8") as f:
                    binfo = json.load(f)
            summary["ballast"].append(binfo)
            log("ballast", tag, binfo)
            lj = os.path.join(out, "leg-%s.json" % tag)
            lo = os.path.join(out, "leg-%s.log" % tag)
            log("LEG", tag)
            with open(lo, "w", encoding = "utf-8") as f:
                subprocess.run(
                    [sys.executable, "-u", os.path.join(HERE, "leg.py"), st[side], gguf, lj, os.path.join(work, "home-" + tag)],
                    stdout = f, stderr = subprocess.STDOUT, env = env, timeout = 2400,
                )
            with open(lo, encoding = "utf-8", errors = "replace") as f:
                text = f.read()
            res = {}
            if os.path.exists(lj):
                with open(lj, encoding = "utf-8") as f:
                    res = json.load(f)
            starts = re.findall(r"Starting llama-server: ([^\n]+)", text)
            argv = starts[-1].split() if starts else []

            def flag(name):
                return argv[argv.index(name) + 1] if name in argv else None

            res["side"] = side
            res["tag"] = tag
            res["argv_tail"] = " ".join(t for t in argv[2:] if "api-key" not in t and "/" not in t and "\\" not in t)
            res["fit_target"] = flag("--fit-target")
            res["ctx_flag"] = flag("-c")
            res["parallel"] = flag("--parallel")
            res["vk_detected"] = (re.findall(r"Vulkan GPU memory detected: ([^\n]+)", text) or [None])[-1]
            res["igpu_reserve"] = (re.findall(r"(Vulkan device VK0 is an integrated GPU[^\n]+)", text) or [None])[-1]
            for p in res.get("server_logs") or []:
                dst = os.path.join(out, "server-%s-%s" % (tag, os.path.basename(p)))
                shutil.copy(p, dst)
            res["ballast"] = binfo
            summary["legs"].append(res)
            if bal is not None:
                bal.kill()
                bal.wait()
            bal = None
            time.sleep(5)
            g = [x.get("predicted_per_second") for x in res.get("gens") or [] if x.get("predicted_per_second")]
            log(
                "RESULT", tag, "ok", res.get("load_ok"), "fit-target", res["fit_target"], "ctx", res["ctx_flag"],
                "offloaded", res.get("offloaded"), "gpu MiB", res.get("gpu_model_mib"), "host MiB", res.get("host_model_mib"),
                "tok/s", g, "avail before", (res.get("host_before") or {}).get("available_mib"),
            )
    finally:
        if bal is not None:
            bal.kill()
    with open(os.path.join(out, "summary.json"), "w", encoding = "utf-8") as f:
        json.dump(summary, f, indent = 1)
    rows = ["| leg | --fit-target MiB | -c | layers on GPU | GPU weights MiB | host weights MiB | decode tok/s | avail RAM at load MiB |", "|---|---|---|---|---|---|---|---|"]
    for r in summary["legs"]:
        g = [x.get("predicted_per_second") for x in r.get("gens") or [] if x.get("predicted_per_second")]
        off = "/".join(r["offloaded"]) if r.get("offloaded") else None
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["tag"], r.get("fit_target"), r.get("ctx_flag"), off, r.get("gpu_model_mib"),
            r.get("host_model_mib"), ("%.1f" % g[-1]) if g else None,
            (r.get("host_before") or {}).get("available_mib")))
    md = "\n".join(rows)
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding = "utf-8") as f:
        f.write(md + "\n\nballast: %s\n\nvk: %s\n" % (summary.get("ballast"), [r.get("vk_detected") for r in summary["legs"]]))
    print(md, flush = True)


if __name__ == "__main__":
    main()
