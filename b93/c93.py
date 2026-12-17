#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""c93.py (o1 r75, row 93 AMD CI gfx1151 Linux HIP, gpu job): stdlib only, no token.
  1. r13h release HIP gfx1151 bundle (b93/assets parts, sha256 checked) = ROCm runtime + stock libs; overlay this run's c93_hip build
  2. Inkling-2-Mini-UD-Q4_K_XL (public, pinned revision, sha256 = LFS oid), wikitext-2 test (sha256)
  3. job93.sh with STUDIO=0 (Studio installs the Vulkan prebuilt on gfx1151, install_llama_prebuilt.py:127 / 10607-10629, so the
     HIP leg is kernel evidence for Linux HIP users, not a Studio-default cell)
  python3 -u c93.py --work W --art PATH/c93_hip.tar.gz
"""
import argparse, glob, hashlib, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REL = ("app-b13171-mix-3671491-linux-x64-rocm-gfx1151.tar.gz", "46682227dc2d9b756cda2f39692b3899863df4ddf068e7b962f4c675c6c8aee9")
MODEL = ("https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf",
         "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3")
WIKI = ("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", "wikitext-2-raw-v1.zip",
        "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); t0 = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b)
            if h.hexdigest() == sha:
                open(dest + ".ok", "w").close(); log("SHA_OK", os.path.basename(dest), "%.0f s" % (time.time() - t0)); return
            last = "sha %s" % h.hexdigest()
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise SystemExit("DL_FAIL %s %s" % (url, last))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--art", required=True)
    ap.add_argument("--rounds", default="3"); a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    # 1. release bundle + overlay
    n, sha = REL; rel = os.path.join(W, "dl", n); os.makedirs(os.path.dirname(rel), exist_ok=True)
    h = hashlib.sha256()
    with open(rel, "wb") as o:
        for p in sorted(glob.glob(os.path.join(HERE, "assets", n + ".part*"))):
            b = open(p, "rb").read(); o.write(b); h.update(b)
    if h.hexdigest() != sha:
        raise SystemExit("release bundle sha mismatch %s" % h.hexdigest())
    d = os.path.join(W, "bins", "c93"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    tarfile.open(rel).extractall(d)
    t = tarfile.open(a.art); rep = []
    for mb in t.getmembers():
        m = mb.name[2:] if mb.name.startswith("./") else mb.name
        if m and not mb.isdir() and os.path.lexists(os.path.join(d, m)):
            os.remove(os.path.join(d, m)); rep.append(m)
    t.extractall(d)
    open(os.path.join(O, "overlay.txt"), "w").write("replaced %d: %s\n" % (len(rep), " ".join(sorted(rep))))
    log("overlay: replaced", len(rep))
    # 2. model + wiki
    fetch(MODEL[0], os.path.join(W, "models", MODEL[1]), MODEL[2])
    fetch(WIKI[0], os.path.join(W, "dl", WIKI[1]), WIKI[2])
    zipfile.ZipFile(os.path.join(W, "dl", WIKI[1])).extractall(os.path.join(W, "wiki"))
    wiki = glob.glob(os.path.join(W, "wiki", "**", "wiki.test.raw"), recursive=True)[0]
    # 3. job (one BADHOST retry after a 10 min cool-down)
    for att in (1, 2):
        out = os.path.join(O, "job" if att == 1 else "job_retry")
        env = dict(os.environ, BIN=d, MDIR=os.path.join(W, "models"), WIKI=wiki, OUT=out, DEV="gfx1151", KIT=HERE, STUDIO="0", ROUNDS=a.rounds)
        rc = subprocess.call(["bash", os.path.join(HERE, "job93.sh")], env=env)
        log("job93 attempt", att, "rc", rc)
        if rc != 4:
            break
        if att == 1:
            time.sleep(600)
    try:
        os.remove(rel)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
