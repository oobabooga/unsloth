#!/usr/bin/env python3
"""A text encoder with a prompt padded on the left, on ROCm: finite before and after the repair? The engine is built from the public repository. Base state only."""
import argparse, hashlib, json, os, shlex, shutil, threading, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "pad"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "sum": [], "runs": {}, "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "pad"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "pad"; ART.mkdir(exist_ok = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
def note(x): R["sum"].append(str(x)[:900]); print(f"[{time.time() - T0:5.0f}s]", x, flush = True); save()
def run(c, limit = 1800, ok = False, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = W, env = {**ENV, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = limit)
    if q.returncode and not ok: (ART / "failed.log").write_text(q.stdout[-400000:]); raise RuntimeError(f"rc {q.returncode}: {c[:200]}\n{q.stdout[-2500:]}")
    return (q.returncode, q.stdout) if ok else q.stdout
D = W / "m"; D.mkdir(exist_ok = True); ARGV = json.loads((H / "argv.json").read_text())
def fetch(url, n, size, sha, parts = 8):
    f = D / Path(n).name; step = size // parts + 1; t = time.time()
    get = lambda i: run(f"for k in 1 2 3 4 5 6; do curl -fsSL --speed-limit 200000 --speed-time 60 --connect-timeout 30 -r {i * step}-{min(size, (i + 1) * step) - 1} -o {f}.{i} {url}/unsloth/LTX-2.5-GGUF/resolve/main/{n} && exit 0; sleep $((k * 3)); done; exit 1", 4200)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(parts) as pool: list(pool.map(get, range(parts)))
    h = hashlib.sha256()
    with open(f, "wb") as o:
        for i in range(parts):
            q = Path(f"{f}.{i}")
            with open(q, "rb") as g:
                while b := g.read(1 << 24): o.write(b); h.update(b)
            q.unlink()
    if h.hexdigest() != sha: raise RuntimeError(f"{n}: wrong sha256, size {f.stat().st_size} of {size}")
    note(f"{Path(n).name}: {size / 2**20 / (time.time() - t):.0f} MiB/s, sha256 right")
def look(f, name):
    import av, numpy as np
    c = av.open(str(f)); mean, spread, h = [], [], hashlib.sha256()
    for i, x in enumerate(c.decode(video = 0)):
        y = x.to_ndarray(format = "rgb24"); h.update(y.tobytes()); mean.append(round(float(y.mean()), 1)); spread.append(round(float(y.std()), 1))
        if i in (0, 6, 12, 24): x.to_image().save(ART / f"{name}_{i}.png")
    c = av.open(str(f)); s = [x.to_ndarray().astype(np.float64) for x in c.decode(audio = 0)] if c.streams.audio else []; k = 32768.0 if s and max(abs(x).max() for x in s) > 4 else 1.0
    loud = round(float(np.sqrt(np.mean(np.concatenate([x.ravel() for x in s]) ** 2)) / k), 4) if s else None
    return {"frames": len(mean), "mean": mean[::6], "spread": spread[::6], "loud": loud, "video": h.hexdigest()[:16], "broken": max(spread) < 2 or (loud or 0) > 0.8}
def clip(name, base, *flags):
    f = W / f"{name}.avi"; t = time.time(); r = {"name": name, "flags": " ".join(flags)}
    rc, log = run(" ".join(shlex.quote(x.replace("@OUT", str(f)).replace("@D", str(D))) for x in [f"{W}/f/build/bin/sd-cli", *ARGV[base], "--offload-to-cpu", "--vae-tiling", "--temporal-tiling", *flags]), 1200, True, LD_LIBRARY_PATH = f"{W}/f/build/bin:{root}/lib")
    (ART / f"{name}.log").write_text(log[-600000:]); r["rc"] = rc
    if rc == 0: r.update(look(f, name))
    else: r["tail"] = log[-500:]
    r["s"] = round(time.time() - t); R["cells"].append(r); note("RESULT " + json.dumps(r))
try:
    run("python3 -m venv v; v/bin/pip -q install numpy av pillow"); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    import hubpin; url = hubpin.start(); err = []
    def files():
        try:
            for n, (size, sha) in json.loads((H / "files.json").read_text()).items(): fetch(url, n, size, sha)
        except Exception as x: err.append(x)
    loader = threading.Thread(target = files); loader.start()
    run("python3 -m venv b; b/bin/pip install -q ninja cmake; b/bin/pip install -q --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[libraries,devel]==10.1.0' 'rocm-sdk-device-gfx1151==10.1.0'; b/bin/rocm-sdk init"); root = run("b/bin/rocm-sdk path --root").strip().splitlines()[-1]; note(f"ROCm wheels {root}")
    run("git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q 44c00227; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done")
    e = dict(PATH = f"{W}/b/bin:{root}/bin:{root}/lib/llvm/bin:" + ENV["PATH"], HIP_PATH = root, ROCM_PATH = root, HIP_PLATFORM = "amd", HIP_DEVICE_LIB_PATH = f"{root}/lib/llvm/amdgcn/bitcode", LLVM_PATH = f"{root}/lib/llvm", LD_LIBRARY_PATH = f"{root}/lib")
    run(f"cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH={root} -DCMAKE_C_COMPILER={root}/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER={root}/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER={root}/lib/llvm/bin/clang++ -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DSD_HIPBLAS=ON; nice cmake --build build --target sd-cli", 3600, **e); note("engine built")
    folder = Path(root) / "lib/rocblas/library/gfx1151"; note(f"rocBLAS kernels for this chip: {len(list(folder.glob('*'))) if folder.is_dir() else 0} files")
    for side in ("before", "after"):
        if side == "after": run(f"cd f; git apply {H / 'llm.patch'}; nice cmake --build build --target sd-cli", 2400, **e)
        run(f"cd f; {root}/lib/llvm/bin/clang++ -O1 -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include {H / 'test-llm-left-padding.cpp'} -Lbuild/bin -lstable-diffusion -lggml -lggml-base -Wl,-rpath,{W}/f/build/bin -Wl,-rpath,{root}/lib -Wl,--allow-shlib-undefined -o {W}/t_{side}; mkdir -p {W}/w", 900, **e)
        for extra in ({}, {"ROCBLAS_TENSILE_LIBPATH": str(folder)}):
            rc, log = run(f"{W}/t_{side} {W}/w", 900, True, LD_LIBRARY_PATH = f"{W}/f/build/bin:{root}/lib", **extra)
            if "rocBLAS error" not in log: break
            note("rocBLAS error, " + ("again with the folder of this chip" if not extra else "there too"))
        (ART / f"{side}.log").write_text(log[-300000:])
        R["runs"][side] = {"rc": rc, "lines": [l for l in log.splitlines() if l.startswith("RESULT")]}; note(f"{side}: rc {rc}"); [note("   " + l) for l in R["runs"][side]["lines"] or log.splitlines()[-12:]]
        if side == "before":
            loader.join(); note(f"files ready, {len(list(D.iterdir()))}")
            if err: raise err[0]
        clip(f"{side}_studio", "studio", "--flash-attn", "on"); clip(f"{side}_small_flash_off", "small", "--flash-attn", "off")
        if side == "before": clip("before_studio_auto", "studio"); clip("before_te_flash_off", "studio", "--flash-attn", "on,te=off")
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
