#!/usr/bin/env python3
"""A text encoder with a prompt padded on the left, on ROCm: finite before and after the repair? The engine is built from the public repository. Base state only."""
import argparse, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "pad"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "sum": [], "runs": {}}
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
try:
    run("python3 -m venv b; b/bin/pip install -q ninja cmake; b/bin/pip install -q --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[libraries,devel]==10.1.0' 'rocm-sdk-device-gfx1151==10.1.0'; b/bin/rocm-sdk init"); root = run("b/bin/rocm-sdk path --root").strip().splitlines()[-1]; note(f"ROCm wheels {root}")
    run("git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q 44c00227; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done")
    e = dict(PATH = f"{W}/b/bin:{root}/bin:{root}/lib/llvm/bin:" + ENV["PATH"], HIP_PATH = root, ROCM_PATH = root, HIP_PLATFORM = "amd", HIP_DEVICE_LIB_PATH = f"{root}/lib/llvm/amdgcn/bitcode", LLVM_PATH = f"{root}/lib/llvm", LD_LIBRARY_PATH = f"{root}/lib")
    run(f"cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH={root} -DCMAKE_C_COMPILER={root}/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER={root}/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER={root}/lib/llvm/bin/clang++ -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DSD_BUILD_EXAMPLES=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DSD_HIPBLAS=ON; nice cmake --build build", 3600, **e); note("engine built")
    # rocBLAS looks for its kernels beside the development files, but the wheels keep them in another package.
    note("rocBLAS folders: " + run("find -L b/lib -type d -path '*rocblas/library' | head -5; find -L b/lib -iname '*Tensile*gfx1151*' | head -3").strip().replace(chr(10), " | "))
    files = sorted(Path(f"{W}/b/lib").glob("python3*/site-packages/**/rocblas/library/TensileLibrary*"), key = lambda f: ("gfx1151" not in f.name and f.suffix != ".dat")); tensile = str(files[0].parent) if files else ""; note(f"rocBLAS kernels: {len(files)} files, {tensile or 'NONE'}, for gfx1151: {sum('gfx1151' in f.name for f in files)}")
    if not files: raise RuntimeError("no rocBLAS kernels in the wheels")
    for side in ("before", "after"):
        if side == "after": run(f"cd f; git apply {H / 'llm.patch'}; nice cmake --build build", 2400, **e)
        run(f"cd f; {root}/lib/llvm/bin/clang++ -O1 -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include {H / 'test-llm-left-padding.cpp'} -Lbuild/bin -lstable-diffusion -lggml -lggml-base -Wl,-rpath,{W}/f/build/bin -Wl,-rpath,{root}/lib -Wl,--allow-shlib-undefined -o {W}/t_{side}; mkdir -p {W}/w", 900, **e)
        rc, log = run(f"{W}/t_{side} {W}/w", 900, True, LD_LIBRARY_PATH = f"{W}/f/build/bin:{root}/lib", **({"ROCBLAS_TENSILE_LIBPATH": tensile} if tensile else {})); (ART / f"{side}.log").write_text(log[-300000:])
        R["runs"][side] = {"rc": rc, "lines": [l for l in log.splitlines() if l.startswith("RESULT")]}; note(f"{side}: rc {rc}"); [note("   " + l) for l in R["runs"][side]["lines"] or log.splitlines()[-12:]]
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
