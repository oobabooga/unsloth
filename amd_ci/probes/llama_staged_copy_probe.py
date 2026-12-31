#!/usr/bin/env python3
"""Probe: ROCm tests of the llama.cpp pinned copy (#1106, #1143) and of top-k (#1091) in this checkout.
At `base` the two files are taken from before the fixes; the tests are those of the head in both states."""
import argparse, json, os, re, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--head", required=True)
ap.add_argument("--therock", default="10.2.0a20261003")
a = ap.parse_args()
root = Path(os.environ.get("AMD_CI_WORK") or a.out.parent)
src, rock = a.checkout, root / "therock"
obs = {"state": a.state, "runs": []}


def sh(cmd, env=None, timeout=3600):
    r = subprocess.run(cmd, shell=True, cwd=src, env=env, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return r.returncode, r.stdout


def need(cmd, env=None):
    rc, out = sh(cmd, env)
    if rc != 0:
        obs["build_error"] = {"cmd": cmd, "tail": "\n".join([x for x in out.splitlines() if "error" in x.lower()][-8:] + out.splitlines()[-12:])}
        a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
        sys.exit(0)
    return out


if not (rock / ".done").exists():
    rock.mkdir(parents=True, exist_ok=True)
    url = f"https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-{a.therock}.tar.gz"
    with urllib.request.urlopen(url, timeout=1800) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        t.extractall(rock, filter="tar")
    (rock / ".done").write_text("")
tools = root / "tools"
if not tools.exists():
    subprocess.run([sys.executable, "-m", "venv", str(tools)], check=True)
    subprocess.run([str(tools / "bin/pip"), "-q", "install", "cmake", "ninja"], check=True)
env = dict(os.environ, HIP_PATH=str(rock), ROCM_PATH=str(rock), HIP_PLATFORM="amd", HIPCXX=str(rock / "lib/llvm/bin/clang++"),
           PATH=f"{tools}/bin:{rock}/bin:{os.environ['PATH']}", LD_LIBRARY_PATH=f"{rock}/lib:{rock}/lib/llvm/lib")
need(f"git fetch -q https://github.com/unslothai/llama.cpp {a.head} && git checkout -q {a.head} -- tests/test-staged-copy.cpp tests/test-top-k-order.cpp")
if a.state == "base":
    for full, f in (("fd3ce91c0c83ee8f8c0ab8bd2594f4c8df2652eb", "top-k.cu"), ("8d54f8b6f633dde774fd50398a3136eac559c7ab", "staged-copy.cu")):
        need(f"git fetch -q https://github.com/unslothai/llama.cpp {full} && git checkout -q {full} -- ggml/src/ggml-cuda/{f}")
j = min(16, os.cpu_count() or 4)
need("cmake -S . -B b -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_SERVER=OFF "
     f"-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_PREFIX_PATH={rock}", env)
need(f"cmake --build b -j{j} --target test-backend-ops test-top-k-order test-staged-copy test-backend-tensor", env)
shim = Path(__file__).with_name("thread_refuse.c")
need(f"gcc -shared -fPIC -O1 {shim} -o b/refuse.so -ldl", env)
obs["devices"] = [x for x in sh("b/bin/test-backend-ops -o NONE_SUCH 2>&1", env)[1].splitlines() if "ROCm" in x or "gfx" in x][:4]

T = [("topk_order", "", "test-top-k-order"), ("TOP_K", "", "test-backend-ops -b ROCm0 -o TOP_K"), ("INDEXER_TOP_K", "", "test-backend-ops -b ROCm0 -o INDEXER_TOP_K"),
     ("tensor", "GGML_HIP_STAGED_COPY=1", "test-backend-tensor"), ("staged_default", "", "test-staged-copy"),
     ("staged_on", "GGML_HIP_STAGED_COPY=1", "test-staged-copy"), ("staged_off", "GGML_HIP_STAGED_COPY=0", "test-staged-copy"),
     *[(f"refuse_{m}", f"GGML_HIP_STAGED_COPY=1 THREAD_REFUSE={m} LD_PRELOAD=$PWD/b/refuse.so", "test-staged-copy") for m in ("all", "3", "2")]]
for name, e, c in T:
    try:
        rc, out = sh(f"{e} b/bin/{c}", env, 1500)
    except subprocess.TimeoutExpired:
        rc, out = 124, "timeout"
    m = re.search(r": (\d+) failed", out)
    obs["runs"].append({"name": name, "rc": rc, "failed": int(m.group(1)) if m else None, "n_fail_lines": out.count("FAIL"), "tail": out.splitlines()[-5:],
                        "engaged": next((x[-140:] for x in out.splitlines() if "engaged (" in x or "first copy through" in x), None)})
a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
shutil.rmtree(src / "b", ignore_errors=True)
