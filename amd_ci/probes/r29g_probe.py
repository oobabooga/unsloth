#!/usr/bin/env python3
"""ggml Vulkan matmul: builds the arms (or takes the test builds) and times them on this machine. Base state only."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r29g"; ORDER = "ACDDCA"; REV = "d5245ace27"; SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "sum": []}
    def save(): out.write_text(json.dumps(rec, indent=1))
    def say(x): rec["sum"].append(x); print(x, flush=True); save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(os.environ["RUNNER_TEMP"]) / "r29g"; shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); art = out.parent / "r29g"; art.mkdir(exist_ok=True); env = {k: v for k, v in os.environ.items() if "TOKEN" not in k}
    def run(c, limit=1800, **e):
        q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd=W, env=dict(env, **e), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=limit)
        if q.returncode: raise RuntimeError(f"rc {q.returncode}: {c[:200]}\n{q.stdout[-2500:]}")
        return q.stdout
    try:
        for f in H.iterdir(): shutil.copy(f, W / f.name)
        U = "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r29g-bins/"; need = []
        for k in sorted(set(ORDER)):
            q = subprocess.run(["bash", "-c", f"curl -fsSL -o {k}.tgz {U}r29g_{k}.tgz && tar -xzf {k}.tgz"], cwd=W, env=env)
            if q.returncode: need.append(k)
        say(f"to build here: {need} cores {os.cpu_count()}"); t0 = time.time()
        if need:
            run(f"curl -fsSL --retry 3 -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv v; v/bin/pip install -q ninja cmake; git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {REV}; git submodule update -q --init --depth 1 ggml; cd ggml; for p in ../scripts/unsloth/ggml-patches/*.patch; do git apply $p; done; git add -A; git -c user.name=x -c user.email=x@x commit -qm p"); say(f"setup {time.time() - t0:.0f} s")
            S = str(W / "sdk/x86_64"); e = dict(PATH=f"{W}/v/bin:{S}/bin:" + env["PATH"], VULKAN_SDK=S); F = "-DGGML_MAX_NAME=160"
            for k in need:
                pt = "true" if k == "A" else f"git apply {W}/{k}.patch"
                run(f"cd f/ggml; git checkout -q .; {pt}; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_VULKAN=ON -DGGML_BUILD_TESTS=ON -DGGML_BUILD_EXAMPLES=OFF -DCMAKE_C_FLAGS={F} -DCMAKE_CXX_FLAGS={F} -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'; cmake --build build --target ggml ggml-vulkan ggml-cpu test-backend-ops; D={W}/r29g_{k}; mkdir -p $D; find build -name '*.so*' -exec cp -L {{}} $D/ ';'; cp $(find build -name test-backend-ops -type f | head -1) $D/; tar -C {W} -czf {art}/r29g_{k}.tgz r29g_{k}", **e)
                say(f"built {k} {time.time() - t0:.0f} s " + hashlib.sha256((W / f"r29g_{k}/libggml-vulkan.so").read_bytes()).hexdigest()[:12])
        q = subprocess.Popen([sys.executable, "-u", str(W / "pod.py"), str(W), ORDER, "cm"], cwd=W, env=dict(env, MM_TOKENS="4096", MM_REPS="5", MM_SECONDS="60"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); tail = []
        for l in q.stdout:
            l = l.rstrip(); tail = (tail + [l])[-40:]
            if l.startswith(('{"mode"', "SAME", "DIFFERS", "OPS", "VERDICT")): say(l)
        if q.wait(): rec["error"] = "\n".join(tail)[-2500:]
        shutil.copytree(W / "out", art / "out", dirs_exist_ok=True)
    except Exception: rec["error"] = traceback.format_exc()[-3500:]; print(rec["error"], flush=True)
    shutil.rmtree(W, ignore_errors=True); save(); return 0
sys.exit(main())
