#!/usr/bin/env python3
"""ggml CPU alderlake variant (AVX-VNNI, no AVX-512) with and without patch 0084, one host, base state only.
ops: mul_mat output bits + best time per shape in the repack buffer. e2e: FLUX.3 klein Q4_K_M 512, 4 steps, A B B A x2, PNG hashes."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, traceback, venv
from pathlib import Path
ME = Path(__file__).resolve().parent
SHA = "1cffa3d4"
CLEAN = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}


def main():
    p = argparse.ArgumentParser()
    for x in ("--state", "--checkout", "--out"): p.add_argument(x, required=True)
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state}
    def save(): out.write_text(json.dumps(rec, indent=1, default=str))
    save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "avxv"; W.mkdir(parents=True, exist_ok=True); art = out.parent / "avxv"; art.mkdir(exist_ok=True)
    try:
        ci = Path("/proc/cpuinfo").read_text(); rec["cpu"] = re.search(r"model name\s*:\s*(.*)", ci)[1]; rec["nproc"] = len(os.sched_getaffinity(0))
        rec["isa"] = [f for f in ("avx2", "avx_vnni", "avx512f", "avx512_vnni") if re.search(rf"\b{f}\b", ci)]; rec["load"] = os.getloadavg(); save()
        v = W / "venv"; env = dict(CLEAN)
        if not v.exists():
            if shutil.which("uv"): subprocess.run(["uv", "venv", "-q", str(v)], check=True); pip = ["uv", "pip", "install", "-q", "--python", str(v / "bin/python")]
            else: venv.create(v, with_pip=True); pip = [str(v / "bin/python"), "-m", "pip", "install", "-q"]
            subprocess.run(pip + ["cmake<4", "ninja", "huggingface_hub"], check=True)
        env["PATH"] = f"{v/'bin'}:" + env["PATH"]

        def sh(c, name, cwd=W):
            t = time.time(); r = subprocess.run(["bash", "-c", "set -o pipefail; " + c], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (art / f"{name}.log").write_text(r.stdout[-40000:]); rec[f"t_{name}"] = round(time.time() - t, 1); save()
            if r.returncode: raise RuntimeError(f"{name}: " + r.stdout[-1500:])
            return r.stdout
        rec["cc"] = sh("cc --version | head -1; c++ --version | head -1", "cc").split("\n")[:2]
        if not (W / "fk").exists():
            sh(f"git clone -q https://github.com/unslothai/stable-diffusion.cpp fk && cd fk && git checkout -q {SHA} && git submodule update --init --recursive ggml && git submodule update --init --depth 1 thirdparty/cutlass"
               " && for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done", "src")
        cfg = ("cmake -S fk -B b -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF"
               " -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON")
        sh(f"{cfg} && cmake --build b --target sd-cli ggml-cpu-alderlake ggml-cpu-haswell ggml-cpu-zen4", "build_base")
        sh(f"c++ -O2 -std=c++17 -Ifk/ggml/include {ME/'mmbench_repack.cpp'} -o b/bin/mmbench -Lb/bin -lggml -lggml-base -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,b/bin", "mmbench")

        def mk(name, libs):
            d = W / name; shutil.rmtree(d, ignore_errors=True); shutil.copytree(W / "b/bin", d, symlinks=True)
            for f in d.glob("libggml-cpu-*.so"):
                if f.name not in libs: f.unlink()
            return d
        al = "libggml-cpu-alderlake.so"; dirs = {"A": mk("A", [al]), "H": mk("H", ["libggml-cpu-haswell.so"]), "Z": mk("Z", ["libggml-cpu-zen4.so"])}
        sh(f"git -C fk/ggml apply {ME.parent/'patches/0084-ggml-cpu-avxvnni-q4-k-repack-gemm.patch'} && cmake --build b --target ggml-cpu-alderlake", "build_head")
        dirs["B"] = mk("B", [al]); rec["lib_sha"] = {k: hashlib.sha256((dirs[k] / al).read_bytes()).hexdigest()[:12] for k in "AB"}

        def E(d, tiled): return dict(env, LD_LIBRARY_PATH=str(d), GGML_CPU_TILED_OVER_REPACK=str(tiled))
        ARMS = {"A": (dirs["A"], 0), "B": (dirs["B"], 0), "T": (dirs["A"], 1), "H": (dirs["H"], 0), "Z": (dirs["Z"], 1)}
        ops = rec["ops"] = []
        for K, N, M in [(256, 8, 4), (256, 16, 16), (512, 64, 20), (512, 24, 1), (768, 40, 3), (1024, 128, 17), (1280, 64, 63), (3072, 256, 33), (3072, 3072, 1024), (3072, 9216, 1024), (3840, 10240, 1024)]:
            for nt in ((1, 8) if N < 3000 else (8,)):
                row = {"K": K, "N": N, "M": M, "nt": nt}
                for r in range(2 if N < 3000 else 3):
                    for k in ("ABTH" if r % 2 == 0 else "HTBA"):
                        d, t = ARMS[k]; o = subprocess.run([str(d / "mmbench"), str(nt), "5" if N < 3000 else "7", "q4_K", str(K), str(N), str(M)], env=E(d, t), capture_output=True, text=True, cwd=d)
                        m = re.search(r"best ([0-9.]+) s", o.stdout); b = re.search(r"bits (\w+)", o.stdout); w = re.search(r"weight buffer (\w+)", o.stdout)
                        row.setdefault(k, []).append((float(m[1]) if m else None, b[1] if b else (o.stdout + o.stderr)[-200:], w[1] if w else None))
                ops.append(row); save()
        dl = sh("python - <<'P'\nfrom huggingface_hub import hf_hub_download as d\nfor r,f in [('unsloth/flux-3-image-klein-GGUF','flux-3-image-klein-Q4_K_M.gguf'),('unsloth/Qwen3-VL-4B-Instruct-GGUF','Qwen3-VL-4B-Instruct-Q8_0.gguf'),('unsloth/flux-3-image-klein-FP8','vae/diffusion_pytorch_model.safetensors')]: print('FILE',d(r,f,token=False))\nP", "dl")
        f = [x.split(" ", 1)[1] for x in dl.splitlines() if x.startswith("FILE")]
        e2e = rec["e2e"] = []
        for i, k in enumerate("ABBAABBATTHZ"):
            d, t = ARMS[k]; o = art / f"e_{i}{k}.png"
            c = [str(d / "sd-cli"), "--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", "4", "--sampling-method", "euler", "--flow-shift", "16", "-W", "512", "-H", "512", "-s", "42",
                 "--threads", "8", "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v"]
            t0 = time.time(); r = subprocess.run(c, env=E(d, t), capture_output=True, text=True, cwd=d); w = time.time() - t0; x = r.stdout + r.stderr
            g = lambda q: (lambda m: float(m[1]) if m else None)(re.search(q, x))
            e2e.append({"arm": k, "rc": r.returncode, "wall_s": round(w, 2), "te": g(r"get_learned_condition completed, taking ([0-9.]+)"), "sampling": g(r"\] sampling completed, taking ([0-9.]+)"),
                        "vae": g(r"decode_first_stage completed, taking ([0-9.]+)"), "png": hashlib.sha256(o.read_bytes()).hexdigest()[:16] if o.exists() else x[-600:], "load": os.getloadavg()[0],
                        "variant": re.findall(r"libggml-cpu-\w+", x)[:1]}); save()
            if i > 2 and o.exists() and k in "AB": o.unlink()
    except Exception: rec["error"] = traceback.format_exc()[-2500:]
    save(); print(json.dumps(rec, default=str)[:6000]); return 0


if __name__ == "__main__": sys.exit(main())
