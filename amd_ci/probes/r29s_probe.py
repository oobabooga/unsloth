#!/usr/bin/env python3
"""ggml Vulkan on this machine's driver, cooperative matrix off: an attention shader variant and the Q2_K matmul variant. Builds the libraries itself. Base state only."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r29s"; REV = "4d67e5edbff"; SDK = "1.4.328.1"; WIN = os.name == "nt"; ARMS = "NMP"
LSHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"; WSHA = "a8675df6d538079c2a719a9373994948091db785b48f142e024254e76348d16c"; MSHA = "3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797"; MV = "20261215"
OFF = {"GGML_VK_DISABLE_COOPMAT": "1", "GGML_VK_DISABLE_COOPMAT2": "1"}; TUNE = {"GGML_VK_FA_FORCE": "1"}; X = ".exe" if WIN else ""
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "sum": []}
    def save(): out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    def say(x): rec["sum"].append(x); print(x, flush=True); save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(os.environ["RUNNER_TEMP"]) / "r29s"; shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True, exist_ok=True); art = out.parent / "r29s"; art.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and not k.startswith("GGML_VK_")}; env["PYTHONIOENCODING"] = "utf-8"; t0 = time.time()
    def run(c, cwd=W, limit=1500, ok=False, **e):
        q = subprocess.run([str(x) for x in c], cwd=cwd, env=dict(env, **e), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=limit)
        if q.returncode and not ok: raise RuntimeError(f"rc {q.returncode}: {' '.join(map(str, c))[:300]}\n{q.stdout[-2800:]}")
        return q.returncode, q.stdout
    def get(u, f, sha):
        run(["curl", "-fsSL", "--retry", "3", "-o", W / f, u]); assert hashlib.sha256((W / f).read_bytes()).hexdigest() == sha, f
    try:
        for f in H.iterdir():
            t = f.read_bytes()
            if WIN and f.suffix == ".py": t = t.replace(b"libggml-base.so.0", b"ggml-base.dll").replace(b"libggml.so.0", b"ggml.dll").replace(b"so, d, out = sys.argv[1:4];", b"so, d, out = sys.argv[1:4]; os.add_dll_directory(d);")
            (W / f.name).write_bytes(t)
        venv = W / "v"; run([sys.executable, "-m", "venv", venv]); vb = venv / ("Scripts" if WIN else "bin"); run([vb / f"python{X}", "-m", "pip", "install", "-q", "ninja", "cmake"]); path = [str(vb)]; cc = []
        if WIN:
            get(f"https://sdk.lunarg.com/sdk/download/{SDK}/windows/vulkansdk-windows-X64-{SDK}.exe", "sdk.exe", WSHA); sdk = W / "sdk"
            run([W / "sdk.exe", "--root", sdk, "--accept-licenses", "--default-answer", "--confirm-command", "install", "copy_only=1"]); path.append(str(sdk / "Bin"))
            get(f"https://github.com/mstorsjo/llvm-mingw/releases/download/{MV}/llvm-mingw-{MV}-ucrt-x86_64.zip", "m.zip", MSHA); zipfile.ZipFile(W / "m.zip").extractall(W); m = W / f"llvm-mingw-{MV}-ucrt-x86_64"; path.append(str(m / "bin")); cc = ["-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++", "-DGGML_OPENMP=OFF"]
        else:
            get(f"https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz", "s.tar.xz", LSHA); sdk = W / "sdk"; sdk.mkdir(); run(["tar", "-xJf", W / "s.tar.xz", "-C", sdk, "--strip-components=1"]); sdk = sdk / "x86_64"; path.append(str(sdk / "bin")); cc = ["-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN"]
        env["PATH"] = os.pathsep.join(path + [env["PATH"]]); env["VULKAN_SDK"] = str(sdk); g = ["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true"]; F = W / "f"; G = F / "ggml"
        run(g + ["clone", "-q", "--no-checkout", "https://github.com/unslothai/stable-diffusion.cpp", F]); run(g + ["config", "core.autocrlf", "false"], F); run(g + ["checkout", "-q", REV], F); run(g + ["submodule", "update", "-q", "--init", "--depth", "1", "ggml"], F); run(g + ["config", "core.autocrlf", "false"], G)
        for q in sorted((F / "scripts/unsloth/ggml-patches").glob("*.patch")): run(g + ["apply", q], G)
        say(f"setup {time.time() - t0:.0f} s"); D = {}; cm = shutil.which("cmake", path=env["PATH"])
        for k in ARMS:
            for f in {"N": ("E", "K", "N"), "M": ("M",), "P": ("P",)}[k]: run(g + ["apply", W / f"{f}.patch"], G)
            fl = "-DGGML_MAX_NAME=160"; B = W / "b"
            if not (B / "build.ninja").exists(): run([cm, "-G", "Ninja", "-S", G, "-B", B, "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DGGML_BMI2=ON", "-DGGML_VULKAN=ON", "-DGGML_BUILD_TESTS=ON", "-DGGML_BUILD_EXAMPLES=OFF", f"-DCMAKE_C_FLAGS={fl}", f"-DCMAKE_CXX_FLAGS={fl}", *cc])
            run([cm, "--build", B, "--target", "ggml", "ggml-vulkan", "ggml-cpu", "test-backend-ops"]); d = D[k] = W / f"r29s_{k}"; d.mkdir()
            for f in B.rglob("*"):
                if f.is_file() and (f.name.startswith("test-backend-ops") and f.suffix in ("", ".exe") or f.suffix == ".dll" or ".so" in f.name): shutil.copy(f, d / f.name.removeprefix("lib") if WIN else d / f.name)
            if WIN: [shutil.copy(f, d) for f in (m / "bin").glob("lib*.dll") if f.name in ("libc++.dll", "libunwind.dll", "libwinpthread-1.dll")]
            shutil.make_archive(str(art / f"r29s_{k}"), "zip" if WIN else "gztar", W, d.name); say(f"built {k} {time.time() - t0:.0f} s {sorted(x.name for x in d.iterdir())}")
        def ops(k, op, what, e):
            d = D[k]; t = time.time(); rc, o = run([d / f"test-backend-ops{X}", "test", "-o", op] + what, d, 900, True, **OFF, **e, LD_LIBRARY_PATH=str(d)); (art / f"ops_{k}_{op[:8]}_{'tune' if e else 'plain'}.log").write_text(o, encoding="utf-8")
            say(f"OPS {k} {op} {'tune' if e else 'plain'} rc {rc} {time.time() - t:.0f} s OK {o.count('OK')} FAIL {o.count('FAIL')} {[x.strip() for x in o.splitlines() if 'tests passed' in x]}"); return rc == 0
        def tm(k, kit, tag, *more, **e):
            d = D[k]; j = art / f"{tag}.json"; v = d / ("ggml-vulkan.dll" if WIN else "libggml-vulkan.so"); rc, o = run([sys.executable, W / kit, v, d, j, *more], W, 400, True, **OFF, **e, LD_LIBRARY_PATH=str(d), MM_SECONDS="60", MM_REPS="4")
            dev = [x[-200:] for x in o.splitlines() if "matrix cores" in x][:1]; r = json.loads(j.read_text()) if j.exists() else {}; say(f"ARM {tag} rc {rc} {dev} " + json.dumps({x: r[x] for x in ("block_ms", "min_ms", "median_ms", "sha", "finite") if x in r}) + ("" if rc == 0 else o[-900:])); return rc == 0
        if not WIN:
            for n in ("ggml-base", "ggml"):
                for d in D.values():
                    if not (d / f"lib{n}.so.0").exists(): (d / f"lib{n}.so.0").symlink_to(d / f"lib{n}.so")
        import array
        def err(k, tag, *more, **e):
            d = D[k]; v = d / ("ggml-vulkan.dll" if WIN else "libggml-vulkan.so"); rc, o = run([sys.executable, W / "err.py", v, d, W / f"{tag}.json", *more], W, 300, True, **OFF, **e, LD_LIBRARY_PATH=str(d), ERR_KV="1536,1547,6144,24576"); say(f"ERR {tag} rc {rc} " + ("" if rc == 0 else o[-600:])); return rc == 0
        t = lambda x: {"GGML_VK_FA_TUNE": x}; R8, R16 = t("32,64,8,32,2,8,0,1,0"), t("32,128,16,32,4,8,0,1,0")
        J = [("plain", "N", {}), ("rdna2_today", "N", t("64,256,8,32,1,8,0,0,30")), ("new", "N", TUNE), ("blocks", "P", TUNE), ("r8_blocks", "P", R8), ("r16_blocks", "P", R16), ("r8_sum32", "M", R8), ("r16_sum32", "M", R16), ("r8", "N", R8)]
        good = ops("P", "FLASH_ATTN_EXT", [], TUNE)
        for t, k, e in J: good &= tm(k, "fa.py", f"fa_{t}", **e); good &= err(k, t, **e)
        good &= err("N", "ordinary", "ordinary")
        for kv in (1536, 1547, 6144, 24576):
            x = {t: array.array("f", (W / f"{t}.{kv}.bin").read_bytes()) for t in [y[0] for y in J] + ["ordinary"]}; q = x["ordinary"]; z = sum(v * v for v in q)
            say(f"ERROR {kv} " + str({t: f"{sum((a - b) ** 2 for a, b in zip(x[t], q)) / z:.2e}" for t in x if t != "ordinary"})); good &= x["blocks"] != x["new"]
        say("VERDICT ran" if good else "VERDICT bad")
    except Exception: rec["error"] = traceback.format_exc()[-4000:]; print(rec["error"], flush=True)
    for f in art.glob("*.bin"): f.unlink()
    shutil.rmtree(W, ignore_errors=True); save(); return 0
sys.exit(main())
