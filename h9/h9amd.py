#!/usr/bin/env python3
"""h9amd.py: ours (unslothai/llama.cpp prebuilt) vs plain upstream ggml-org llama.cpp on one gfx1151 runner (Linux ROCm or
Windows HIP). Stdlib only; no token is used or needed.

Arms (bins): a = ours ROCm/HIP gfx1151 prebuilt, w = ours Vulkan prebuilt, u = upstream's official ROCm 10.0 prebuilt at the
same upstream tag as ours' base, run with the ROCm 10.0.0 runtime it expects (TheRock wheels, the same ones upstream builds
with); if it still lists no device on Linux, upstream built from source at that tag for gfx1151 with the same wheels.
v = upstream's official Vulkan prebuilt (same tag).
Studio's launch is captured plan-only from unsloth main with ROCm torch installed (so Studio enumerates the APU).

  python -u h9amd.py --work DIR --os linux|windows [--rounds 3]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
MODELS = {
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
}
UP_TAG = "b13121"
ROCM_VER = "10.0.0"
ROCM_IDX = "https://stable.repo.amd.com/rocm/whl-next/"
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
MC = os.environ.get("H9_MODEL_CACHE")  # pods: /root/w/models (<repo>/<rev>/<path>); used when the sha matches
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if MC and "/resolve/" in url:
        rel = url.split("/resolve/", 1)[1].split("/", 1)[1]
        for c in glob.glob(os.path.join(MC, "unsloth", "Qwen4-35B-A3B-GGUF", "*", rel)) + glob.glob(os.path.join(MC, "**", os.path.basename(rel)), recursive=True):
            h = hashlib.sha256()
            with open(c, "rb") as f:
                for b in iter(lambda: f.read(64 << 20), b""):
                    h.update(b)
            if h.hexdigest() == sha:
                if not os.path.exists(dest):
                    os.symlink(c, dest)
                return "SHA_OK cached %s %s" % (c, sha[:12])
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s got %s want %s" % (url, h.hexdigest(), sha); continue
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def unpack(arc, dest):
    if arc.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(dest)
    else:
        tarfile.open(arc).extractall(dest)
    return os.path.dirname(next(os.path.join(r, "llama-server" + EXE) for r, _, fs in os.walk(dest) if "llama-server" + EXE in fs))


def env_for(d, extra_dirs=()):
    e = dict(os.environ)
    ds = [d] + [x for x in extra_dirs if x]
    if WIN:
        e["PATH"] = os.pathsep.join(ds + [e.get("PATH", "")])
    else:
        e["LD_LIBRARY_PATH"] = os.pathsep.join(ds + [e.get("LD_LIBRARY_PATH", "")])
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    return e


def probe(name, d, O, extra_dirs=()):
    out = ""
    for args in (["--version"], ["--list-devices"]):
        try:
            r = subprocess.run([os.path.join(d, "llama-server" + EXE)] + args, capture_output=True, text=True, env=env_for(d, extra_dirs),
                               timeout=300, encoding="utf-8", errors="replace")
            out += "$ %s %s (rc %s)\n%s\n" % (name, " ".join(args), r.returncode, (r.stdout + r.stderr)[-2500:])
        except Exception as e:
            out += "$ %s %s: %s\n" % (name, " ".join(args), e)
    open(os.path.join(O, "version_%s.txt" % name), "w", encoding="utf-8").write(out)
    log(out)
    return out


def has_gpu(txt, vk=False):
    return any(t in txt for t in (("Vulkan0",) if vk else ("ROCm0", "HIP0")))


def venv(W, name):
    vd = os.path.join(W, name)
    py = os.path.join(vd, "Scripts" if WIN else "bin", "python" + EXE)
    if not os.path.exists(py):
        if subprocess.run([sys.executable, "-m", "venv", vd], timeout=600).returncode or not os.path.exists(py):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", "virtualenv"], timeout=900)
            subprocess.run([sys.executable, "-m", "virtualenv", "-q", vd], check=True, timeout=900)
        subprocess.run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], timeout=600)
    return vd, py


def pip(py, args, O, tag, timeout=2400):
    # no inherited pip config (an AMD CI runner adds PyPI as an extra index, which then serves the CUDA torch)
    e = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}; e["PIP_CONFIG_FILE"] = os.devnull
    r = subprocess.run([py, "-m", "pip", "install", "--disable-pip-version-check"] + args, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace", env=e)
    open(os.path.join(O, "pip_%s.log" % tag), "a", encoding="utf-8").write("$ %s\nrc %s\n%s\n%s\n" % (args, r.returncode, r.stdout[-6000:], r.stderr[-6000:]))
    log("pip", tag, "rc", r.returncode, r.stderr[-600:] if r.returncode else "")
    return r.returncode == 0


GFX = "gfx1151"


def rocm_runtime(W, O, devel=False):
    """ROCm 10.0.0 runtime from AMD's TheRock wheels (the index upstream's release + self-hosted CI use). Returns lib dirs, root."""
    vd, py = venv(W, "rocm_rt")
    # `rocm-sdk path` needs rocm[devel] (else it errors and prints nothing), and `rocm-sdk init` links the device wheel's
    # kernel files into the tree: upstream's own self-hosted gfx1151 / gfx1201 recipe installs libraries,devel,device-<gfx>.
    extras = ["libraries,devel,device-%s" % GFX, "libraries,devel"]
    ok = False
    for ex in extras:
        if pip(py, ["--index-url", ROCM_IDX, "rocm[%s]==%s" % (ex, ROCM_VER)], O, "rocm_rt"):
            ok = True; break
    if not ok:
        return [], None
    sdk = os.path.join(vd, "Scripts" if WIN else "bin", "rocm-sdk" + EXE)
    ri = subprocess.run([sdk, "init"], capture_output=True, text=True, timeout=1800)
    log("rocm-sdk init rc", ri.returncode, (ri.stdout + ri.stderr)[-800:])
    q = lambda k: subprocess.run([sdk, "path", k], capture_output=True, text=True, timeout=600).stdout.strip()
    root, binp = q("--root"), q("--bin")
    dirs = [binp] if WIN else [x for x in (os.path.join(root, "lib"), os.path.join(root, "lib", "rocm_sysdeps", "lib")) if root and os.path.isdir(x)]
    if not root:  # fallback: the wheel lib dirs holding the HIP runtime and rocBLAS / hipBLAS
        pats = ["amdhip64*.dll", "rocblas.dll", "hipblas.dll", "hipblaslt.dll"] if WIN else ["libamdhip64.so*", "librocblas.so*", "libhipblas.so*", "libhipblaslt.so*"]
        dirs = sorted({os.path.dirname(f) for pt in pats for f in glob.glob(os.path.join(vd, "**", pt), recursive=True)})
    info = "root %s\nbin %s\ndirs %s\n" % (root, binp, dirs)
    try:
        info += "\n".join(sorted(glob.glob(os.path.join(root, "lib", "rocblas", "library", "*%s*" % GFX)))[:10])
    except Exception:
        pass
    open(os.path.join(O, "rocm_rt.txt"), "w", encoding="utf-8").write(info); log("rocm runtime", info)
    return dirs, root


def build_upstream_hip(W, O):
    """Linux fallback: upstream UP_TAG from source, HIP gfx1151, TheRock 10.0.0 devel wheels (upstream's own self-hosted recipe)."""
    dirs, root = rocm_runtime(W, O, devel=True)
    if not root:
        return None, []
    vd, py = venv(W, "rocm_rt")
    pip(py, ["cmake", "ninja"], O, "buildtools")
    vb = os.path.join(vd, "bin")
    src = os.path.join(W, "up_src")
    lg = open(os.path.join(O, "up_build.log"), "w", encoding="utf-8")
    e = dict(os.environ); e["PATH"] = vb + os.pathsep + os.path.join(root, "bin") + os.pathsep + os.path.join(root, "lib", "llvm", "bin") + os.pathsep + e["PATH"]
    e["ROCM_PATH"] = root; e["HIP_PATH"] = root
    cm = subprocess.run([os.path.join(vd, "bin", "rocm-sdk"), "path", "--cmake"], capture_output=True, text=True).stdout.strip()
    steps = [["git", "clone", "-q", "--depth", "1", "--branch", UP_TAG, "https://github.com/ggml-org/llama.cpp", src],
             ["cmake", "-S", src, "-B", src + "/build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_HIP=ON", "-DGPU_TARGETS=%s" % GFX,
              "-DCMAKE_C_COMPILER=%s/lib/llvm/bin/clang" % root, "-DCMAKE_CXX_COMPILER=%s/lib/llvm/bin/clang++" % root,
              "-DCMAKE_HIP_COMPILER=%s/lib/llvm/bin/clang++" % root, "-DCMAKE_PREFIX_PATH=%s" % (cm or root), "-DHIP_PLATFORM=amd",
              "-DGGML_NATIVE=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF"],
             ["cmake", "--build", src + "/build", "--target", "llama-server", "-j", str(os.cpu_count() or 16)]]
    t0 = time.time()
    for s in steps:
        r = subprocess.run(s, stdout=lg, stderr=subprocess.STDOUT, env=e, timeout=5400)
        if r.returncode:
            log("upstream source build failed at", s[:3]); return None, []
    log("upstream source build done in %.0f s" % (time.time() - t0))
    return os.path.join(src, "build", "bin"), dirs


def capture_python(W, O):
    """Studio capture venv WITH ROCm torch, so Studio enumerates the APU (round 8 had no torch and planned n2)."""
    vd, py = venv(W, "venv_cap")
    ok = False
    for idx in (TORCH_IDX if GFX == "gfx1151" else TORCH_IDX[::-1]):
        # torch itself from AMD's index ONLY (a PyPI torch would be the CUDA build), then its plain deps from PyPI
        if pip(py, ["--no-deps", "--index-url", idx, "torch"], O, "torch", timeout=3000):
            pip(py, ["--index-url", idx, "--extra-index-url", "https://pypi.org/simple", "torch", "numpy"], O, "torch", timeout=3000)
            ok = True; break
    t = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available(), "
                        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], capture_output=True, text=True, timeout=600)
    msg = "torch install ok=%s: %s %s" % (ok, t.stdout.strip(), t.stderr[-800:])
    open(os.path.join(O, "torch_check.txt"), "w", encoding="utf-8").write(msg); log(msg)
    pip(py, ["-q"] + CAP_DEPS, O, "capdeps")
    return py, ("True" in t.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--assets-key", default=None, help="assets.json section (default = --os)")
    ap.add_argument("--gfx", default="gfx1151", help="ROCm wheel device extra / source-build target")
    ap.add_argument("--no-build", action="store_true", help="no upstream source-build fallback")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--mask", default="", help="device mask for every arm except *_m0sm, e.g. 0")
    ap.add_argument("--sm2", action="store_true", help="add 2-GPU -sm layer arms (a_m0sm, u_m0sm, v_m0sm)")
    ap.add_argument("--iq4", default="1")
    ap.add_argument("--q4-arms", default="", help="comma list overriding the q4 arm set")
    a = ap.parse_args()
    global GFX
    GFX = a.gfx
    W = os.path.abspath(a.work); M = os.path.join(W, "m"); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    A = json.load(open(os.path.join(HERE, "assets.json"), encoding="utf-8"))[a.assets_key or a.os]  # {a|w|u|v: [url, sha256]}
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()]
    hf = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/%s/" % REV
    jobs += [(hf + p, os.path.join(M, p.replace("/", os.sep)), s) for p, s in MODELS.items() if a.iq4 == "1" or "IQ4" not in p]
    t0 = time.time()
    with cf.ThreadPoolExecutor(7) as ex:
        futs = [ex.submit(fetch, *j) for j in jobs]
        rt = ex.submit(rocm_runtime, W, O) if "u" in A else None
        cap = ex.submit(capture_python, W, O) if not a.no_torch else None
        for f in futs:
            log(f.result())
        rdirs = rt.result()[0] if rt else []
        if cap:
            cap_py, cap_gpu = cap.result()
        else:
            _, cap_py = venv(W, "venv_cap"); cap_gpu = False; pip(cap_py, ["-q"] + CAP_DEPS, O, "capdeps")
    log("downloads + installs done in %.0f s" % (time.time() - t0))
    q4 = os.path.join(M, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    iq4 = os.path.join(M, "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    s2 = iq4.replace("00001-of", "00002-of")
    if a.iq4 == "1" and not os.path.exists(s2):
        os.symlink(os.path.realpath(q4.replace("00001-of", "00002-of")), s2)  # byte-identical shard 2
    bins, extra = {}, {}
    for k, (u, s) in A.items():
        bins[k] = unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k))
    extra["u"] = rdirs
    choice = []
    for k in bins:
        out = probe(k, bins[k], O, extra.get(k, ()))
        if not has_gpu(out, vk=k in ("v", "w")):
            log("WARNING: %s lists no GPU device" % k); choice.append("%s: NO GPU DEVICE" % k)
    if "u" not in bins:
        pass
    elif not has_gpu(open(os.path.join(O, "version_u.txt"), encoding="utf-8").read()):
        if not WIN and not a.no_build:
            log("upstream ROCm prebuilt lists no device even with the ROCm %s runtime: building upstream %s from source" % (ROCM_VER, UP_TAG))
            b, d = build_upstream_hip(W, O)
            if b:
                bins["u"] = b; extra["u"] = d
                out = probe("u", b, O, d)
                choice.append("u = upstream %s source build (HIP gfx1151, ROCm %s wheels): gpu=%s" % (UP_TAG, ROCM_VER, has_gpu(out)))
            if not b or not has_gpu(out):
                bins.pop("u")
        else:
            bins.pop("u"); choice.append("u dropped: upstream rocm prebuilt lists no device with the ROCm %s runtime" % ROCM_VER)
    else:
        choice.append("u = upstream %s official ROCm 10.0 prebuilt + ROCm %s runtime wheels %s" % (UP_TAG, ROCM_VER, rdirs))
    open(os.path.join(O, "upstream_choice.txt"), "w").write("\n".join(choice) + "\n"); log("\n".join(choice))
    # Studio capture (plan-only) from unsloth main, ours ROCm binary for --help, ROCm torch importable
    caps = {}
    try:
        src = os.path.join(W, "unsloth")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        cl = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        log("studio", cl); open(os.path.join(O, "studio_commit.txt"), "w", encoding="utf-8").write(cl + "\ntorch gpu: %s\n" % cap_gpu)
        for g, mp in (("q4", q4), ("iq4", iq4))[:2 if a.iq4 == "1" else 1]:
            j = os.path.join(O, "sargv", "st_%s.json" % g); os.makedirs(os.path.dirname(j), exist_ok=True)
            sb = bins["a"] if "a" in bins else bins["w"]
            e = env_for(sb); e["PYTHONDONTWRITEBYTECODE"] = "1"
            r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", os.path.join(sb, "llama-server" + EXE), "--model", mp, "--ctx", "65536", "--parallel", "1",
                                "--label", "st_" + g, "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                               encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            plan_line = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith("[plan]")]
            log("capture", g, "rc", r.returncode, plan_line[-1][:3000] if plan_line else (r.stdout + r.stderr)[-1500:])
            if r.returncode == 0 and os.path.exists(j) and json.load(open(j, encoding="utf-8")).get("argv"):
                caps[g] = {"st": j}
    except Exception as e:
        log("studio capture failed:", type(e).__name__, e)
    R = "a" if "a" in bins else "w"
    q4a = [R + "_st", R + "_m0", R + "_m0_aa", R + "_mtp3", "u_m0", "u_mtp3", "v_m0", "v_mtp3"] + (["w_m0", "w_mtp3", "w_st"] if R == "a" else [])
    if a.sm2:
        q4a += [R + "_m0sm", "u_m0sm", "v_m0sm"]
    if a.q4_arms:
        q4a = a.q4_arms.split(",")
    groups = {"q4": [x for x in q4a if x.split("_")[0] in bins]}
    if a.iq4 == "1":
        groups["iq4"] = [x for x in [R + "_st", R + "_m0", "u_m0", "v_m0"] if x.split("_")[0] in bins]
    cfg = {"ctx": 65536, "rounds": a.rounds, "scens": ["pp8k", "d0", "d16k", "chat", "copy"], "mem": "none" if WIN else "amdgpu",
           "idle_mib": 10 ** 9, "bins": bins, "models": {"q4": q4, "iq4": iq4}, "df": "", "studio": caps, "groups": groups}
    if a.mask:
        cfg["mask_env"] = {"HIP_VISIBLE_DEVICES": a.mask, "GGML_VK_VISIBLE_DEVICES": a.mask}
    if extra.get("u") and "u" in bins:
        if WIN:
            cfg["path_extra"] = {"u": os.pathsep.join(extra["u"])}
        else:
            cfg["bin_env"] = {"u": {"LD_LIBRARY_PATH": os.pathsep.join([bins["u"]] + extra["u"] + [os.environ.get("LD_LIBRARY_PATH", "")])}}
    cp = os.path.join(O, "cfg.json"); json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=1)
    pp = os.path.join(O, "plan.json")
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "h8bench.py"), "plan", cp, pp], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    open(os.path.join(O, "plan.txt"), "w", encoding="utf-8").write(r.stdout + r.stderr); log("plan rc", r.returncode, "\n" + (r.stdout + r.stderr)[-6000:])
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")])
    log("h8bench rc", rc)
    for g in groups:
        d = os.path.join(O, "bench", g)
        if os.path.exists(os.path.join(d, "rows.jsonl")):
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, (R + "_st") if g in caps else (R + "_m0")],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            open(os.path.join(O, "summ_%s.md" % g), "w", encoding="utf-8").write(r.stdout + r.stderr); log(g, "\n" + r.stdout)
    print("=== H9AMD DONE ===", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
