#!/usr/bin/env python3
"""xe.py (xengine_1220, AMD CI gfx1151): r14.2 cross-engine speed cells on one runner (Linux ROCm or Windows 11). Stdlib only, no token.

Bins (published release assets only, sha256 = GitHub digest; no CI build): u = unslothai/llama.cpp r14.2 b13729-mix-2232914 rocm-gfx1151,
uvk = its Vulkan asset, m = ggml-org b13810 HIP (Windows rocm-10.0 asset; b13810 publishes no Linux ROCm asset), mv = ggml-org b13810 Vulkan.
Arms per model: U = Studio main Auto argv (captured plan-only here, ROCm torch) on u; U_aa = A/A repeat; U0 = Studio spec-off argv on u;
Uvk = Studio Auto argv captured against uvk; M / Mvk = the U / Uvk argv with fork-only flags (absent from its --help) dropped;
S_best = Strata default launch (packs: Qwen4, Inkling). Same --threads on every llama.cpp arm when Studio passes none.
Protocol (fair_r142 qbench): Studio warm request (when --moe-cache-mib) + Strata standard-v1 warm-up, never recorded; scenarios d0, chat, d16k, pp8k, pp32k (was: pp8k, d0,
d16k, chat; greedy; 256 decode tokens; 3 rounds (4 for q4q4, g26, mg30, ink), odd rounds mirrored, fresh server per launch; client clock.

  python -u xe.py --work DIR --os linux|windows --models q4q4,g26 [--rounds 3] [--strata 1]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
EX = {"chat_template_kwargs": {"enable_thinking": False}}
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-2232914/"
UP = "https://github.com/ggml-org/llama.cpp/releases/download/b13810/"
ASSETS = {
    "linux": {"u": (REL + "app-b13729-mix-2232914-linux-x64-rocm-gfx1151.tar.gz", "d6cb0d5c6842687c5f2b3c691151b5e8f6f1bb5e4c51782bf7adf3da4c90abe1"),
              "uvk": (REL + "app-b13729-mix-2232914-linux-x64-vulkan.tar.gz", "c4d3aa4d4edaa5baa5fe243d90aa2ae0f1388f6438d4ff8d32a3f68b2deb0a8e"),
              "mv": (UP + "llama-b13810-bin-ubuntu-vulkan-x64.tar.gz", "844df871a1cf1a080d92d61318f2ce6608589b24d2585fd34e65ae47c57093d9")},
    "windows": {"u": (REL + "app-b13729-mix-2232914-windows-x64-rocm-gfx1151.zip", "c24858995003cdb03149e77201f012cef475b3d26ca6d007f3bd1b9174f7d94c"),
                "uvk": (REL + "app-b13729-mix-2232914-windows-x64-vulkan.zip", "3914664b9c0fb5f75aa46f1a6a8cfc457a3b7f2b9f6dbadc48593a86601d8b13"),
                "m": (UP + "llama-b13810-bin-win-rocm-10.0-x64.zip", "c596523e21db14d86c56bf3865287c0dc93011d807a85f6448a964edd47f9fe5"),
                "mv": (UP + "llama-b13810-bin-win-vulkan-x64.zip", "7850b6925a12084c97f459ef95c710d979319f3fa1975d5f10f797418b9eb87a")}}
PKG = "b13729-mix-2232914"; PKGN = "b13729-mix-8561dd4"   # ours = what users have (v0.1.944-beta), arm Unext = our next package (main, 12-29); the build that Studio starts on each system
RELN = "https://github.com/unslothai/llama.cpp/releases/download/" + PKGN + "/app-" + PKGN
ASSETS["linux"]["un"] = (RELN + "-linux-x64-rocm-gfx1151.tar.gz", "80dbb86fed3f6eab1a211592f5893b16aa73e000e41f6f521667091bcbb0a35f")
ASSETS["windows"]["unvk"] = (RELN + "-windows-x64-vulkan.zip", "581dd3039cd3cd91abf3603fd4ee9eaa27c68a7dedef6091e5edbf436568d21d")
VK = ("uvk", "mv", "unvk")
Q4 = "unsloth/Qwen4-35B-A3B-GGUF"; NEW = "b068eeccbecff93347583944ec4d42bca763b8ce"; OLD = "85a51187d937d87d799be9a10fa30732ee31432c"
G = "unsloth/gemma-4-26B-A4B-it-GGUF"; GR = "c099eb48e663fd284577b04978a94ffccb261841"
Q38 = "unsloth/Qwen3.8-27B-GGUF"; Q38R = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
INK = "unsloth/Inkling-2-Mini-GGUF"; INKR = "8078d149286eec7193795413b9e0643da6d11fa1"
MG = "unsloth/Muse-Glimmer-1.5-30B-GGUF"; MGR = "29b3d2c34632b7d5f2df1a915c00cba1657d00b2"
NM = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"; NMR = "25d0e9572ce7fec24a70273d1b1e745f5f052290"
Q59 = "unsloth/Qwen3.5-9B-GGUF"; Q59R = "3885219b6810b007914f3a7950a8d1b469d598a5"
# (repo, rev, path, sha256 prefix checked against model_sha.json); the first file is the model (-m), shards follow, then side files (drafters)
MODELS = {
    "q4q4": [(Q4, NEW, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "a890a0e126b8"),
             (Q4, NEW, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79"),
             (Q4, NEW, "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "641fb7844ce5"),
             (Q4, NEW, "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "6105d5449d57")],
    "g26": [(G, GR, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c33"), (G, GR, "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e48")],
    "mg30": [(MG, MGR, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "638bff03d01a"), (MG, MGR, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "06617fd223cf")],
    "ink": [(INK, INKR, "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f07"), (INK, INKR, "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31b"),
            (INK, INKR, "dspark-Inkling-2-Mini-Q8_0_Old.gguf", "2ec78510da83")],
    "q38": [(Q38, Q38R, "Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39c")],
    "q54": [("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523", "Qwen3.5-4B-UD-Q4_K_XL.gguf", "b252c5610a42")],
    "nemo": [(NM, NMR, "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", "acaa1922b5c5"),
             (NM, NMR, "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", "c874ab8b2eac"),
             (NM, NMR, "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "634a6f417421")],
    "q59": [(Q59, Q59R, "Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d")]}
NSHARD = {"q4q4": 2, "nemo": 2}
# Strata's own table pins Qwen4 shard 1 at the older revision (setup.sh phase strata)
STRATA_OLD = {"q4q4": (Q4, OLD, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8")}
STRATA_FAM = {"q4q4": ("qwen4-35b-a3b", "UD-Q4_K_XL"), "ink": ("inkling-2-mini", "UD-Q4_K_XL")}
STRATA_ARGS = {"q4q4": ["--mtp", "on", "--set", "spec=4"], "ink": ["--draft", "off"]}   # S_best; user 12-25: OUR drafter (Qwen4 MTP, 3 drafts) or none on both sides
OURS_DRAFT = {}   # filled from Studio's own launch: the same draft model and length for Strata
STRATA_VER = "v0.2.46"
START = time.time(); R27 = ("3260a77d6f04ad2a5b227b1915b6a1d148140fad", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")   # model file of 12-27
ROCM_VER = "10.0.0"
ROCM_IDX = "https://stable.repo.amd.com/rocm/whl-next/"
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart", "pyyaml", "requests", "sqlalchemy", "aiofiles", "uvicorn", "orjson"]
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1}
SHAS = {}
DRY = None
PORT = int(os.environ.get("F3_PORT", "18431"))  # a dry run on a shared host may need another port


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_shas():
    p = os.path.join(HERE, "model_sha.json")  # full LFS sha256 per repo@rev/path (from the HF paths-info API)
    for k, (sha, size) in json.load(open(p, encoding="utf-8")).items():
        SHAS[k] = (sha, size)


def full_sha(repo, rev, path, short):
    s = SHAS.get("%s@%s/%s" % (repo, rev, path))
    if not s or not s[0].startswith(short[:12]):
        raise SystemExit("sha table mismatch for %s %s" % (path, short))
    return s[0]


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if DRY:
        src = os.path.join(DRY, "dl", os.path.basename(dest))
        sf = glob.glob(os.path.join(os.environ.get("F3_SFAKE", "/nonexistent"), "*", os.path.basename(dest)))
        if os.path.exists(src):
            shutil.copy(src, dest)
        elif sf:
            os.symlink(os.path.abspath(sf[0]), dest)
        else:
            open(dest, "wb").write(b"GGUF-fake " + os.path.basename(dest).encode())
        open(dest + ".ok", "w").close()
        return "DRY %s" % os.path.basename(dest)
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
            open(dest + ".ok", "w").close()
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def hf(repo, rev, path):
    return "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path)


def link(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy(src, dst)


def model_jobs(W, models, strata):
    """download jobs (url, dest, sha); every file of a model in W/m/<model>/."""
    jobs = []
    for m in models:
        d = os.path.join(W, "m", m)
        for repo, rev, path, short in MODELS[m]:
            jobs.append((hf(repo, rev, path), os.path.join(d, os.path.basename(path)), full_sha(repo, rev, path, short)))
        if False:   # 12-27: Strata 0.2.44 lists our own file (sha df7f699d): the same GGUF for every engine, 25 GB less to download
            repo, rev, path, sha = STRATA_OLD[m]
            jobs.append((hf(repo, rev, path), os.path.join(W, "m", "old", os.path.basename(path)), sha))
    return jobs, []


def unpack(arc, dest):
    os.makedirs(dest, exist_ok=True)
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
    return e


def probe(name, d, O, extra_dirs=()):
    out = ""
    for args in (["--version"], ["--list-devices"], ["--help"]):
        try:
            r = subprocess.run([os.path.join(d, "llama-server" + EXE)] + args, capture_output=True, text=True, env=env_for(d, extra_dirs),
                               timeout=300, encoding="utf-8", errors="replace")
            t = r.stdout + r.stderr
            if args == ["--help"]:
                open(os.path.join(O, "help_%s.txt" % name), "w", encoding="utf-8").write(t)
                continue
            out += "$ %s %s (rc %s)\n%s\n" % (name, " ".join(args), r.returncode, t[-2500:])
        except Exception as e:
            out += "$ %s %s: %s\n" % (name, " ".join(args), e)
    open(os.path.join(O, "version_%s.txt" % name), "w", encoding="utf-8").write(out)
    log(out)
    return out


def flags_of(O, name):
    try:
        f = set(re.findall(r"(?<![\w-])(--?[a-zA-Z][\w-]*)", open(os.path.join(O, "help_%s.txt" % name), encoding="utf-8", errors="replace").read()))
        return f if len(f) >= 50 else None
    except Exception:
        return None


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


def rocm_runtime(W, O):
    """ROCm 10.0.0 runtime from AMD's TheRock wheels for the mainline ROCm build (h9amd.py). Returns lib dirs."""
    if DRY:
        return []
    vd, py = venv(W, "rocm_rt")
    ok = any(pip(py, ["--index-url", ROCM_IDX, "rocm[%s]==%s" % (ex, ROCM_VER)], O, "rocm_rt")
             for ex in ("libraries,devel,device-gfx1151", "libraries,devel"))
    if not ok:
        return []
    sdk = os.path.join(vd, "Scripts" if WIN else "bin", "rocm-sdk" + EXE)
    ri = subprocess.run([sdk, "init"], capture_output=True, text=True, timeout=1800)
    log("rocm-sdk init rc", ri.returncode, (ri.stdout + ri.stderr)[-800:])
    q = lambda k: subprocess.run([sdk, "path", k], capture_output=True, text=True, timeout=600).stdout.strip()  # noqa: E731
    root, binp = q("--root"), q("--bin")
    dirs = [binp] if WIN else [x for x in (os.path.join(root, "lib"), os.path.join(root, "lib", "rocm_sysdeps", "lib")) if root and os.path.isdir(x)]
    if not root:
        pats = ["amdhip64*.dll", "rocblas.dll", "hipblas.dll", "hipblaslt.dll"] if WIN else ["libamdhip64.so*", "librocblas.so*", "libhipblas.so*", "libhipblaslt.so*"]
        dirs = sorted({os.path.dirname(f) for pt in pats for f in glob.glob(os.path.join(vd, "**", pt), recursive=True)})
    open(os.path.join(O, "rocm_rt.txt"), "w", encoding="utf-8").write("root %s\nbin %s\ndirs %s\n" % (root, binp, dirs))
    return dirs


def capture_python(W, O):
    """Studio capture venv WITH ROCm torch (so Studio enumerates the APU), then Studio's backend deps."""
    vd, py = venv(W, "venv_cap")
    ok = False
    if not DRY:
        for idx in TORCH_IDX:
            if pip(py, ["--no-deps", "--index-url", idx, "torch"], O, "torch", timeout=3000):
                pip(py, ["--index-url", idx, "--extra-index-url", "https://pypi.org/simple", "torch", "numpy"], O, "torch", timeout=3000)
                ok = True; break
    t = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available(), "
                        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], capture_output=True, text=True, timeout=600)
    msg = "torch install ok=%s: %s %s" % (ok, t.stdout.strip(), t.stderr[-800:])
    open(os.path.join(O, "torch_check.txt"), "w", encoding="utf-8").write(msg); log(msg)
    pip(py, ["-q"] + CAP_DEPS, O, "capdeps")
    return py, ("True" in t.stdout)


# ------------------------------------------------------------------ Strata (its own installer, its own default launch)
def strata_env(W):
    h = os.path.join(W, "shome")
    e = dict(os.environ)
    if WIN:
        e.update({"LOCALAPPDATA": os.path.join(h, "lad"), "STRATA_DATA_DIR": os.path.join(h, "lad", "Strata"), "STRATA_NO_PATH": "1"})
    else:
        e.update({"HOME": h, "XDG_DATA_HOME": os.path.join(h, ".local", "share"), "XDG_STATE_HOME": os.path.join(h, ".local", "state"),
                  "XDG_CACHE_HOME": os.path.join(h, ".cache"), "XDG_CONFIG_HOME": os.path.join(h, ".config"),
                  "STRATA_BIN_DIR": os.path.join(h, ".local", "bin")})
    os.makedirs(h, exist_ok=True)
    return e


def strata_install(W, O):
    if DRY:
        return None
    e = strata_env(W)
    d = os.path.join(W, "strata_dl"); os.makedirs(d, exist_ok=True)
    name = "install.ps1" if WIN else "install.sh"
    url = "https://github.com/Niko1221/Strata/releases/download/%s/%s" % (STRATA_VER, name)
    try:
        urllib.request.urlretrieve(url, os.path.join(d, name))
    except Exception as ex:
        log("strata installer download failed", ex); return None
    cmd = (["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(d, name)] if WIN else ["sh", os.path.join(d, name)])
    e["STRATA_FEED"] = "https://github.com/Niko1221/Strata/releases/download/%s" % STRATA_VER
    r = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=1800, encoding="utf-8", errors="replace", cwd=d)
    open(os.path.join(O, "strata_install.log"), "w", encoding="utf-8").write("rc %s\n%s\n%s" % (r.returncode, r.stdout, r.stderr))
    log("strata install rc", r.returncode, (r.stdout + r.stderr)[-1200:])
    s = strata_cli(W)
    if s:
        v = subprocess.run(s + ["--version"], capture_output=True, text=True, env=e, timeout=300, encoding="utf-8", errors="replace")
        log("strata --version:", (v.stdout + v.stderr)[-300:])
    return s


def strata_term(W):
    base = os.path.join(W, "shome", "lad", "Strata", "terminal") if WIN else os.path.join(W, "shome", ".local", "share", "strata", "terminal")
    ts = sorted(x for x in glob.glob(os.path.join(base, "*")) if os.path.isdir(x) and not x.endswith("current") and os.path.exists(os.path.join(x, "strata.py")))
    return ts[-1] if ts else None


def strata_cli(W):
    T = strata_term(W)
    if not T:
        return None
    py = strata_python(T)
    return [py, os.path.join(T, "strata.py")] if py else None


def strata_python(T):
    for p in (["python", "python.exe"], ["python", "bin", "python3.12"], ["python", "bin", "python3"], ["python", "Scripts", "python.exe"]):
        if os.path.exists(os.path.join(T, *p)):
            return os.path.join(T, *p)
    c = glob.glob(os.path.join(T, "python", "**", "python3*" if not WIN else "python.exe"), recursive=True)
    return c[0] if c else None


def port_busy(port):
    import socket
    s = socket.socket(); s.settimeout(1)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def q8_kld(O, arms, b, e):
    """KLD of 8-bit K/V with and without the prompt switches against 16-bit K/V, 8,192 tokens at a time, micro-batch 2,048 on both sides (row 1293). Two references, 16 bit with and without the switches, so that neither side shares its kernels with the only reference"""
    A = {x["name"]: x for x in arms}; f = os.path.join(O, "..", "kld_text.txt"); ref = os.path.join(O, "..", "kld_ref.bin"); P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8")); out = {}
    open(f, "w", encoding="utf-8").write("\n\n".join(r["d16k"] for r in P["rounds"])); more = [k for k in A["Uq8k"]["env"] if k not in A["Uq8"]["env"]]
    on = A["U"]["env"]; off = {k: v for k, v in on.items() if k not in more}; q = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    for rn, renv in (("on", on), ("off", off)):
        for n, env, x in (("save", renv, []), ("f16_on", on, []), ("f16_off", off, []), ("q8", A["Uq8"]["env"], q), ("q8k", A["Uq8k"]["env"], q)):
            c = [os.path.join(b, "llama-perplexity" + EXE), "-m", A["U"]["files"][0], "-f", f, "-c", "8192", "-b", "8192", "--ubatch-size", "2048", "--chunks", "4", "-ngl", "-1", "--fit", "off", "--flash-attn", "on"] + x + (["--save-all-logits", ref] if n == "save" else ["--kl-divergence", "--kl-divergence-base", ref])
            r = subprocess.run(c, env=dict(e, **env), capture_output=True, text=True, errors="replace", timeout=1200); t = r.stdout + r.stderr; open(os.path.join(O, "kld_%s_%s.log" % (rn, n)), "w", encoding="utf-8").write(t)
            out[rn + "/" + n] = dict(rc=r.returncode, mean=(re.findall(r"Mean\s+KLD:\s*([-\d.]+)", t) or [None])[-1], p99=(re.findall(r"99\.0%\s+KLD:\s*([-\d.]+)", t) or [None])[-1], same=(re.findall(r"Same top(?: p)?:\s*([\d.]+)", t) or [None])[-1]); log("KLD against 16 bit, switches", rn, "|", n, out[rn + "/" + n]); json.dump(out, open(os.path.join(O, "kld.json"), "w"), indent=1)
        os.path.exists(ref) and os.remove(ref)
    for rn in ("on", "off"):
        try: d = float(out[rn + "/q8k"]["mean"]) - float(out[rn + "/q8"]["mean"]); log("KLD 8 bit, switches on minus off, reference", rn, "%+.6f" % d, "OK" if d <= .0005 else "WORSE THAN 0.0005")
        except (TypeError, ValueError): log("KLD reference", rn, "not usable")


STRATA_SW = {}   # its own switch, set only when its default setup does not load


def strata_setup(W, O, m, cli, extra=None, tag=""):
    """One `strata launch` of the model with Strata's defaults (fetches its engine, writes its launch json), then stopped.
    Returns the launch json copy path or None."""
    if not cli or m not in STRATA_FAM:
        return None
    e = strata_env(W); e.update(STRATA_SW)
    fam, q = STRATA_FAM[m]
    data = os.path.join(W, "strata_data")
    D = os.path.join(data, "models", fam); os.makedirs(D, exist_ok=True)
    if m == "ink":
        link(os.path.join(W, "m", "ink", "Inkling-2-Mini-UD-Q4_K_XL.gguf"), os.path.join(D, "Inkling-2-Mini-UD-Q4_K_XL.gguf"))
    else:
        s1 = os.path.join(W, "m", m, "Qwen4-35B-A3B-%s-00001-of-00002.gguf" % q)
        link(s1, os.path.join(D, os.path.basename(s1)))
        sh = os.path.join(W, "m", m, "Qwen4-35B-A3B-%s-00002-of-00002.gguf" % q)
        link(sh, os.path.join(D, os.path.basename(sh)))
    ld = os.path.join(W, "shome", "lad", "Strata", "launch") if WIN else os.path.join(W, "shome", ".local", "state", "strata", "launch")
    sv = os.path.join(O, "strata_saved", m); os.makedirs(sv, exist_ok=True)
    for f in glob.glob(os.path.join(ld, "*.json")):
        shutil.move(f, os.path.join(sv, os.path.basename(f)))
    t0 = time.time()
    lg = os.path.join(O, "strata_setup_%s%s.log" % (m, tag))
    try:
        r = subprocess.run(cli + ["launch", "--family", fam, "--model", q, "--data-dir", data, "--no-api-key", "--yes", "--no-tui", "--port", "8090"] + (list(extra or OURS_DRAFT.get(m) or STRATA_ARGS[m])),
                           stdout=open(lg, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=e, timeout=3000)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    ok = False
    for _ in range(96):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=5) as h:
                txt = h.read().decode("utf-8", "replace")
                if '"loaded": true' in txt or '"loaded":true' in txt:
                    ok = True; break
        except Exception:
            pass
        if rc not in (0,):
            break
        time.sleep(5)
    log("strata launch %s (%s %s) rc=%s healthy=%s in %.0f s; log tail:\n%s" % (m, fam, q, rc, ok, time.time() - t0,
                                                                             open(lg, encoding="utf-8", errors="replace").read()[-1500:]))
    subprocess.run(cli + ["launch", "--stop"], capture_output=True, env=e, timeout=300)
    for _ in range(30):
        if not port_busy(8090):
            break
        time.sleep(2)
    if port_busy(8090):
        log("WARNING: port 8090 still busy after strata launch --stop")
    js = sorted((f for f in glob.glob(os.path.join(ld, "*.json")) if "choices" not in os.path.basename(f)), key=os.path.getmtime)
    if not js:
        log("strata %s: no launch json" % m); return None
    dst = os.path.join(O, "strata_%s%s.json" % (m, tag))
    shutil.copy(js[-1], dst)
    log("strata %s launch json %s healthy=%s" % (m, js[-1], ok))
    return dst if ok else None


def strata_arm(W, O, m, lj, name="S_same"):
    c = json.load(open(lj, encoding="utf-8"))
    c["log"] = os.path.join(O, "bench", m, "strata_%s.engine.log" % name)
    os.makedirs(os.path.dirname(c["log"]), exist_ok=True)
    p = os.path.join(W, "strata_cfg_%s_%s.json" % (m, name))
    json.dump(c, open(p, "w", encoding="utf-8"), indent=1)
    T = strata_term(W)
    py = strata_python(T)
    e = {k: v for k, v in strata_env(W).items() if k in ("HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                                                       "LOCALAPPDATA", "STRATA_DATA_DIR", "STRATA_NO_PATH")}
    files = [os.path.join(W, "m", m, MODELS[m][0][2].split("/")[-1])] if m == "ink" else \
        [os.path.join(W, "m", m, os.path.basename(MODELS[m][0][2])), os.path.join(W, "m", m, os.path.basename(MODELS[m][1][2]))]
    return {"name": name, "cmd": [py, "-m", "serve.server", "--engine", "strata", "--config", p, "--host", "127.0.0.1", "--port", "8090",
                                     "--parallel", str(c.get("parallel") or 1)], "cwd": T, "port": 8090, "health_key": "loaded",
            "ready_s": 2400, "env": e, "files": files, "extra_body": EX,
            "wipe_glob": [os.path.join(W, "shome", "**", "conversations")]}


# ------------------------------------------------------------------ Studio argv -> arms
def clean(argv, model_dir):
    a = argv[1:]; out = []; i = 0
    while i < len(a):
        if a[i] in DROP:
            i += 1 + DROP[a[i]]; continue
        out.append(a[i]); i += 1
    return out


def has_spec(argv):
    return ("--spec-type" in argv and argv[argv.index("--spec-type") + 1] != "none") or "--spec-default" in argv


def filt(argv, flags, mainline=False):
    """mkplan.py mainline(): drop flags the binary's --help does not list (with their value)."""
    out, i, dropped = [], 0, []
    while i < len(argv):
        f = argv[i]
        n = 1 if i + 1 < len(argv) and (not argv[i + 1].startswith("-") or re.fullmatch(r"-\d+(\.\d+)?", argv[i + 1])) else 0
        if mainline and flags is not None and f == "--moe-cache-mib" and n and argv[i + 1] == "auto" and "--moe-cache-fit" in flags:
            out.append("--moe-cache-fit")   # mainline's own automatic choice
        elif flags is not None and ((f.startswith("-") and f not in flags) or (mainline and f == "--moe-cache-mib" and n and argv[i + 1] == "auto")):
            dropped.append(" ".join(argv[i:i + 1 + n]))
        else:
            out += argv[i:i + 1 + n]
        i += 1 + n
    return out, dropped


def z_(v):
    return (v["d0"] * v["chat"]) ** 0.5


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--strata", default="1")
    ap.add_argument("--dry", default="", help="local dry run: FAKEDIR with fake assets (dl/) and a fake server")
    ap.add_argument("--studio-src", default="", help="an existing unsloth checkout (dry run)")
    a = ap.parse_args()
    DRY = a.dry or None
    load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    models = a.models.split(",")
    strata_on = a.strata == "1" and any(m in STRATA_FAM for m in models)
    A = ASSETS[a.os]
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()]
    mj, links = model_jobs(W, models, strata_on)
    t0 = time.time()
    status = {"models": models, "os": a.os, "notes": []}
    with cf.ThreadPoolExecutor(8) as ex:
        bfuts = [ex.submit(fetch, *j) for j in jobs]
        mfuts = [ex.submit(fetch, *j) for j in mj]
        rt = ex.submit(rocm_runtime, W, O) if "m" in A else None
        cap = ex.submit(capture_python, W, O)
        st = ex.submit(strata_install, W, O) if strata_on else None
        for f in bfuts + mfuts:
            try:
                log(f.result())
            except Exception as e:
                log("FETCH FAILED", e); status["notes"].append("fetch failed: %s" % e)
        rdirs = rt.result() if rt else []
        cap_py, cap_gpu = cap.result()
        scli = st.result() if st else None
    for s, d in links:
        os.makedirs(os.path.dirname(d), exist_ok=True); link(s, d)
    log("downloads + installs done in %.0f s" % (time.time() - t0))
    # ---- bins
    bins, extra = {}, {}
    for k, (u, s) in A.items():
        try:
            bins[k] = unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k))
            if k[0] == "u": open(os.path.join(bins[k], "PKG_TAG"), "w").write(PKGN if k in ("un", "unvk") else PKG)
        except Exception as e:
            log("unpack", k, "failed", e); status["notes"].append("unpack %s failed: %s" % (k, e))
    if "m" not in A:
        status["notes"].append("M (mainline HIP) not run on %s: ggml-org b13810 publishes no %s ROCm/HIP asset" % (a.os, a.os))
    extra["m"] = rdirs
    for k in list(bins):
        out = probe(k, bins[k], O, extra.get(k, ()))
        if not DRY and not has_gpu(out, vk=k in VK):
            status["notes"].append("%s lists no GPU device: dropped" % k); log("WARNING", status["notes"][-1]); bins.pop(k)
    status["versions"] = {k: [x for x in open(os.path.join(O, "version_%s.txt" % k), encoding="utf-8").read().splitlines() if x.startswith("version")]
                          for k in bins}
    # ---- threads: physical cores (llama.cpp's own default rule), applied to every llama.cpp arm when Studio's argv has none
    nt = None
    try:
        if WIN:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                               capture_output=True, text=True, timeout=120)
            nt = int(r.stdout.strip().splitlines()[-1])
        else:
            t = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=60).stdout
            cps = re.search(r"Core\(s\) per socket:\s+(\d+)", t); so = re.search(r"Socket\(s\):\s+(\d+)", t)
            nt = int(cps.group(1)) * int(so.group(1))
            if os.path.exists("/sys/fs/cgroup/cpu.max"):
                q = open("/sys/fs/cgroup/cpu.max").read().split()
                if q and q[0] != "max":
                    nt = min(nt, max(1, int(q[0]) // int(q[1])))
    except Exception as e:
        log("thread count probe failed", e)
    nt = nt or max(1, (os.cpu_count() or 2) // 2)
    status["threads"] = nt
    # ---- Studio capture (plan-only) from unsloth main against the r14.2 binaries (--help probes), ROCm torch importable
    caps = {}
    try:
        src = a.studio_src or os.path.join(W, "unsloth")
        if not a.studio_src:
            subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
            subprocess.run(["git", "-C", src, "checkout", "-q", os.environ.get("XE_STUDIO", "017bd9f6a1016dea14b46332a1937062f809bd85")], check=True, timeout=600)
        cl = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        log("studio", cl); status["studio_commit"] = cl; status["torch_gpu"] = cap_gpu
        pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                            text=True, timeout=900, encoding="utf-8", errors="replace")
        open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
        log("studio backend probe rc", pb.returncode, (pb.stdout + pb.stderr)[-3000:])
        caps_by = {"hip": bins.get("u"), "vk": bins.get("uvk"), "next": bins.get("unvk" if WIN else "un")}
        for m in models:
            mp = os.path.join(W, "m", m, os.path.basename(MODELS[m][0][2]))
            for t, spec, fb in (("st", "auto", "hip"), ("stvk", "auto", "vk"), ("stq8", "auto", "hip"), ("stvkq8", "auto", "vk"), ("stnext", "auto", "next")):
                if not caps_by.get(fb):
                    continue
                j = os.path.join(O, "sargv", "%s_%s.json" % (m, t)); os.makedirs(os.path.dirname(j), exist_ok=True)
                e = env_for(caps_by[fb]); e["PYTHONDONTWRITEBYTECODE"] = "1"
                r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                    "--fakebin", os.path.join(caps_by[fb], "llama-server" + EXE), "--model", mp, "--ctx", "0", "--spec", spec,
                                    "--label", "%s_%s" % (m, t), "--out-json", j] + (["--kv", "q8_0"] if t.endswith("q8") else []), capture_output=True, text=True, env=e, timeout=900,
                                   encoding="utf-8", errors="replace")
                open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
                pl = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith("[plan]")]
                log("capture", m, t, "rc", r.returncode, pl[-1][:3000] if pl else (r.stdout + r.stderr)[-2500:])
                if r.returncode == 0 and os.path.exists(j):
                    rj = json.load(open(j, encoding="utf-8"))
                    if rj.get("argv"):
                        caps.setdefault(m, {})[t] = {"argv": clean(rj["argv"], os.path.dirname(mp)), "env": rj.get("env_added") or {}}
    except Exception as e:
        log("studio capture failed:", type(e).__name__, e); status["notes"].append("studio capture failed: %s" % e)
    json.dump(caps, open(os.path.join(O, "STUDIO.json"), "w", encoding="utf-8"), indent=1)
    for m_ in models:   # the launch that Studio starts on this system: Vulkan on Windows, ROCm on Linux
        s_ = (caps.get(m_, {}).get("stvk" if WIN else "st") or caps.get(m_, {}).get("st") or {}).get("argv") or []; g_ = lambda f, d="": s_[s_.index(f) + 1] if f in s_ else d  # noqa: E731
        if m_ == "q4q4" and s_:
            k_ = g_("--spec-type"); n_ = int(g_("--spec-draft-n-max", "0")) + 1   # Strata's --spec counts the checked token too
            OURS_DRAFT[m_] = ["--mtp", "on", "--set", "spec=%d" % n_] if "mtp" in k_ else ["--drafting", "dflash2", "--set", "spec=%d" % n_] if "dflash" in k_ else ["--mtp", "off", "--drafting", "off"]
            log("our drafter:", k_ or "none", n_ - 1, "-> Strata", OURS_DRAFT[m_])
    # ---- Strata default launches (one at a time, before the bench: each loads its model once)
    sj, sjo = {}, {}
    if strata_on:
        for m in models:
            if m in STRATA_FAM:
                try:
                    sj[m] = strata_setup(W, O, m, scli)
                    if m == "q4q4" and not sj[m]:   # 12-29: on an RTX 4090 the default setup of 0.2.46 (GGUF read in place) made an engine that stops at start; its switch writes the trunk copy as 0.2.44 did
                        for f in glob.glob(os.path.join(W, "shome", "**", "*.log"), recursive=True)[:20]: shutil.copy(f, os.path.join(O, "strata_fail_" + os.path.basename(f)))
                        STRATA_SW["STRATA_QWEN4_DIRECT_GGUF"] = "0"; log("Strata did not load: once more with STRATA_QWEN4_DIRECT_GGUF=0"); shutil.rmtree(os.path.join(W, "strata_data", "packs", "qwen4-35b-a3b-ud-q4_k_xl"), ignore_errors=True)
                        sj[m] = strata_setup(W, O, m, scli); status["notes"].append("Strata: set up with STRATA_QWEN4_DIRECT_GGUF=0, its default did not load")
                    if m == "q4q4" and sj[m] and "off" not in OURS_DRAFT.get(m, ["off"]):   # 12-30: the same drafter with its own width
                        own_ = "S_df2" if "dflash2" in OURS_DRAFT[m] else "S_best"; sjo[m] = (own_, strata_setup(W, O, m, scli, OURS_DRAFT[m][:2], "_own"))
                except Exception as e:
                    log("strata setup", m, "failed", e)
                if not sj.get(m):
                    status["notes"].append("S_same %s: Strata did not install or launch headless (see strata_install.log / strata_setup_%s.log)" % (m, m))
    for m in models:
        if m not in STRATA_FAM:
            status["notes"].append("S_same %s: not supported (Strata %s has no pack for this model)" % (m, STRATA_VER))
    # ---- plan
    hf_ = {k: flags_of(O, k) for k in bins}
    groups, notes, probes = [], {}, {}
    keep = ("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_")
    for gi, m in enumerate(models):
        md = os.path.join(W, "m", m)
        files = [os.path.join(md, os.path.basename(f[2])) for f in MODELS[m][:NSHARD.get(m, 1)]]
        main_f = files[0]
        S = caps.get(m, {})
        if "st" not in S:
            status["notes"].append("%s: no Studio capture, U and M arms skipped" % m); continue
        arms = []
        senv = {k: v for k, v in S["st"]["env"].items() if k.startswith(keep)}
        status.setdefault("studio_env_kept", {})[m] = senv
        status.setdefault("studio_env_all", {})[m] = {k: v for k, v in S["st"]["env"].items() if k not in ("PATH", "LD_LIBRARY_PATH")}

        def mk(name, b, argv, env_extra=None, mainline=False):
            if b not in bins:
                notes["%s/%s" % (m, name)] = ["SKIPPED: no bin %s" % b]; return
            av, dropped = filt(list(argv), hf_.get(b), mainline=mainline)
            if mainline:
                av = [v.replace("dspark-Inkling-2-Mini-Q8_0_Old.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf") for v in av]
            if not any(x in ("-t", "--threads") for x in av):
                av = av + ["--threads", str(nt)]
            env = {}
            if WIN:
                env["PATH"] = os.pathsep.join([bins[b]] + (extra.get(b) or []) + [os.environ.get("PATH", "")])
            else:
                env["LD_LIBRARY_PATH"] = os.pathsep.join([bins[b]] + (extra.get(b) or []) + [os.environ.get("LD_LIBRARY_PATH", "")])
            env.update(env_extra or {})
            arms.append({"name": name, "cmd": [os.path.join(bins[b], "llama-server" + EXE), "-m", main_f, "--host", "127.0.0.1", "--port", str(PORT)] + av,
                         "port": PORT, "ready_s": 1200, "extra_body": EX, "env": env, "files": files, "dropped": dropped,
                         "studio_warm": not mainline})
            notes["%s/%s" % (m, name)] = dropped

        st = S["st"]["argv"]; st0 = S.get("st0", {}).get("argv")
        stv = S.get("stvk", {}).get("argv")
        senvv = {k: v for k, v in S.get("stvk", S["st"])["env"].items() if k.startswith(keep)}
        mk("U", "u", st, senv)
        if stv is not None:
            mk("Uvk", "uvk", stv, senvv)
            mk("Mvk", "mv", stv, mainline=True)
        else:
            notes["%s/Uvk" % m] = ["NOT RUN: no Studio capture against the Vulkan asset"]
        mk("M", "m", st, mainline=True)
        if m in sj and sj[m]:
            sp_ = (stv if WIN and stv is not None else st)
            s_ = strata_arm(W, O, m, sj[m]); arms.append(s_); p_ = s_["cmd"][s_["cmd"].index("--config") + 1]; c_ = json.load(open(p_, encoding="utf-8")); a_ = list(map(str, c_.get("args") or []))
            cx_ = sp_[sp_.index("-c") + 1] if "-c" in sp_ else None; kv_ = {"q8_0": "int8", "q4_0": "q4_0"}.get(sp_[sp_.index("--cache-type-k") + 1] if "--cache-type-k" in sp_ else "f16", "fp16"); cf_ = next((f for f in ("--max-context", "--max-ctx", "--context") if f in a_), None)
            if cx_ and cf_ and not WIN:   # S_ctx: the same launch with our context and K/V type (12-25); not on Windows: 16 minutes a round there on 12-27
                a_[a_.index(cf_) + 1] = str(cx_)
                if "--kv" in a_: a_[a_.index("--kv") + 1] = kv_
                else: a_ += ["--kv", "k8v8" if kv_ == "int8" else kv_]
                if "--kv-resident" in a_ and int(a_[a_.index("--kv-resident") + 1]) > int(cx_): a_[a_.index("--kv-resident") + 1] = str(cx_)
                for k_ in ("args", "args_written", "args_derived"):
                    if isinstance(c_.get(k_), list): c_[k_] = a_
                c_["log"] = c_["log"].replace("S_same", "S_ctx"); q_ = p_.replace(".json", "_ctx.json"); json.dump(c_, open(q_, "w", encoding="utf-8"), indent=1); arms.append(dict(s_, name="S_ctx", cmd=[q_ if x == p_ else x for x in s_["cmd"]]))
        if sjo.get(m, (0, 0))[1]: arms.append(strata_arm(W, O, m, sjo[m][1], sjo[m][0]))
        ub_, ua_, ue_ = ("uvk", stv, senvv) if WIN and stv is not None else ("u", st, senv)   # noise and 8-bit arm of the launch Studio starts here
        mk("U_aa", ub_, ua_, ue_)
        nx_ = S.get("stnext"); nb_ = "unvk" if WIN else "un"
        if nx_:
            ne_ = {k: v for k, v in nx_["env"].items() if k.startswith(keep)}; mk("Unext", nb_, nx_["argv"], ne_); mk("Unext_aa", nb_, nx_["argv"], ne_)
            log("next launch: argv only ours", [x for x in ua_ if x not in nx_["argv"]], "only next", [x for x in nx_["argv"] if x not in ua_], "| env only ours", {k: v for k, v in ue_.items() if ne_.get(k) != v}, "only next", {k: v for k, v in ne_.items() if ue_.get(k) != v})
        else: status["notes"].append("Unext: NOT RUN, no launch from Studio for " + PKGN)
        if m == "q4q4" and "--cache-type-k" not in ua_: q8_ = S.get("stvkq8" if ub_ == "uvk" else "stq8"); mk("Uq8", ub_, q8_["argv"], {k: v for k, v in q8_["env"].items() if k.startswith(keep)}) if q8_ else mk("Uq8", ub_, list(ua_) + ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"], ue_)   # beside Strata's own 8-bit launch
        if os.environ.get("XE_Q8PAIR"):   # row 1290 part B: Studio's 8-bit launch as it is, and with the prompt switches its 16-bit launch has
            q_ = next(x for x in arms if x["name"] == "Uq8"); more = {k: v for k, v in senv.items() if k.startswith("GGML_HIP_") and k not in q_["env"]}; log("switches only the 16-bit launch has:", more); assert more
            arms = [next(x for x in arms if x["name"] == "U"), q_, dict(q_, name="Uq8k", env=dict(q_["env"], **more)), dict(q_, name="Uq8_aa")]; bins.pop("m", None); bins.pop("mv", None)
        if m == "ink":   # Strata cannot load our drafter there: both without one (12-25)
            n_, j_ = [], 0
            while j_ < len(st):
                if st[j_] == "--spec-default": j_ += 1; continue
                if st[j_] == "--model-draft" or st[j_].startswith("--spec-"): j_ += 2; continue
                n_.append(st[j_]); j_ += 1
            mk("U_nd", "u", n_, senv)
        import mlown
        for b_, k_, a_ in (("hip", "m", st), ("vk", "mv", stv)):   # mainline's own launches: probed once below, the fastest runs as M_own
            if k_ not in bins or a_ is None: continue
            fl = filt(list(a_), hf_.get(k_), mainline=True)[0]
            for c_, av_ in mlown.candidates(m, main_f, fl + ([] if "--threads" in fl else ["--threads", str(nt)]), md).items():
                if c_ in ("M_c2", "M_c5", "M_c7"): continue
                n0 = len(arms); mk("P" + b_ + c_[1:], k_, av_[6:], mainline=True); probes.setdefault(m, []).extend(arms[n0:]); del arms[n0:]
        arms = [x for x in arms if x["name"] != ("U" if WIN and any(y["name"] == "Uvk" for y in arms) else "Uvk")]   # only the backend Studio starts here: 138 minutes hold no more
        groups.append({"name": m, "arms": arms, "rounds": a.rounds})
        for x in arms:
            log(m, x["name"], " ".join(x["cmd"]), ("DROPPED: %s" % x.get("dropped")) if x.get("dropped") else "")
    if DRY:
        for g in groups:
            for x in g["arms"]:
                x["files"] = []
    e = dict(os.environ); e.pop("QB_NDEC", None)
    pick = {}
    P2 = os.environ.get("XE_PART2")   # 12-27, second job: only the 60K cell with the repaired text, and llama-server without arguments; mainline's own launch = the probe's winner of the first job (XE_PART2=its name)
    if P2:
        for g in groups: probes[g["name"]] = [x for x in probes.get(g["name"], []) if x["name"] == P2]
    pp = os.path.join(O, "plan_probe.json"); json.dump({"prompts": os.path.join(HERE, "prompts.json"), "rounds": 1, "groups": [{"name": g["name"], "arms": probes.get(g["name"], []), "rounds": 1} for g in groups],
                                                        "scens": ["pp8k", "d0", "chat"], "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}, open(pp, "w", encoding="utf-8"), indent=1)
    log("mainline probe rc", subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "probe")], env=e))
    for g in groups:
        d_ = {}
        try:
            for l in open(os.path.join(O, "probe", g["name"], "rows.jsonl"), encoding="utf-8"):
                r = json.loads(l)
                if r.get("status") == "ok" and r.get("scen"): d_.setdefault(r["arm"], {}).setdefault(r["scen"], []).append(r.get("pp") if r["scen"].startswith("pp") else r.get("dec"))
        except OSError: pass
        v_ = {k: {q: sorted(x for x in L if x)[len([x for x in L if x]) // 2] for q, L in z.items() if any(L)} for k, z in d_.items()}
        full = [k for k, z in v_.items() if len(z) == 3]; own = max(full, key=lambda k: z_(v_[k])) if full else None
        pick[g["name"]] = {"own": own, "probe": v_}
        ownp = max(full, key=lambda k: v_[k]["pp8k"]) if full else None; pick[g["name"]]["own_pp"] = ownp
        if ownp and ownp != own: g["arms"].append(dict([x for x in probes[g["name"]] if x["name"] == ownp][0], name="M_ownpp"))
        if own: g["arms"].append(dict([x for x in probes[g["name"]] if x["name"] == own][0], name="M_own"))
        else: notes["%s/M_own" % g["name"]] = ["NOT RUN: no mainline launch of its own answered the probe"]
    json.dump(pick, open(os.path.join(O, "pick.json"), "w", encoding="utf-8"), indent=1); log("mainline pick", json.dumps(pick)[:1500])
    plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": a.rounds, "groups": groups, "scens": ["pp60k"] if P2 else ["pp8k", "d0"] if a.rounds < 3 else [x for x in ("pp8k", "pp32k", "pp60k", "d0", "d16k", "chat", "many", "pp8kw") if x not in os.environ.get("XE_NOSCEN", "").split(",")],
            "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}
    pp = os.path.join(O, "plan.json"); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
    status["drops"] = notes; status["ref"] = "U"; status["release_u"] = REL; status["release_m"] = UP; status["strata"] = STRATA_VER
    json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    log("status", json.dumps(status)[:4000])
    e = dict(os.environ); e.pop("QB_NDEC", None)
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e)
    log("h8bench rc", rc)
    if os.environ.get("XE_Q8PAIR"):
        try: q8_kld(O, groups[0]["arms"], bins["u"], e)
        except Exception as ex: log("KLD NOT RUN:", repr(ex)[:400])
    if P2 or os.environ.get("XE_NOARG"):
        for g in groups:
            b = next((x for x in g["arms"] if x["name"] == "M_own"), None)
            if not b: continue
            b = dict(b, name="M_none", cmd=[b["cmd"][0], "-m", b["files"][0] if b.get("files") else b["cmd"][b["cmd"].index("-m") + 1], "--host", "127.0.0.1", "--port", str(PORT)]); q = os.path.join(O, "plan_noarg.json")
            json.dump(dict(plan, rounds=1, scens=["d0"], groups=[{"name": g["name"], "arms": [b], "rounds": 1}]), open(q, "w", encoding="utf-8"), indent=1)
            log("noarg rc", subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", q, os.path.join(O, "noarg")], env=e))
    if os.environ.get("XE_OLDFILE") and (DRY or time.time() - START < 6600):   # 12-30: the same launch with the model file of 12-27 (output layer 6-bit instead of 8-bit): milliseconds per writing step, 4 rounds in turned order; downloaded only now, so that nothing runs beside the table
        try:
            od_ = os.path.join(W, "m", "old27"); p_ = os.path.join(od_, os.path.basename(MODELS["q4q4"][0][2])); log("file of 12-27:", fetch(hf(Q4, R27[0], MODELS["q4q4"][0][2]), p_, R27[1]))
            u_ = next(x for x in groups[0]["arms"] if x["name"] in ("U", "Uvk")); f0_ = u_["cmd"][u_["cmd"].index("-m") + 1]; f1_ = os.path.join(os.path.dirname(f0_), os.path.basename(MODELS["q4q4"][1][2])); link(f1_, os.path.join(od_, os.path.basename(f1_)))
            A_ = [dict(u_, name="U_f30"), dict(u_, name="U_f27", cmd=[p_ if x == f0_ else x for x in u_["cmd"]], files=[p_, os.path.join(od_, os.path.basename(f1_))])]; q = os.path.join(O, "plan_file27.json")
            json.dump(dict(plan, rounds=4, scens=["d0", "d16k", "chat"], groups=[{"name": groups[0]["name"], "arms": A_, "rounds": 4}]), open(q, "w", encoding="utf-8"), indent=1)
            log("file27 rc", subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", q, os.path.join(O, "file27")], env=e))
        except Exception as ex: log("file27 NOT RUN:", str(ex)[:400])
    elif os.environ.get("XE_OLDFILE"): log("file27 NOT RUN: no time left, %.0f minutes used" % ((time.time() - START) / 60))
    for g in groups:
        d = os.path.join(O, "bench", g["name"])
        if os.path.exists(os.path.join(d, "rows.jsonl")):
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "U"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            open(os.path.join(O, "summ_%s.md" % g["name"]), "w", encoding="utf-8").write(r.stdout + r.stderr); log(g["name"], "table written")
    print("=== XE DONE ===", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
