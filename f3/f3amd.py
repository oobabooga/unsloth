#!/usr/bin/env python3
"""f3amd.py: FLEET3 head-to-head on one gfx1151 runner (Linux ROCm or Windows HIP). Stdlib only; no token is used or needed.

Bins: r11 = round-10 release bundle with the U_r11 build (composed round-11 tree, built in this run's build job) overlaid (same ROCm libs),
r10 = release b13171-mix-fb9792b rocm-gfx1151, r10v = its Vulkan asset, m = ggml-org b13263 official ROCm 10.0 build on the ROCm
10.0.0 TheRock wheels (as h9amd did for b13121), mv = ggml-org b13263 official Vulkan build.
Arms per model: U_r11 / U_r10 / U_r10v = Studio Auto argv (captured here from unsloth main with ROCm torch); M_m0 / M_mtp (+ v = Vulkan)
= Studio's argv with fork-only flags dropped (scripts/h2h2/box/mkplan.py mainline()); S_def = Strata's default launch (Qwen4, Inkling);
U_r11_aa = A/A repeat (first model). Scenarios: qbench pp8k, d0, d16k, chat (QB_NDEC=192), 3 rounds rotated, fresh server per launch.

  python -u f3amd.py --work DIR --os linux|windows --models q4iq3,q4q4 [--rounds 3] [--r11-art PATH] [--strata 1] [--dry FAKEDIR]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
EX = {"chat_template_kwargs": {"enable_thinking": False}}
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-fb9792b/"
UP = "https://github.com/ggml-org/llama.cpp/releases/download/b13263/"
ASSETS = {
    "linux": {"r10": (REL + "app-b13171-mix-fb9792b-linux-x64-rocm-gfx1151.tar.gz", "f983326451c3f10a3f36f1772f5635a51c9a4c6eb5e91e294808caba6952efce"),
              "r10v": (REL + "app-b13171-mix-fb9792b-linux-x64-vulkan.tar.gz", "65063a34657eba904fd4f32c78c27d5100604925489ea932356433d8d2c6e12c"),
              "m": (UP + "llama-b13263-bin-ubuntu-rocm-10.0-x64.tar.gz", "be15135e09b862e3043e61f3a3181c0ca85882054048ebbf858abfc56886a297"),
              "mv": (UP + "llama-b13263-bin-ubuntu-vulkan-x64.tar.gz", "b9cac51940171c4fd30946f47dd25ba162445f071cb690b0cab8b358c04a708c")},
    "windows": {"r10": (REL + "app-b13171-mix-fb9792b-windows-x64-rocm-gfx1151.zip", "8aff4aadb6040ae3d369592d6aba3d3c632d40e3a94083bff331c95bd2af0eec"),
                "r10v": (REL + "app-b13171-mix-fb9792b-windows-x64-vulkan.zip", "fa0e592e1b710bd1ae5bd6d48c6635f136f1c0ba25197347d99ea30c542563d0"),
                "m": (UP + "llama-b13263-bin-win-rocm-10.0-x64.zip", "e49591c8e01cd8e86ad961590ca653edce7ba3827ce1459097e2e216486d195b"),
                "mv": (UP + "llama-b13263-bin-win-vulkan-x64.zip", "ebd543294e247ce71fec48639a8243be2e6aa8f2c1ede1b4a2fe7c4254657eae")}}
Q4 = "unsloth/Qwen4-35B-A3B-GGUF"; NEW = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"; OLD = "85a51187d937d87d799be9a10fa30732ee31432c"
G = "unsloth/gemma-4-26B-A4B-it-GGUF"; GR = "c099eb48e663fd284577b04978a94ffccb261841"
Q38 = "unsloth/Qwen3.8-27B-GGUF"; Q38R = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
INK = "unsloth/Inkling-2-Mini-GGUF"; INKR = "8078d149286eec7193795413b9e0643da6d11fa1"
S2 = (Q4, NEW, "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
DFQ = (Q4, NEW, "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "641fb7844ce5")  # sha prefix filled from SHAS
# (repo, rev, path, sha256); the first file is the model (-m)
MODELS = {
    "q4iq3": [(Q4, NEW, "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "baf836c679dd"), ("S2", "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"), ("DF",)],
    "q4q4": [(Q4, NEW, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"), ("S2", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"), ("DF",)],
    "g26": [(G, GR, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c33"), (G, GR, "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e48")],
    "q38": [(Q38, Q38R, "Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39c")],
    "ink": [(INK, INKR, "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f07"), (INK, INKR, "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31b"),
            (INK, INKR, "dspark-Inkling-2-Mini-Q8_0_Old.gguf", "2ec78510da83")]}
# Strata's own table pins Qwen4 shard 1 at the older revision (setup.sh phase strata)
STRATA_OLD = {"q4iq3": (Q4, OLD, "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb"),
              "q4q4": (Q4, OLD, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8")}
STRATA_FAM = {"q4iq3": ("qwen4-35b-a3b", "UD-IQ3_XXS"), "q4q4": ("qwen4-35b-a3b", "UD-Q4_K_XL"), "ink": ("inkling-2-mini", "UD-Q4_K_XL")}
STRATA_VER = "v0.2.31"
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
    # per-machine model cache under the preamble's AMD_CI_CACHE_ROOT (outlives the job): a slow-HF runner pays the download once
    croot = os.environ.get("AMD_CI_CACHE_ROOT")
    cf_ = os.path.join(croot, "f3models", sha[:16] + "_" + os.path.basename(dest)) if croot else None
    if cf_ and os.path.exists(cf_ + ".ok"):
        try:
            try:
                os.link(cf_, dest)
            except OSError:
                shutil.copyfile(cf_, dest)
            open(dest + ".ok", "w").close()
            return "CACHE_HIT %s %s" % (os.path.basename(dest), sha[:12])
        except Exception as e:  # noqa: BLE001
            log("cache read failed", cf_, e)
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
            msg = "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
            if cf_ and n > 1e9:
                try:
                    os.makedirs(os.path.dirname(cf_), exist_ok=True)
                    if shutil.disk_usage(os.path.dirname(cf_)).free > n + 80 * 2 ** 30:  # leave the machine >= 80 GiB
                        try:
                            os.link(dest, cf_)
                        except OSError:
                            shutil.copyfile(dest, cf_)
                        open(cf_ + ".ok", "w").close(); msg += " cached"
                except Exception as e:  # noqa: BLE001
                    msg += " cache_write_failed %s" % e
            return msg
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
    """download jobs (url, dest, sha) and the per-model link plan."""
    jobs, links, need_q4 = [], [], any(m.startswith("q4") for m in models)
    sh = os.path.join(W, "m", "q4shared")
    if need_q4:
        jobs.append((hf(*S2[:3]), os.path.join(sh, os.path.basename(S2[2])), S2[3]))
        jobs.append((hf(*DFQ[:3]), os.path.join(sh, os.path.basename(DFQ[2])), full_sha(*DFQ)))
    for m in models:
        d = os.path.join(W, "m", m)
        for f in MODELS[m]:
            if f[0] == "S2":
                links.append((os.path.join(sh, os.path.basename(S2[2])), os.path.join(d, f[1])))
            elif f[0] == "DF":
                links.append((os.path.join(sh, os.path.basename(DFQ[2])), os.path.join(d, os.path.basename(DFQ[2]))))
            else:
                repo, rev, path, short = f
                jobs.append((hf(repo, rev, path), os.path.join(d, os.path.basename(path)), full_sha(repo, rev, path, short)))
        if strata and m in STRATA_OLD:
            repo, rev, path, sha = STRATA_OLD[m]
            jobs.append((hf(repo, rev, path), os.path.join(W, "m", "old", os.path.basename(path)), sha))
    return jobs, links


def unpack(arc, dest):
    os.makedirs(dest, exist_ok=True)
    if arc.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(dest)
    else:
        tarfile.open(arc).extractall(dest)
    return os.path.dirname(next(os.path.join(r, "llama-server" + EXE) for r, _, fs in os.walk(dest) if "llama-server" + EXE in fs))


def overlay_r11(W, O, r10dir, art):
    """U_r11 = copy of the round-10 bundle + the round-11 build's llama-server and own libs (llama / ggml / mtmd)."""
    d = os.path.join(W, "bins", "r11")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(r10dir, d, symlinks=True)
    rep, new = [], []
    if os.path.isdir(art):  # Windows: a folder of files
        for f in sorted(os.listdir(art)):
            dst = os.path.join(d, f)
            (rep if os.path.exists(dst) else new).append(f)
            if os.path.lexists(dst):
                os.remove(dst)
            shutil.copy2(os.path.join(art, f), dst)
    else:  # Linux: u_r11_linux.tar.gz (symlinks kept)
        t = tarfile.open(art)
        for mb in t.getmembers():
            n = mb.name[2:] if mb.name.startswith("./") else mb.name
            if not n or mb.isdir():
                continue
            dst = os.path.join(d, n)
            (rep if os.path.lexists(dst) else new).append(n)
            if os.path.lexists(dst):
                os.remove(dst)
        t.extractall(d)
    ours = re.compile(r"^(lib)?(llama|ggml|mtmd)", re.I)
    kept = sorted(f for f in os.listdir(d) if ours.match(f) and f not in rep and f not in new and (f.endswith(".dll") or ".so" in f))
    txt = "replaced %d: %s\nnew %d: %s\nkept from r10 (llama/ggml/mtmd libs the r11 build did not make): %s\n" % (len(rep), " ".join(rep), len(new), " ".join(new), " ".join(kept))
    open(os.path.join(O, "r11_overlay.txt"), "w", encoding="utf-8").write(txt); log("r11 overlay\n" + txt)
    return d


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


def strata_setup(W, O, m, cli):
    """One `strata launch` of the model with Strata's defaults (fetches its engine, writes its launch json), then stopped.
    Returns the launch json copy path or None."""
    if not cli or m not in STRATA_FAM:
        return None
    e = strata_env(W)
    fam, q = STRATA_FAM[m]
    data = os.path.join(W, "strata_data")
    D = os.path.join(data, "models", fam); os.makedirs(D, exist_ok=True)
    if m == "ink":
        link(os.path.join(W, "m", "ink", "Inkling-2-Mini-UD-Q4_K_XL.gguf"), os.path.join(D, "Inkling-2-Mini-UD-Q4_K_XL.gguf"))
    else:
        s1 = os.path.join(W, "m", "old", "Qwen4-35B-A3B-%s-00001-of-00002.gguf" % q)
        link(s1, os.path.join(D, os.path.basename(s1)))
        sh = os.path.join(W, "m", "q4shared", os.path.basename(S2[2]))
        link(sh, os.path.join(D, "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"))
        link(sh, os.path.join(D, "Qwen4-35B-A3B-%s-00002-of-00002.gguf" % q))
    ld = os.path.join(W, "shome", "lad", "Strata", "launch") if WIN else os.path.join(W, "shome", ".local", "state", "strata", "launch")
    sv = os.path.join(O, "strata_saved", m); os.makedirs(sv, exist_ok=True)
    for f in glob.glob(os.path.join(ld, "*.json")):
        shutil.move(f, os.path.join(sv, os.path.basename(f)))
    t0 = time.time()
    lg = os.path.join(O, "strata_setup_%s.log" % m)
    try:
        r = subprocess.run(cli + ["launch", "--family", fam, "--model", q, "--data-dir", data, "--no-api-key", "--yes", "--no-tui", "--port", "8090"],
                           stdout=open(lg, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=e, timeout=3000)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    ok = False
    for _ in range(180):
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
    dst = os.path.join(O, "strata_%s.json" % m)
    shutil.copy(js[-1], dst)
    log("strata %s launch json %s healthy=%s" % (m, js[-1], ok))
    return dst if ok else None


def strata_arm(W, O, m, lj):
    c = json.load(open(lj, encoding="utf-8"))
    c["log"] = os.path.join(O, "bench", m, "strata_S_def.engine.log")
    os.makedirs(os.path.dirname(c["log"]), exist_ok=True)
    p = os.path.join(W, "strata_cfg_%s.json" % m)
    json.dump(c, open(p, "w", encoding="utf-8"), indent=1)
    T = strata_term(W)
    py = strata_python(T)
    e = {k: v for k, v in strata_env(W).items() if k in ("HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                                                       "LOCALAPPDATA", "STRATA_DATA_DIR", "STRATA_NO_PATH")}
    files = [os.path.join(W, "m", m, MODELS[m][0][2].split("/")[-1])] if m == "ink" else \
        [os.path.join(W, "m", "old", os.path.basename(STRATA_OLD[m][2])), os.path.join(W, "m", "q4shared", os.path.basename(S2[2]))]
    return {"name": "S_def", "cmd": [py, "-m", "serve.server", "--engine", "strata", "--config", p, "--host", "127.0.0.1", "--port", "8090",
                                     "--parallel", str(c.get("parallel") or 1)], "cwd": T, "port": 8090, "health_key": "loaded",
            "ready_s": 2400, "env": e, "files": files, "extra_body": EX}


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
        if flags is not None and ((f.startswith("-") and f not in flags) or (mainline and f == "--moe-cache-mib" and n and argv[i + 1] == "auto")):
            dropped.append(" ".join(argv[i:i + 1 + n]))
        else:
            out += argv[i:i + 1 + n]
        i += 1 + n
    return out, dropped


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--r11-art", default="")
    ap.add_argument("--strata", default="1")
    ap.add_argument("--vk-arch", default="", help="Vulkan-only follow-up: the U_r11 Vulkan bundle (tar.gz / zip); arms U_r11v, U_r10v, U_r11v_aa")
    ap.add_argument("--vk-src", default="", help="label of where --vk-arch came from (recorded in status.json)")
    ap.add_argument("--dry", default="", help="local dry run: FAKEDIR with fake assets (dl/) and a fake server")
    ap.add_argument("--studio-src", default="", help="an existing unsloth checkout (dry run)")
    a = ap.parse_args()
    DRY = a.dry or None
    load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    models = a.models.split(",")
    strata_on = a.strata == "1" and any(m in STRATA_FAM for m in models)
    A = ASSETS[a.os]
    VK = bool(a.vk_arch)
    if VK:  # only the round-10 Vulkan release is fetched; no mainline, no ROCm runtime, no Strata
        A = {"r10v": A["r10v"]}; strata_on = False
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()]
    mj, links = model_jobs(W, models, strata_on)
    t0 = time.time()
    status = {"models": models, "os": a.os, "notes": []}
    with cf.ThreadPoolExecutor(8) as ex:
        bfuts = [ex.submit(fetch, *j) for j in jobs]
        mfuts = [ex.submit(fetch, *j) for j in mj]
        rt = ex.submit(rocm_runtime, W, O) if not VK else ex.submit(lambda: [])
        cap = ex.submit(capture_python, W, O)
        st = ex.submit(strata_install, W, O) if strata_on else None
        for f in bfuts + mfuts:
            try:
                log(f.result())
            except Exception as e:
                log("FETCH FAILED", e); status["notes"].append("fetch failed: %s" % e)
        rdirs = rt.result()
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
        except Exception as e:
            log("unpack", k, "failed", e); status["notes"].append("unpack %s failed: %s" % (k, e))
    if VK:
        bins["r11v"] = unpack(a.vk_arch, os.path.join(W, "bins", "r11v"))
        import hashlib as _h
        status["r11v_source"] = "%s sha256 %s" % (a.vk_src or a.vk_arch, _h.sha256(open(a.vk_arch, "rb").read()).hexdigest())
        log("r11v", status["r11v_source"])
    elif a.r11_art and os.path.exists(a.r11_art) and "r10" in bins:
        bins["r11"] = overlay_r11(W, O, bins["r10"], a.r11_art)
    else:
        status["notes"].append("U_r11 not available (build artifact missing: %r)" % a.r11_art); log(status["notes"][-1])
    extra["m"] = rdirs
    for k in list(bins):
        out = probe(k, bins[k], O, extra.get(k, ()))
        if not DRY and not has_gpu(out, vk=k in ("r10v", "mv", "r11v")):
            status["notes"].append("%s lists no GPU device: dropped" % k); log("WARNING", status["notes"][-1]); bins.pop(k)
    if "r11" in bins and "r10" in bins:
        v11 = open(os.path.join(O, "version_r11.txt"), encoding="utf-8").read(); v10 = open(os.path.join(O, "version_r10.txt"), encoding="utf-8").read()
        vl = lambda t: [x for x in t.splitlines() if x.startswith("version")]  # noqa: E731
        status["r11_version"] = vl(v11); status["r10_version"] = vl(v10)
        if vl(v11) == vl(v10):
            status["notes"].append("WARNING: r11 --version equals r10 (overlay may not have engaged)")
    # ---- Vulkan driver (Linux: Mesa / RADV package + vulkaninfo; Windows: the WMI driver version is in the job's gpu_wmi.txt)
    if not WIN:
        dv = ""
        for c in (["vulkaninfo", "--summary"], ["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", "mesa-vulkan-drivers", "libvulkan1", "mesa-libgallium"],
                  ["sh", "-c", "ls -la /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>&1; cat /usr/share/vulkan/icd.d/radeon_icd*.json 2>&1 | head -20"]):
            try:
                r = subprocess.run(c, capture_output=True, text=True, timeout=120)
                dv += "$ %s (rc %s)\n%s%s\n" % (" ".join(c), r.returncode, r.stdout[-4000:], r.stderr[-800:])
            except Exception as e:
                dv += "$ %s: %s\n" % (" ".join(c), e)
        open(os.path.join(O, "vk_driver.txt"), "w", encoding="utf-8").write(dv); log("vulkan driver\n" + dv[-3000:])
    # ---- Studio capture (plan-only) from unsloth main, the U_r11 binary (else r10) for its --help probes, ROCm torch importable
    caps = {}
    sb = bins.get("r11") or bins.get("r10")
    try:
        src = a.studio_src or os.path.join(W, "unsloth")
        if not a.studio_src:
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        cl = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        log("studio", cl); status["studio_commit"] = cl; status["torch_gpu"] = cap_gpu
        # which llama.cpp bundle Studio's installer would pick on this host (install_llama_prebuilt.py: host probe, no download)
        pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                            text=True, timeout=900, encoding="utf-8", errors="replace")
        open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
        log("studio backend probe rc", pb.returncode, (pb.stdout + pb.stderr)[-3000:])
        caps_by = {"hip": sb, "vk": bins.get("r10v")}
        for m in models:
            mp = os.path.join(W, "m", m, os.path.basename(MODELS[m][0][2]))
            for t, spec, fb in (("st", "auto", "hip"), ("st0", "off", "hip"), ("stvk", "auto", "vk"), ("st0vk", "off", "vk")):
                if not caps_by.get(fb):
                    continue
                j = os.path.join(O, "sargv", "%s_%s.json" % (m, t)); os.makedirs(os.path.dirname(j), exist_ok=True)
                e = env_for(caps_by[fb]); e["PYTHONDONTWRITEBYTECODE"] = "1"
                r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                    "--fakebin", os.path.join(caps_by[fb], "llama-server" + EXE), "--model", mp, "--ctx", "0", "--spec", spec,
                                    "--label", "%s_%s" % (m, t), "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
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
    # ---- Strata default launches (one at a time, before the bench: each loads its model once)
    sj = {}
    if strata_on:
        for m in models:
            if m in STRATA_FAM:
                try:
                    sj[m] = strata_setup(W, O, m, scli)
                except Exception as e:
                    log("strata setup", m, "failed", e)
                if not sj.get(m):
                    status["notes"].append("S_def %s: Strata did not install or launch headless (see strata_install.log / strata_setup_%s.log)" % (m, m))
    # ---- plan
    hf_ = {k: flags_of(O, k) for k in bins}
    groups, notes = [], {}
    ref = "U_r11v" if VK else ("U_r11" if "r11" in bins else "U_r10")
    for gi, m in enumerate(models):
        md = os.path.join(W, "m", m)
        main_f = os.path.join(md, os.path.basename(MODELS[m][0][2]))
        files = [main_f] + ([os.path.join(md, f[1]) for f in MODELS[m] if f[0] == "S2"])
        S = caps.get(m, {})
        if VK and "stvk" in S:
            S.setdefault("st", S["stvk"])
        if "st" not in S:
            status["notes"].append("%s: no Studio capture, U and M arms skipped" % m); continue
        arms = []
        senv = {k: v for k, v in S["st"]["env"].items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
        status.setdefault("studio_env_kept", {})[m] = senv
        status.setdefault("studio_env_all", {})[m] = {k: v for k, v in S["st"]["env"].items() if k not in ("PATH", "LD_LIBRARY_PATH")}

        def mk(name, b, argv, env_extra=None, mainline=False):
            if b not in bins:
                notes[name] = ["SKIPPED: no bin %s" % b]; return
            av, dropped = filt(list(argv), hf_.get(b), mainline=mainline)
            env = {}
            if WIN:
                env["PATH"] = os.pathsep.join([bins[b]] + (extra.get(b) or []) + [os.environ.get("PATH", "")])
            else:
                env["LD_LIBRARY_PATH"] = os.pathsep.join([bins[b]] + (extra.get(b) or []) + [os.environ.get("LD_LIBRARY_PATH", "")])
            env.update(env_extra or {})
            arms.append({"name": name, "cmd": [os.path.join(bins[b], "llama-server" + EXE), "-m", main_f, "--host", "127.0.0.1", "--port", str(PORT)] + av,
                         "port": PORT, "ready_s": 1200, "extra_body": EX, "env": env, "files": files, "dropped": dropped})
            notes["%s/%s" % (m, name)] = dropped

        stv = S.get("stvk", S["st"])["argv"]; st0v = S.get("st0vk", S.get("st0", S["st"]))["argv"]
        senvv = {k: v for k, v in S.get("stvk", S["st"])["env"].items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
        st = S["st"]["argv"]; st0 = S.get("st0", S["st"])["argv"]
        if VK:
            mk("U_r11v", "r11v", stv, senvv); mk("U_r10v", "r10v", stv, senvv); mk("U_r11v_aa", "r11v", stv, senvv)
            groups.append({"name": m, "arms": arms})
            for x in arms:
                log(m, x["name"], " ".join(x["cmd"]))
            continue
        mk("U_r11", "r11", st, senv)
        mk("U_r10", "r10", st, senv)
        for sfx, b, a_st, a_st0 in (("", "m", st, st0), ("v", "mv", stv, st0v)):
            mk("M_m0" + sfx, b, a_st0, mainline=True)
            argv = list(a_st)
            argv = [x.replace("dspark-Inkling-2-Mini-Q8_0_Old.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf") for x in argv]
            if "--spec-type" not in argv or argv[argv.index("--spec-type") + 1] == "none":  # mkplan.py: Studio names no drafter
                if "--spec-type" in argv:
                    k = argv.index("--spec-type"); del argv[k:k + 2]
                argv = [x for x in argv if x != "--spec-default"]
                if m == "ink":
                    argv += ["--model-draft", os.path.join(md, "dspark-Inkling-2-Mini-Q8_0.gguf"), "--spec-type", "draft-dspark", "--spec-draft-n-max", "2"]
                elif m == "g26":
                    argv += ["--model-draft", os.path.join(md, "mtp-gemma-4-26B-A4B-it.gguf"), "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
                else:
                    argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
            mk("M_mtp" + sfx, b, argv, mainline=True)
        mk("U_r10v", "r10v", stv, senvv)
        if m in sj and sj[m]:
            arms.append(strata_arm(W, O, m, sj[m]))
        if gi == 0:
            mk(ref + "_aa", "r11" if ref == "U_r11" else "r10", st, senv)
        groups.append({"name": m, "arms": arms})
        for x in arms:
            log(m, x["name"], " ".join(x["cmd"]), ("DROPPED: %s" % x.get("dropped")) if x.get("dropped") else "")
    if DRY:  # sparse header copies: no page-cache pre-read
        for g in groups:
            for x in g["arms"]:
                x["files"] = []
    plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": a.rounds, "groups": groups, "scens": ["pp8k", "d0", "d16k", "chat"],
            "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}
    pp = os.path.join(O, "plan.json"); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
    status["drops"] = notes; status["ref"] = ref
    json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    log("status", json.dumps(status)[:4000])
    e = dict(os.environ); e["QB_NDEC"] = "192"
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e)
    log("h8bench rc", rc)
    for g in groups:
        d = os.path.join(O, "bench", g["name"])
        if os.path.exists(os.path.join(d, "rows.jsonl")):
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, ref], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            open(os.path.join(O, "summ_%s.md" % g["name"]), "w", encoding="utf-8").write(r.stdout + r.stderr); log(g["name"], "\n" + r.stdout)
    print("=== F3AMD DONE ===", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
