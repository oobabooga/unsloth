#!/usr/bin/env python3
"""i24596.py: unslothai/unsloth#24596 head-to-head on one AMD CI gfx1151 (Radeon 8060S, Strix Halo) Linux runner.

Studio's own Auto launch of Qwen4-35B-A3B UD-Q4_K_XL (argv captured plan-only on THIS host from unsloth main, real
detection, ROCm torch importable) on the r14.2 prebuilts (b13171-mix-036ab38 Vulkan and ROCm gfx1151), and optionally
AMD hrx-loom 0.3.0 `loom-serve` (pip wheel from PyPI) with a model card the reporter used.

Arms (one group "q4q4"; every launch a fresh server, rounds rotated, same prompts, temperature 0, thinking off):
  U_vk      Studio Auto argv, Vulkan bundle (the backend Studio Auto installs on Linux gfx1151)
  U_vk_aa   A/A repeat of U_vk (noise floor)
  U_vk0     Studio spec-off argv, Vulkan (MTP gain = U_vk / U_vk0)
  U_hip     Studio Auto argv captured against the ROCm gfx1151 bundle (what HIP would give)
  U_vk_v    U_vk minus `--verbosity 4` (debug logging cost check)
  L_loom    loom-serve (only with --loom-card; dropped otherwise)
Scenarios: pp8k (prefill 8192), d0 (512 out), d16k (16k fill + 512 out), chat (3 turns x 512 out). Client clock from the
OpenAI stream (TTFT, decode tok/s, wall) plus llama-server timings (srv_dec, draft_n / draft_n_accepted = MTP acceptance).
Then llama-bench (no spec) tg128 / pp512 per bundle as a kernel-level reference.

No token or secret is used: public GitHub release assets (sha256 = GitHub digest), public HF files at a pinned revision
(sha256 = LFS), public PyPI wheels, AMD's public ROCm torch index.
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
EX = {"chat_template_kwargs": {"enable_thinking": False}}
TAG = "b13171-mix-036ab38"  # r14.2, Latest on 2026-12-19
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
# Windows copy (kit_win): the Windows x64 bundles of the same release (sha256 = GitHub asset digest, 2026-12-19).
ASSETS = {"vk": (REL + "app-%s-windows-x64-vulkan.zip" % TAG, "d2f37e8814f283af8f75ec906319995f8c0a18666cd93e35207f2776a6864280"),
          "hip": (REL + "app-%s-windows-x64-rocm-gfx1151.zip" % TAG, "f38f73d4694f337200eb9eeb9203dc3e11d55cbb143e81c57155334e3e385def")}
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
SERVER = "llama-server" + EXE
LIBVAR = "PATH" if WIN else "LD_LIBRARY_PATH"
Q4 = "unsloth/Qwen4-35B-A3B-GGUF"; REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FILES = ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
         "mmproj-F16.gguf"]  # Studio loads the F16 projector beside the model (as the reporter's Studio does)
G4 = "unsloth/gemma-4-26B-A4B-it-GGUF"; G4REV = "c099eb48e663fd284577b04978a94ffccb261841"
G4FILES = {"gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf": "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c",
           "mtp-gemma-4-26B-A4B-it.gguf": "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b",  # root mirror Studio picks
           "mmproj-F16.gguf": "418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f"}
# UMA mode (#10381 retest): ROCm llama-server with GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 forced on Studio's full-offload argv
# (-ngl -1 --fit off: the only argv on which Studio sets that variable, see _unified_need_now / _launch_forces_full_offload),
# C_* = the same argv without it. Server logs are scanned for the old k_set_rows / HSA fault.
UMA_ARMS = ("UMA_q4", "C_q4", "UMA_g4", "C_g4")
CRASH_RE = r"k_set_rows|Memory access fault|HSA_STATUS_ERROR|hipErrorIllegalAddress|illegal memory access|Segmentation fault|core dumped|GGML_ASSERT|SIGSEGV|SIGABRT|ROCm error|HIP error|CUDA error"
WIN_TORCH_IDX = "https://repo.amd.com/rocm/whl-multi-arch/"
WIN_TORCH_SPEC = "torch[device-gfx1151]==2.11.0+rocm7.14.0"
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart", "pyyaml", "requests", "sqlalchemy", "aiofiles", "uvicorn", "orjson"]
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1}
PORT = int(os.environ.get("I24596_PORT", "18431"))
LOOM_PORT = 18432
DRY = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    croot = os.environ.get("AMD_CI_CACHE_ROOT")  # per-machine cache that outlives the job (same layout as the FLEET kits)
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
                last = "SHA_BAD %s got %s" % (url, h.hexdigest()); continue
            open(dest + ".ok", "w").close()
            msg = "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
            if cf_ and n > 1e9:
                try:
                    os.makedirs(os.path.dirname(cf_), exist_ok=True)
                    if shutil.disk_usage(os.path.dirname(cf_)).free > n + 80 * 2 ** 30:
                        try:
                            os.link(dest, cf_)
                        except OSError:
                            shutil.copyfile(dest, cf_)
                        open(cf_ + ".ok", "w").close(); msg += " cached"
                except Exception as e:  # noqa: BLE001
                    msg += " cache_write_failed %s" % e
            return msg
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def unpack(arc, dest):
    os.makedirs(dest, exist_ok=True)
    if arc.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(dest)
    else:
        tarfile.open(arc).extractall(dest)
    return os.path.dirname(next(os.path.join(r, SERVER) for r, _, fs in os.walk(dest) if SERVER in fs))


def env_for(d):
    e = dict(os.environ); e[LIBVAR] = os.pathsep.join([d, e.get(LIBVAR, "")]); return e


def probe(name, d, O):
    out = ""
    for args in (["--version"], ["--list-devices"], ["--help"]):
        try:
            r = subprocess.run([os.path.join(d, SERVER)] + args, capture_output=True, text=True, env=env_for(d), timeout=300,
                               encoding="utf-8", errors="replace")
            t = r.stdout + r.stderr
            if args == ["--help"]:
                open(os.path.join(O, "help_%s.txt" % name), "w", encoding="utf-8").write(t); continue
            out += "$ %s %s (rc %s)\n%s\n" % (name, " ".join(args), r.returncode, t[-2500:])
        except Exception as e:  # noqa: BLE001
            out += "$ %s %s: %s\n" % (name, " ".join(args), e)
    open(os.path.join(O, "version_%s.txt" % name), "w", encoding="utf-8").write(out); log(out)
    return out


def flags_of(O, name):
    try:
        f = set(re.findall(r"(?<![\w-])(--?[a-zA-Z][\w-]*)", open(os.path.join(O, "help_%s.txt" % name), encoding="utf-8", errors="replace").read()))
        return f if len(f) >= 50 else None
    except Exception:  # noqa: BLE001
        return None


def venv(W, name, base=None):
    vd = os.path.join(W, name); py = os.path.join(vd, "Scripts", "python.exe") if WIN else os.path.join(vd, "bin", "python")
    if not os.path.exists(py):
        subprocess.run([base or sys.executable, "-m", "venv", vd], check=True, timeout=600)
        subprocess.run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], timeout=600)
    return vd, py


def pip(py, args, O, tag, timeout=2400):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}; e["PIP_CONFIG_FILE"] = os.devnull
    r = subprocess.run([py, "-m", "pip", "install", "--disable-pip-version-check"] + args, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace", env=e)
    open(os.path.join(O, "pip_%s.log" % tag), "a", encoding="utf-8").write("$ %s\nrc %s\n%s\n%s\n" % (args, r.returncode, r.stdout[-6000:], r.stderr[-6000:]))
    log("pip", tag, "rc", r.returncode, r.stderr[-600:] if r.returncode else "")
    return r.returncode == 0


def capture_python(W, O):
    """Studio capture venv WITH ROCm torch (Studio on a Linux AMD box has it), then Studio's backend deps."""
    if DRY:
        return sys.executable, False
    ok = False
    if WIN:  # Studio's install.ps1 on gfx1151: AMD multi-arch index, torch[device-gfx1151]==2.11.0+rocm7.14.0 (unsloth main 668f285b)
        vd = os.path.join(W, "venv_cap"); py = os.path.join(vd, "Scripts", "python.exe")
        hc = os.path.join(os.environ.get("GITHUB_WORKSPACE", os.path.dirname(HERE)), "amd_ci", "lib", "host_cache.py")
        r = subprocess.run([sys.executable, hc, "torch-venv", "--python", sys.executable, "--dest", vd, "--index", WIN_TORCH_IDX,
                            "--extra-index", "https://pypi.org/simple", "--spec", WIN_TORCH_SPEC], capture_output=True, text=True,
                           timeout=3600, encoding="utf-8", errors="replace")
        open(os.path.join(O, "pip_torch.log"), "a", encoding="utf-8").write("$ host_cache torch-venv %s\nrc %s\n%s\n%s\n" % (
            WIN_TORCH_SPEC, r.returncode, r.stdout[-6000:], r.stderr[-6000:]))
        log("torch-venv rc", r.returncode, (r.stdout + r.stderr)[-800:])
        ok = r.returncode == 0 and os.path.exists(py)
        if ok:  # a cache clone is `venv --without-pip`: pip back for Studio's backend deps
            subprocess.run([py, "-m", "ensurepip", "--upgrade"], capture_output=True, timeout=900)
        if not ok:  # fallback: plain venv, the gfx1151 family index with install.ps1's torch floor map
            vd, py = venv(W, "venv_cap2")
            ok = pip(py, ["--index-url", TORCH_IDX[0], "--extra-index-url", "https://pypi.org/simple", "torch>=2.11.0,<2.12.0", "numpy"],
                     O, "torch", timeout=3000)
        idxs = []
    else:
        vd, py = venv(W, "venv_cap"); idxs = TORCH_IDX
    for idx in idxs:
        if pip(py, ["--no-deps", "--index-url", idx, "torch"], O, "torch", timeout=3000):
            pip(py, ["--index-url", idx, "--extra-index-url", "https://pypi.org/simple", "torch", "numpy"], O, "torch", timeout=3000)
            ok = True; break
    t = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available(), "
                        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], capture_output=True, text=True, timeout=600)
    msg = "torch install ok=%s: %s %s" % (ok, t.stdout.strip(), t.stderr[-800:])
    open(os.path.join(O, "torch_check.txt"), "w", encoding="utf-8").write(msg); log(msg)
    pip(py, ["-q"] + CAP_DEPS, O, "capdeps")
    return py, ("True" in t.stdout)


def loom_model_id(mj):
    try:
        return json.load(open(mj, encoding="utf-8"))["model"]["id"]
    except Exception:
        return None


def loom_setup(W, O, card, preset, device):
    """hrx-loom 0.3.0 from PyPI into its own venv, model via loom-fetch (anonymous HF), loom-serve --help logged."""
    lg = open(os.path.join(O, "loom_setup.log"), "a", encoding="utf-8")
    py3 = shutil.which("python3.12") or shutil.which("python3") or sys.executable
    vd, py = venv(W, "venv_loom", py3)
    if not pip(py, ["--index-url", "https://pypi.org/simple", "hrx-loom[hf]==0.3.0"], O, "loom"):
        return None
    bd = os.path.join(vd, "bin")
    for c in ([os.path.join(bd, "amdf-info"), "--format=json"], [os.path.join(bd, "loom-run"), "--list_drivers"], [os.path.join(bd, "loom-serve"), "--help"]):
        r = subprocess.run(c, capture_output=True, text=True, timeout=600, encoding="utf-8", errors="replace")
        lg.write("$ %s (rc %s)\n%s\n%s\n" % (" ".join(c), r.returncode, r.stdout[-8000:], r.stderr[-3000:])); lg.flush()
    md = os.path.join(W, "loom_model")
    t0 = time.time()
    # loom-fun card README form: loom-fetch huggingface:<repo>:<preset> --output=DIR; library form: loom-fetch <url> --preset P.
    fetch = [card + ":" + preset] if card.startswith("huggingface:") else [card, "--preset=" + preset]
    r = subprocess.run([os.path.join(bd, "loom-fetch"), *fetch, "--output=" + md], capture_output=True, text=True,
                       timeout=5400, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    lg.write("$ loom-fetch %s --preset=%s (rc %s, %.0f s)\n%s\n%s\n" % (card, preset, r.returncode, time.time() - t0, r.stdout[-6000:], r.stderr[-6000:]))
    lg.close()
    mj = os.path.join(md, "model.json")
    if r.returncode or not os.path.exists(mj):
        return None
    help_t = open(os.path.join(O, "loom_setup.log"), encoding="utf-8").read()
    cmd = [os.path.join(bd, "loom-serve"), "--model=" + mj, "--device=" + device]
    if "--port" in help_t:
        cmd.append("--port=%d" % LOOM_PORT)
    if "--host" in help_t:
        cmd.append("--host=127.0.0.1")
    if "--preset" in help_t:
        cmd.append("--preset=" + preset)
    if "--pool_backing" in help_t:
        cmd.append("--pool_backing=fixed")
    port = LOOM_PORT if "--port" in help_t else 8080
    return {"name": "L_loom", "cmd": cmd, "port": port, "health": "/v1/models", "ready_s": 3600,
            "extra_body": {"enable_thinking": False, "_drop": ["top_p", "seed"], "_model_from": "/v1/models",
                           "_model_fallback": loom_model_id(mj)}, "env": {}, "files": []}


def crash_report(d, O):
    """Per arm and round: server alive at the end, request errors, fault lines in the server log."""
    out = []
    rows = [json.loads(l) for l in open(os.path.join(d, "rows.jsonl"), encoding="utf-8")] if os.path.exists(os.path.join(d, "rows.jsonl")) else []
    for lf in sorted(glob.glob(os.path.join(d, "srv_*_r*.log"))):
        m = re.match(r"srv_(.+)_r(\d+)\.log$", os.path.basename(lf))
        arm, rnd = m.group(1), int(m.group(2))
        txt = open(lf, encoding="utf-8", errors="replace").read()
        hits = [ln.strip()[:300] for ln in txt.splitlines() if re.search(CRASH_RE, ln)]
        mine = [r for r in rows if r.get("arm") == arm and r.get("round") == rnd]
        ok = sum(r.get("status") == "ok" for r in mine)
        bad = [r for r in mine if r.get("status") not in ("ok", "peak")]
        peak = [r for r in mine if r.get("status") == "peak"]
        alive = peak[0].get("alive") if peak else None
        verdict = "CRASH" if (hits or bad or alive is False) else "clean"
        out.append("%s r%d: %s ok_requests=%d errors=%d alive_at_end=%s peak_mib=%s fault_lines=%d\n%s" % (
            arm, rnd, verdict, ok, len(bad), alive, peak[0].get("vram_mib") if peak else None, len(hits),
            "".join("    %s\n" % h for h in hits[:8]) + "".join("    err %s %s\n" % (r.get("scen"), r.get("err") or r.get("status")) for r in bad[:6])))
    rep = "".join(out) or "no server logs\n"
    open(os.path.join(O, "crash_report.txt"), "w", encoding="utf-8").write(rep)
    log("crash report\n" + rep)


def clean(argv):
    a = argv[1:]; out = []; i = 0
    while i < len(a):
        if a[i] in DROP:
            i += 1 + DROP[a[i]]; continue
        out.append(a[i]); i += 1
    return out


def without(argv, flag, nval=1):
    out, i = [], 0
    while i < len(argv):
        if argv[i] == flag:
            i += 1 + nval; continue
        out.append(argv[i]); i += 1
    return out


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="U_vk,U_vk_aa,U_vk0,U_hip,U_vk_v,L_loom", help="drop an arm by leaving it out")
    ap.add_argument("--loom-card", default="", help="Loom model card path / URL for Qwen4-35B-A3B (none in the v0.3.0 catalog)")
    ap.add_argument("--loom-preset", default="vision-mtp-512k")
    ap.add_argument("--loom-device", default="amdgpu://?completion_spin_ns=4294967295", help="amdgpu (native) or vulkan")
    ap.add_argument("--dry", default="", help="local dry run: DIR with bin/ (fake llama-server) and models/ (header-only GGUFs)")
    ap.add_argument("--studio-src", default="")
    a = ap.parse_args()
    DRY = os.path.abspath(a.dry) if a.dry else None
    want = set(a.arms.split(","))
    uma = any(x in UMA_ARMS for x in want)
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    sh = json.load(open(os.path.join(HERE, "model_sha.json"), encoding="utf-8"))
    md = os.path.join(W, "m", "q4q4")
    status = {"tag": TAG, "rev": REV, "notes": [], "arms_wanted": sorted(want)}
    t0 = time.time()
    with cf.ThreadPoolExecutor(6) as ex:
        if DRY:
            bins = {k: os.path.join(DRY, "bin_" + k) for k in ASSETS}
            os.makedirs(md, exist_ok=True)
            for f in FILES:
                src = os.path.join(DRY, "models", os.path.basename(f))
                if os.path.exists(src) and not os.path.exists(os.path.join(md, os.path.basename(f))):
                    os.symlink(src, os.path.join(md, os.path.basename(f)))
            futs = []
        else:
            need = [k for k in ASSETS if not uma or k == "hip"]
            futs = [ex.submit(fetch, ASSETS[k][0], os.path.join(W, "dl", os.path.basename(ASSETS[k][0])), ASSETS[k][1]) for k in need]
            if any(x.endswith("_g4") for x in want):
                futs += [ex.submit(fetch, "https://huggingface.co/%s/resolve/%s/%s" % (G4, G4REV, f), os.path.join(W, "m", "g4", f), h)
                         for f, h in G4FILES.items()]
            futs += [ex.submit(fetch, "https://huggingface.co/%s/resolve/%s/%s" % (Q4, REV, f), os.path.join(md, os.path.basename(f)),
                               sh["%s@%s/%s" % (Q4, REV, f)][0]) for f in FILES]
        cap = ex.submit(capture_python, W, O)
        lm = ex.submit(loom_setup, W, O, a.loom_card, a.loom_preset, a.loom_device) if (a.loom_card and "L_loom" in want and not DRY) else None
        for f in futs:
            try:
                log(f.result())
            except Exception as e:  # noqa: BLE001
                log("FETCH FAILED", e); status["notes"].append("fetch failed: %s" % e)
        cap_py, cap_gpu = cap.result()
        loom_arm = None
        if lm:
            try:
                loom_arm = lm.result()
            except Exception as e:  # noqa: BLE001
                status["notes"].append("loom setup raised %r" % e)
            if not loom_arm:
                status["notes"].append("L_loom dropped: install / loom-fetch failed (out/loom_setup.log)")
        elif "L_loom" in want:
            status["notes"].append("L_loom dropped: no --loom-card (hrx-loom-library v0.3.0 has no Qwen4-35B-A3B card)")
    log("downloads + installs done in %.0f s" % (time.time() - t0))
    if not DRY:
        bins = {}
        for k, (u, _s) in ASSETS.items():
            if uma and k != "hip":
                continue
            try:
                bins[k] = unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k))
            except Exception as e:  # noqa: BLE001
                status["notes"].append("unpack %s failed: %s" % (k, e))
    for k in list(bins):
        out = probe(k, bins[k], O)
        if not DRY and not any(t in out for t in (("Vulkan0",) if k == "vk" else ("ROCm0", "HIP0"))):
            status["notes"].append("%s lists no GPU device: dropped" % k); log("WARNING", status["notes"][-1]); bins.pop(k)
    if not DRY:  # Vulkan driver identity (Mesa RADV version decides a lot of Vulkan decode speed)
        dv = ""
        for c in (["vulkaninfo", "--summary"], ["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", "mesa-vulkan-drivers", "libvulkan1"],
                  ["sh", "-c", "cat /sys/module/amdgpu/parameters/gttsize /sys/module/ttm/parameters/pages_limit 2>&1; "
                               "cat /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total 2>&1"]):
            try:
                r = subprocess.run(c, capture_output=True, text=True, timeout=120)
                dv += "$ %s (rc %s)\n%s%s\n" % (" ".join(c), r.returncode, r.stdout[-5000:], r.stderr[-800:])
            except Exception as e:  # noqa: BLE001
                dv += "$ %s: %s\n" % (" ".join(c), e)
        open(os.path.join(O, "vk_driver.txt"), "w", encoding="utf-8").write(dv); log("vulkan driver\n" + dv[-3000:])
    # ---- Studio: Auto backend decision on this host + plan-only argv against each bundle's real --help
    caps = {}
    try:
        src = a.studio_src or os.path.join(W, "unsloth")
        if not a.studio_src:
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        cl = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        status["studio_commit"] = cl; status["torch_gpu"] = cap_gpu; log("studio", cl)
        pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                            text=True, timeout=900, encoding="utf-8", errors="replace")
        open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
        log("studio backend probe rc", pb.returncode, (pb.stdout + pb.stderr)[-3000:])
        mp = os.path.join(md, os.path.basename(FILES[0]))
        g4p = os.path.join(W, "m", "g4", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
        for t, spec, b in (("stvk", "auto", "vk"), ("st0vk", "off", "vk"), ("sthip", "auto", "hip"), ("st0hip", "off", "hip"),
                           ("sthip_g4", "auto", "hip")):
            if b not in bins:
                continue
            if t == "sthip_g4" and not os.path.exists(g4p):
                continue
            mp = g4p if t.endswith("_g4") else os.path.join(md, os.path.basename(FILES[0]))
            j = os.path.join(O, "sargv", "%s.json" % t); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = env_for(bins[b]); e["PYTHONDONTWRITEBYTECODE"] = "1"
            if DRY:
                e["FAKE_GPU"] = "AMD Radeon 8060S Graphics|98304|96000|0.0|0|0|4|16|16"
            r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", os.path.join(bins[b], "llama-server"), "--model", mp, "--ctx", "0", "--spec", spec, "--label", t,
                                "--out-json", j], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            pl = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith("[plan]")]
            log("capture", t, "rc", r.returncode, pl[-1][:3000] if pl else (r.stdout + r.stderr)[-2500:])
            if r.returncode == 0 and os.path.exists(j):
                rj = json.load(open(j, encoding="utf-8"))
                if rj.get("argv"):
                    caps[t] = {"argv": clean(rj["argv"]), "env": rj.get("env_added") or {}}
    except Exception as e:  # noqa: BLE001
        log("studio capture failed:", type(e).__name__, e); status["notes"].append("studio capture failed: %s" % e)
    json.dump(caps, open(os.path.join(O, "STUDIO.json"), "w", encoding="utf-8"), indent=1)
    # ---- arms
    files = [os.path.join(md, os.path.basename(f)) for f in FILES[:2]]
    arms = []

    def mk(name, b, cap, edit=None, extra_env=None, model=None):
        if name not in want:
            return
        if b not in bins or cap not in caps:
            status["notes"].append("%s skipped: bundle %s or capture %s missing" % (name, b, cap)); return
        argv = list(caps[cap]["argv"])
        if edit:
            argv = edit(argv)
        env = {"LD_LIBRARY_PATH": os.pathsep.join([bins[b], os.environ.get("LD_LIBRARY_PATH", "")])}
        env.update({k: v for k, v in caps[cap]["env"].items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_", "RADV_", "MESA_"))})
        if extra_env is not None:
            env.pop("GGML_CUDA_ENABLE_UNIFIED_MEMORY", None)
            env.update(extra_env)
        mfiles = model or files
        arms.append({"name": name, "cmd": [os.path.join(bins[b], "llama-server"), "-m", mfiles[0], "--host", "127.0.0.1", "--port", str(PORT)] + argv,
                     "port": PORT, "ready_s": 1500, "extra_body": EX, "env": env, "files": mfiles})

    g4files = [os.path.join(W, "m", "g4", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")]
    mk("UMA_q4", "hip", "sthip", extra_env={"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"})
    mk("C_q4", "hip", "sthip", extra_env={})
    mk("UMA_g4", "hip", "sthip_g4", extra_env={"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}, model=g4files)
    mk("C_g4", "hip", "sthip_g4", extra_env={}, model=g4files)
    mk("U_vk", "vk", "stvk")
    mk("U_hip", "hip", "sthip")
    mk("U_vk0", "vk", "st0vk")
    mk("U_vk_v", "vk", "stvk", lambda v: without(v, "--verbosity"))
    if loom_arm and "L_loom" in want:
        arms.append(loom_arm)
    mk("U_vk_aa", "vk", "stvk")
    for x in arms:
        log("arm", x["name"], " ".join(x["cmd"]), "env", json.dumps({k: v for k, v in x["env"].items() if k != "LD_LIBRARY_PATH"}))
    plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": a.rounds, "groups": [{"name": "q4q4", "arms": arms}],
            "scens": ["pp8k", "d16k", "chat"] if uma else ["pp8k", "d0", "d16k", "chat"], "mem": "amdgpu", "idle_mib": 10 ** 9}
    if DRY:
        for x in arms:
            x["files"] = []
    pp = os.path.join(O, "plan.json"); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
    json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    log("status", json.dumps(status)[:4000])
    if not arms:
        log("no arms"); sys.exit(2)
    e = dict(os.environ); e["QB_NDEC"] = "512"; e["QB_CHAT_N"] = "512"
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e)
    log("h8bench rc", rc)
    d = os.path.join(O, "bench", "q4q4")
    if os.path.exists(os.path.join(d, "rows.jsonl")):
        r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "U_vk"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        open(os.path.join(O, "summ_q4q4.md"), "w", encoding="utf-8").write(r.stdout + r.stderr); log("\n" + r.stdout + r.stderr[-2000:])
    if uma:
        crash_report(d, O)
    # ---- llama-bench (no spec, -fa 1, all layers on the GPU): kernel-level Vulkan vs HIP on the same file
    if not DRY and not uma:
        kb = ""
        for b in ("vk", "hip"):
            lb = os.path.join(bins.get(b, ""), "llama-bench")
            if b not in bins or not os.path.exists(lb):
                kb += "%s: no llama-bench in the bundle\n" % b; continue
            for extra in ([], ["-lm", "none"]):
                c = [lb, "-m", files[0], "-ngl", "99", "-fa", "1", "-p", "512", "-n", "128", "-r", "3", "-o", "jsonl"] + extra
                try:
                    r = subprocess.run(c, capture_output=True, text=True, env=env_for(bins[b]), timeout=1200, encoding="utf-8", errors="replace")
                    kb += "$ [%s] %s (rc %s)\n%s\n%s\n" % (b, " ".join(c[1:]), r.returncode, r.stdout[-4000:], r.stderr[-1500:])
                except Exception as e:  # noqa: BLE001
                    kb += "$ [%s] %s: %s\n" % (b, " ".join(c[1:]), e)
        open(os.path.join(O, "llama_bench.txt"), "w", encoding="utf-8").write(kb); log("llama-bench\n" + kb[-6000:])
    print("=== I24596 DONE ===", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
