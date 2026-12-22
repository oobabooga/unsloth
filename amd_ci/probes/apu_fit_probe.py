"""Real Studio load_model argv + real llama.cpp fitter on this host, with RAM held. Loads no weights."""
import argparse, json, os, re, shutil, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path

MIB = 1024 * 1024
HERE = Path(__file__).resolve().parent
TAG = "b13171-mix-036ab38"
URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-windows-x64-rocm-gfx1151.zip"
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--server")
a = ap.parse_args()
WIN = sys.platform == "win32"
work = Path(os.environ.get("AMD_CI_WORK") or HERE.parent) / "apu_fit"
work.mkdir(parents=True, exist_ok=True)
obs = {"state": a.state, "platform": sys.platform, "cells": {}}


def bundle():
    if a.server:
        return Path(a.server)
    d = work / "rocm"
    if not (d / "ok").exists():
        z = work / "rocm.zip"
        urllib.request.urlretrieve(URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(d)
        z.unlink()
        (d / "ok").write_text("1", encoding="utf-8")
    return next(d.rglob("llama-server.exe"))


def model(name):
    hdr = HERE.parent / "data" / f"{name}.hdr"
    m = work / f"{name}-Q8_0.gguf"
    if not m.exists():
        shutil.copy(hdr, m)
        if WIN:
            subprocess.run(["fsutil", "sparse", "setflag", str(m)], check=True, capture_output=True)
        os.truncate(m, json.loads((HERE.parent / "data" / f"{name}.hdr.json").read_text(encoding="utf-8"))["size"])
    return m


server, gguf, small = bundle(), model("sparse"), model("small")
os.environ["LLAMA_SERVER_PATH"] = str(server)
os.environ["UNSLOTH_STUDIO_HOME"] = str(work / f"home-{a.state}")
sys.path.insert(0, str(a.checkout / "studio" / "backend"))
import numpy as np
import torch
import core.inference.llama_cpp as M

B = M.LlamaCppBackend
obs["llama_cpp_file"] = M.__file__
obs["server"] = str(server)
REAL = subprocess.Popen


class Launched(BaseException):
    pass


def studio_launch(gguf):
    """(argv, env) of the first llama-server Studio would start; nothing is started."""
    got = {}

    class Popen(REAL):
        def __init__(self, cmd, *p, **k):
            c = [str(x) for x in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
            if "--port" in c and "-m" in c:
                got.update(cmd=c, env=dict(k.get("env") or os.environ))
                raise Launched
            super().__init__(cmd, *p, **k)

    subprocess.Popen = Popen
    be = B()
    try:
        be.load_model(M.GgufLoadIntent(gguf_path=str(gguf), model_identifier="sparse", n_ctx=8192))
    except Launched:
        pass
    finally:
        subprocess.Popen = REAL
    return got["cmd"], got["env"]


KEEP = {"-m", "-c", "--parallel", "--flash-attn", "--fit", "--fit-ctx", "--fit-target", "--load-mode", "--lazy-mode",
        "--cache-type-k", "--cache-type-v", "-ub", "--ubatch-size", "-b", "--batch-size", "-ngl", "--device", "--main-gpu"}


def last(cmd, flag):
    return next((cmd[i + 1] for i in range(len(cmd) - 2, -1, -1) if cmd[i] == flag), None)


def run_fit(args, env):
    exe = server.with_name("llama-fit-params" + server.suffix)
    r = subprocess.run([str(exe), *args, "-lv", "4"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    return r.returncode, r.stdout, r.stdout + "\n" + r.stderr


def fitter(cmd, env, gguf):
    """What llama.cpp's fitter chooses for Studio's argv, then what that choice puts on the device."""
    args = []
    for i, t in enumerate(cmd[:-1]):
        if t in KEEP:
            args += [t, cmd[i + 1]]
    rc, so, t = run_fit(args, env)
    fitted = next((l.split() for l in reversed(so.splitlines()) if l.startswith("-c ")), [])
    ngl = int(fitted[fitted.index("-ngl") + 1]) if "-ngl" in fitted else None
    out = {"rc": rc, "ngl": ngl, "fitted": fitted, "args": args, "log": [l[-260:] for l in t.splitlines()][-70:]}
    if fitted:
        env2 = {k: v for k, v in env.items() if k != "LLAMA_ARG_FIT_TARGET"}
        rc2, _, t2 = run_fit(["-m", str(gguf), *[x.strip('"') for x in fitted], "--parallel", last(cmd, "--parallel") or "1", "--load-mode", last(cmd, "--load-mode") or "auto", "--fit", "on", "--fit-target", "1"], env2)
        m = re.search(r"projected to use (\d+) MiB of device memory vs. (\d+)", t2)
        out["child_free_mib"] = int(m[2]) if m else None
        out["placed_mib"] = int(m[1]) if m else None
        out["log2"] = [l[-260:] for l in t2.splitlines()][-25:]
    return out


def cell(name, env=None, gguf=gguf):
    t0 = time.time()
    c = obs["cells"][name] = {}
    old = {k: os.environ.get(k) for k in env or {}}
    os.environ.update(env or {})
    try:
        B._WINDOWS_APU_CARVE_OUT_FREE = B._WINDOWS_HIP_SHARED_CAP_FREE = None
        c["avail_mib"] = B._available_system_memory_mib()
        c["cap_free_mib"] = B._windows_hip_apu_shared_cap_free_mib()
        c["wddm_used_mib"] = None if (u := B._windows_apu_gpu_used_bytes()) is None else int(u) // MIB
        ded = B._igpu_dedicated_memory_bytes(rocm_fallback=False)
        c["carve_free_mib"] = None if ded is None or c["wddm_used_mib"] is None else max(0, ded // MIB - c["wddm_used_mib"])
        c["hip_free_mib"] = int(torch.cuda.mem_get_info(0)[0]) // MIB if WIN else None
        cmd, cenv = studio_launch(gguf)
        c["argv"] = ["X" if i and cmd[i - 1] in ("--port", "--api-key-file") else v for i, v in enumerate(cmd)]
        c["fit_target"], c["load_mode"] = last(cmd, "--fit-target"), last(cmd, "--load-mode")
        c["child_env"] = {k: v for k, v in cenv.items() if k.startswith(("GGML_", "LLAMA_"))}
        c["fitter"] = fitter(cmd, cenv, gguf)
        c["listed"] = B._run_list_device_rows(str(server), cenv)
        c["avail_after_mib"] = B._available_system_memory_mib()
    except BaseException as e:
        c["error"] = f"{type(e).__name__}: {e}"
        c["tb"] = traceback.format_exc()[-2500:]
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    c["seconds"] = round(time.time() - t0, 1)


if torch.cuda.is_available():
    obs["hip_total_mib"] = int(torch.cuda.mem_get_info(0)[1]) // MIB
    obs["unified_ids"] = sorted(B._rocm_unified_memory_gpu_ids())
held, block = [], np.random.default_rng(0).integers(0, 255, 64 * MIB, dtype=np.uint8)


def hold(target):
    while WIN and B._available_system_memory_mib() > target and len(held) < 122:
        x = np.empty(1024 * MIB, dtype=np.uint8)
        for i in range(16):
            x[i * 64 * MIB:(i + 1) * 64 * MIB] = block
        held.append(x)


def real_server():
    """Studio starts the real llama-server on the paged model, answers one short completion, stops it."""
    import threading
    c = obs["real_server"] = {}
    be = B()
    low = [10**9]
    stop = threading.Event()

    def watch():
        t0 = time.time()
        while not stop.wait(0.5):
            low[0] = min(low[0], B._available_system_memory_mib() or low[0])
            if time.time() - t0 > 900:
                c["watchdog"] = True
                be.unload_model()
                return

    threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    try:
        c["avail_before_mib"] = B._available_system_memory_mib()
        c["loaded"] = bool(be.load_model(M.GgufLoadIntent(gguf_path=str(gguf), model_identifier="sparse", n_ctx=8192)))
        c["load_s"] = round(time.time() - t0, 1)
        args = [str(x) for x in getattr(be._process, "args", [])]
        c["fit_target"], c["load_mode"] = last(args, "--fit-target"), last(args, "--load-mode")
        c["avail_loaded_mib"] = B._available_system_memory_mib()
        c["wddm_used_mib"] = int(B._windows_apu_gpu_used_bytes() or 0) // MIB
        req = urllib.request.Request(be.base_url + "/completion", method="POST",
                                     data=json.dumps({"prompt": "t1", "n_predict": 2, "cache_prompt": False}).encode(),
                                     headers={"Content-Type": "application/json", **(be._auth_headers or {})})
        t1 = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            body = json.loads(r.read())
            c["completion"] = {"status": r.status, "tokens": body.get("tokens_predicted"), "s": round(time.time() - t1, 1)}
    except BaseException as e:
        c["error"] = f"{type(e).__name__}: {str(e)[:600]}"
    finally:
        stop.set()
        c["min_avail_mib"] = low[0]
        be.unload_model()
        logs = sorted((work / f"home-{a.state}").rglob("llama-*.log"), key=lambda p: p.stat().st_mtime)
        c["log"] = [l[-240:] for p in logs[-3:] for l in p.read_text(encoding="utf-8", errors="replace").splitlines()
                    if re.search(r"offloaded \d+/|buffer size|fit_params|projected|launch failure|failed|does not fit|listening", l)][-60:]


hold(4 * 1024)
cell("held_4g")
c = obs["cells"]["held_4g"]
obs["sweep"] = {}
if not c.get("error"):
    env = B._llama_server_env_for_binary(str(server))
    base = ["-m", str(gguf), "--parallel", "1", "--flash-attn", "on", "--fit", "on", "--load-mode", "mmap"]
    for ctx in (8192, 4096, 2048):
        for left in (-5000, 100, 450, 1000, 1400, 1900, 2400, 2900, 3400):
            target = 100303 - left
            rc, so, t = run_fit([*base, "-c", str(ctx), "--fit-ctx", str(ctx), "--fit-target", str(target)], env)
            why = [l[-330:] for l in t.splitlines() if "this placement needs" in l]
            obs["sweep"][f"c{ctx} left{left}"] = {"rc": rc, "fitted": so.strip().splitlines()[-1:] if rc == 0 else [], "why": why[-1:], "avail": B._available_system_memory_mib()}
    cell("held_4g_again")
obs["held_gib"] = len(held)
del held
a.out.write_text(json.dumps(obs, indent=2, default=str), encoding="utf-8")
