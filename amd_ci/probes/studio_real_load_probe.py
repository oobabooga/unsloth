#!/usr/bin/env python3
"""Probe (Windows, chat-only Studio): load unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL in Auto through this
state's LlamaCppBackend.load_model with the REAL llama-server, wait for health, send one chat completion.

One chat-only install (install.ps1 --local --no-torch) is shared by every state: the first state to run
builds it (install.ps1 is not touched by the change). Each state then runs its OWN studio/backend tree on
that venv (sys.path + PYTHONPATH put this checkout first; the audit hook records it, and the child records
the module files). The model is downloaded once, in the background while the install runs.

Observes only: argv / env Studio added at the llama-server spawn, Studio's log lines, --list-devices,
_hip_listed_arch, _lib_reads_env, health, completion, server log tail. Writes JSON to --out."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
SHARDS = [
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
]

CHILD = r'''
import json, os, sys, time, re, threading, traceback, subprocess, urllib.request, urllib.error
cfg = json.load(open(sys.argv[1], encoding = "utf-8"))
res = {"phases": [], "spawns": [], "calls": {"hip_hc_prompt_fuse_env": [], "hip_listed_arch_for_load": []}}
log_lines = []
def save():
    res["studio_log_lines_total"] = len(log_lines)
    pat = re.compile(r"context|ctx|enumerat|1048576|65536|262144|HC|hip|HIP|gfx|ROCm|blind|Auto", re.I)
    res["studio_log_selected"] = [l for l in log_lines if pat.search(l) and "[llama-server]" not in l][-200:]
    tmp = cfg["out"] + ".tmp"
    with open(tmp, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1, default = str)
    os.replace(tmp, cfg["out"])
    with open(cfg["studio_log"], "w", encoding = "utf-8") as fh:
        fh.write("\n".join(log_lines))
def phase(name, **kw):
    res["phases"].append(dict(name = name, t = round(time.time() - T0, 1), **kw)); save()
T0 = time.time()
backend_dir = cfg["backend"]
sys.path.insert(0, backend_dir)
os.chdir(backend_dir)
try:
    import torch
    res["torch"] = {"importable": True, "version": getattr(torch, "__version__", None),
                    "hip": getattr(getattr(torch, "version", None), "hip", None), "file": getattr(torch, "__file__", None)}
except Exception as e:
    res["torch"] = {"importable": False, "error": repr(e)[:400]}
import logging
logging.basicConfig(level = logging.INFO, stream = open(cfg["std_log"], "w", encoding = "utf-8"),
                    format = "%(asctime)s %(name)s %(levelname)s %(message)s", force = True)
phase("import")
from core.inference import llama_cpp as L
from routes import inference as RI
from models.inference import LoadRequest
from utils.models.model_config import ModelConfig
import inspect
res["module_files"] = {"llama_cpp": L.__file__, "routes.inference": RI.__file__}
res["has_hip_listed_arch"] = hasattr(L, "_hip_listed_arch")
for lvl in ("debug", "info", "warning", "error", "exception", "critical"):
    orig = getattr(L.logger, lvl, None)
    if orig is None:
        continue
    def mk(lvl, orig):
        def f(msg, *a, **k):
            try:
                text = (str(msg) % a) if a else str(msg)
            except Exception:
                text = str(msg) + " " + repr(a)
            if k:
                text += " " + json.dumps({kk: str(vv) for kk, vv in k.items()})
            log_lines.append("%.1f %s %s" % (time.time() - T0, lvl.upper(), text))
            try:
                return orig(msg, *a, **k)
            except Exception:
                return None
        return f
    setattr(L.logger, lvl, mk(lvl, orig))
B = L.LlamaCppBackend
binary = B._find_llama_server_binary()
if not binary:
    for root in cfg["search_roots"]:
        for dp, dn, fn in os.walk(root):
            if "llama-server.exe" in fn:
                binary = os.path.join(dp, "llama-server.exe"); break
        if binary:
            break
    if binary:
        res["binary_found_by_search"] = True
        os.environ["LLAMA_SERVER_PATH"] = binary
res["binary"] = binary
if not binary:
    res["fatal"] = "no llama-server binary"; save(); sys.exit(2)
try:
    import utils.llama_cpp_freshness as fresh
    res["install_marker"] = fresh.read_install_marker(binary)
except Exception as e:
    res["install_marker"] = "error " + repr(e)[:300]
try:
    res["installed_ggml_backends"] = sorted(B._installed_ggml_backends(binary))
except Exception as e:
    res["installed_ggml_backends"] = "error " + repr(e)[:300]
lib_dir = L._llama_lib_dir(binary)
res["lib_dir"] = str(lib_dir)
try:
    res["lib_files"] = sorted(os.listdir(lib_dir))
except Exception as e:
    res["lib_files"] = "error " + repr(e)
try:
    res["lib_reads_hc"] = bool(L._lib_reads_env(lib_dir, L._GGML_GPU_LIB_GLOBS["hip"], "GGML_HIP_HC_PROMPT_FUSE"))
    res["hip_lib_globs"] = list(L._GGML_GPU_LIB_GLOBS["hip"])
except Exception as e:
    res["lib_reads_hc"] = "error " + repr(e)[:300]
# Independent byte scan of every DLL in the lib dir for the env name, NUL terminated.
hits = {}
for name in (res["lib_files"] if isinstance(res["lib_files"], list) else []):
    if name.lower().endswith(".dll"):
        try:
            data = open(os.path.join(lib_dir, name), "rb").read()
            hits[name] = data.find(b"GGML_HIP_HC_PROMPT_FUSE\0") >= 0
        except Exception as e:
            hits[name] = "error " + repr(e)[:100]
res["dll_byte_scan_hc"] = {k: v for k, v in hits.items() if v is not False} or "no dll contains it"
try:
    p = subprocess.run([binary, "--list-devices"], capture_output = True, text = True, timeout = 180,
                       encoding = "utf-8", errors = "replace")
    res["list_devices_raw"] = {"rc": p.returncode, "stdout": p.stdout[-6000:], "stderr": p.stderr[-6000:]}
except Exception as e:
    res["list_devices_raw"] = {"error": repr(e)[:300]}
phase("preflight")

real_hc = L._hip_hc_prompt_fuse_env
def hc_wrap(env, *a, **k):
    r = real_hc(env, *a, **k)
    arch = k.get("arch")
    try:
        av = arch() if callable(arch) else arch
    except Exception as e:
        av = "error " + repr(e)[:200]
    res["calls"]["hip_hc_prompt_fuse_env"].append({
        "kwargs": {kk: str(vv) for kk, vv in k.items() if kk != "arch"}, "arch": av,
        "returned_none": r is None,
        "added": None if r is None else {kk: vv for kk, vv in r.items() if env.get(kk) != vv}})
    return r
L._hip_hc_prompt_fuse_env = hc_wrap
if hasattr(L, "_hip_listed_arch_for_load"):
    real_la = L._hip_listed_arch_for_load
    def la_wrap(binary_, env, *a, **k):
        r = real_la(binary_, env, *a, **k)
        res["calls"]["hip_listed_arch_for_load"].append({"binary": str(binary_), "returned": r})
        return r
    L._hip_listed_arch_for_load = la_wrap

import subprocess as sp
RealPopen = sp.Popen
base_env = dict(os.environ)
PLAN_ONLY = {"on": False}
class Rec(RealPopen):
    def __init__(self, args, *pa, **kw):
        if (isinstance(args, (list, tuple)) and args and "llama-server" in os.path.basename(str(args[0])).lower()
                and ("-m" in args or "--model" in args)):
            env = kw.get("env")
            rec = {"argv": [str(x) for x in args], "plan_only": PLAN_ONLY["on"],
                   "env_is_none": env is None,
                   "env_added": {kk: vv for kk, vv in (env or {}).items() if base_env.get(kk) != vv},
                   "env_removed": sorted(kk for kk in base_env if env is not None and kk not in env),
                   "t": round(time.time() - T0, 1)}
            res["spawns"].append(rec); save()
            if PLAN_ONLY["on"]:
                raise SystemExit(0)
        super().__init__(args, *pa, **kw)
sp.Popen = Rec
L.subprocess.Popen = Rec

def build_intent(model_path):
    request = LoadRequest(model_path = model_path, max_seq_length = 0)
    cfg_kw = dict(model_id = model_path, hf_token = None, owner_session = True, require_llama_server = True)
    csig = inspect.signature(ModelConfig.from_identifier).parameters
    config = ModelConfig.from_identifier(**{k: v for k, v in cfg_kw.items() if k in csig})
    class _Placement:
        requested_gpu_ids = None
        resolved_gpu_ids = None
        gpu_ids_are_vulkan_ordinals = False
        diffusion_kind = False
    npar = RI._resolve_parallel_slots(request, None)
    if request.n_parallel is None:
        npar = 4
    sig = inspect.signature(RI._resolve_gguf_load_intent).parameters
    kw = dict(native_grant_backed = False, chat_template_override = None, extra_args = None,
              placement = _Placement(), n_parallel = npar)
    return RI._resolve_gguf_load_intent(config, request, **{k: v for k, v in kw.items() if k in sig})

def watchdog():
    time.sleep(cfg["load_timeout_s"])
    res["watchdog_fired"] = True
    try:
        res["server_log_tail"] = list(getattr(backend, "_stdout_lines", []))[-150:]
    except Exception:
        pass
    save()
    try:
        backend._kill_process()
    except Exception:
        pass
    os._exit(3)
threading.Thread(target = watchdog, daemon = True).start()

backend = B()
model_path = cfg["model_path"]
try:
    intent = build_intent(model_path)
    phase("intent")
    t = time.time()
    ok = backend.load_model(intent)
    res["load_returned"] = ok
    res["load_seconds"] = round(time.time() - t, 1)
except BaseException as e:
    res["load_error"] = repr(e)[:2000]
    res["load_traceback"] = traceback.format_exc()[-4000:]
res["is_loaded"] = getattr(backend, "is_loaded", None)
res["port"] = getattr(backend, "_port", None)
res["last_load_warning"] = getattr(backend, "last_load_warning", None)
phase("loaded")
hdr = {"Content-Type": "application/json"}
if getattr(backend, "_api_key", None):
    hdr["Authorization"] = "Bearer " + backend._api_key
if res["port"]:
    try:
        r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/health" % res["port"], headers = hdr), timeout = 30)
        res["health"] = {"status": r.status, "body": r.read().decode("utf-8", "replace")[:300]}
    except Exception as e:
        res["health"] = {"error": repr(e)[:400]}
    if res["health"].get("status") == 200:
        body = json.dumps({"messages": [{"role": "user", "content": "Reply with exactly: hello from strix halo"}],
                           "max_tokens": 256, "temperature": 0}).encode()
        t = time.time()
        try:
            r = urllib.request.urlopen(urllib.request.Request(
                "http://127.0.0.1:%s/v1/chat/completions" % res["port"], data = body, headers = hdr), timeout = 600)
            j = json.loads(r.read().decode("utf-8", "replace"))
            msg = (j.get("choices") or [{}])[0].get("message") or {}
            res["completion"] = {"status": r.status, "seconds": round(time.time() - t, 1),
                                 "content": msg.get("content"), "reasoning_content": (msg.get("reasoning_content") or "")[:400],
                                 "finish_reason": (j.get("choices") or [{}])[0].get("finish_reason"),
                                 "usage": j.get("usage"), "timings": j.get("timings")}
        except urllib.error.HTTPError as e:
            res["completion"] = {"status": e.code, "error": e.read().decode("utf-8", "replace")[:1000]}
        except Exception as e:
            res["completion"] = {"error": repr(e)[:600], "seconds": round(time.time() - t, 1)}
        try:
            r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/health" % res["port"], headers = hdr), timeout = 30)
            res["health_after"] = r.status
        except Exception as e:
            res["health_after"] = repr(e)[:300]
lines = list(getattr(backend, "_stdout_lines", []))
res["server_log_lines_total"] = len(lines)
res["server_log_tail"] = lines[-150:]
epat = re.compile(r"WDDM|PAL|-5\b|unspecified launch failure|error|fail|abort|out of memory|ROCm0|ggml_cuda_init|"
                  r"model buffer size|n_ctx|KV buffer|compute buffer|offload|found \d+ ROCm", re.I)
res["server_log_selected"] = [l for l in lines if epat.search(l)][-150:]
try:
    res["listed_after"] = B._run_list_device_rows(binary)
    if hasattr(L, "_hip_listed_arch"):
        res["hip_listed_arch_of_listed"] = L._hip_listed_arch(res["listed_after"])
except Exception as e:
    res["listed_after"] = "error " + repr(e)[:300]
try:
    res["hip_device_inventory_after"] = B.hip_device_inventory(binary)
except Exception as e:
    res["hip_device_inventory_after"] = "error " + repr(e)[:300]
phase("probed")
try:
    res["unload_returned"] = backend.unload_model()
except Exception as e:
    res["unload_error"] = repr(e)[:300]
res["process_after_unload"] = getattr(backend, "_process", None) is not None
phase("unloaded")

# Plan-only variants (no real spawn): the same load with the bundled HIP library treated as reading
# GGML_HIP_HC_PROMPT_FUSE, then also with the kill switch. Shows what each state's code would add once
# the prebuilt carries unslothai/llama.cpp#784.
real_reads = L._lib_reads_env
L._lib_reads_env = lambda d, g, name, *a, **k: name == "GGML_HIP_HC_PROMPT_FUSE" or real_reads(d, g, name, *a, **k)
B._wait_for_health = lambda self, *x, **k: True
res["plan_only"] = {}
for label, extra_env in (("hc_lib_stub", {}), ("hc_lib_stub_killswitch", {"UNSLOTH_HIP_LISTED_ARCH": "0"})):
    saved = {kk: os.environ.get(kk) for kk in extra_env}
    os.environ.update(extra_env)
    n0 = len(res["spawns"]); c0 = len(res["calls"]["hip_hc_prompt_fuse_env"])
    PLAN_ONLY["on"] = True
    b2 = B()
    err = None
    try:
        b2.load_model(build_intent(model_path))
    except SystemExit:
        pass
    except BaseException as e:
        err = repr(e)[:600]
    PLAN_ONLY["on"] = False
    sp_ = res["spawns"][n0:]
    res["plan_only"][label] = {"error": err, "argv": sp_[-1]["argv"] if sp_ else None,
                               "env_added": sp_[-1]["env_added"] if sp_ else None,
                               "hc_calls": res["calls"]["hip_hc_prompt_fuse_env"][c0:]}
    for kk, vv in saved.items():
        if vv is None:
            os.environ.pop(kk, None)
        else:
            os.environ[kk] = vv
    try:
        b2._kill_process()
    except Exception:
        pass
L._lib_reads_env = real_reads
phase("done")
save()
os._exit(0)
'''


def run(cmd, log: Path, env=None, cwd=None, timeout=None) -> dict:
    t = time.time()
    with open(log, "ab") as fh:
        fh.write(("\n### " + " ".join(map(str, cmd)) + "\n").encode())
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return {"rc": rc, "seconds": round(time.time() - t, 1)}


def tail(path: Path, n=60) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def clean_env() -> dict:
    env = dict(os.environ)
    for k in list(env):
        if k == "PYTHONPATH" or k.startswith("AMD_CI_AUDIT"):
            env.pop(k)
    return env


def llama_servers(root: str) -> list[dict]:
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.ExecutablePath)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return [{"error": repr(e)}]
    rows = []
    for line in out.splitlines():
        if "\t" in line:
            pid, path = line.split("\t", 1)
            rows.append({"pid": int(pid), "path": path.strip()})
    return rows


def kill_servers(root: str) -> list[dict]:
    killed = []
    for r in llama_servers(root):
        if "pid" in r:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(r["pid"])], capture_output=True)
            killed.append(r)
    return killed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    work = Path(os.environ["AMD_CI_WORK"])
    shared = work / "studio_shared"
    shared.mkdir(parents=True, exist_ok=True)
    out_dir = args.out.parent
    obs: dict = {"state": args.state, "checkout": str(args.checkout)}

    def save():
        args.out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")

    obs["servers_before"] = kill_servers(str(work))
    uhome = shared / "uhome"
    studio_home = uhome / "studio"
    models = shared / "models"
    dl_log = out_dir / "model_download.log"
    dl_done = models / "DONE"
    inst_done = shared / "INSTALL_DONE.json"
    env = clean_env()
    for k in ("UNSLOTH_STUDIO_HOME", "STUDIO_HOME"):
        env.pop(k, None)
    env["UNSLOTH_HOME"] = str(uhome)
    # Attempt 1 (auto) installed the Vulkan bundle on this gfx1151 box; the change is about the HIP bundle.
    env["UNSLOTH_LLAMA_CPP_BACKEND"] = os.environ.get("R32C_LLAMA_BACKEND", "hip")
    obs["install_llama_backend_request"] = env["UNSLOTH_LLAMA_CPP_BACKEND"]

    dl_proc = None
    if not dl_done.is_file():
        # Model download in the background (job venv python) while the install runs.
        r = run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.34", "hf_xet"], dl_log, env=env)
        obs["dl_deps"] = r
        code = ("import sys,time;from huggingface_hub import hf_hub_download as d;t=time.time();"
                f"[d({REPO!r},f,revision={REVISION!r},local_dir={str(models)!r}) for f in {SHARDS!r}];"
                "open(sys.argv[1],'w').write(str(time.time()-t))")
        denv = dict(env, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_ENABLE_HF_TRANSFER="0")
        denv.pop("HF_TOKEN", None)
        fh = open(dl_log, "ab")
        dl_proc = subprocess.Popen([sys.executable, "-c", code, str(dl_done)], stdout=fh, stderr=subprocess.STDOUT,
                                   env=denv)
        obs["dl_started"] = time.time()

    if not inst_done.is_file():
        ilog = out_dir / "studio_install.log"
        r = run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(args.checkout / "install.ps1"),
                 "--local", "--no-torch", "--skip-autostart", "--no-rollback"],
                ilog, env=env, cwd=str(args.checkout), timeout=45 * 60)
        r["installed_from_state"] = args.state
        r["tail"] = tail(ilog, 80)
        inst_done.write_text(json.dumps(r), encoding="utf-8")
        obs["install"] = r
    else:
        obs["install"] = json.loads(inst_done.read_text(encoding="utf-8"))
        obs["install"]["reused"] = True
    save()
    py = studio_home / "unsloth_studio" / "Scripts" / "python.exe"
    if not py.is_file():
        found = sorted(uhome.rglob("unsloth_studio/Scripts/python.exe")) if uhome.is_dir() else []
        if found:
            py = found[0]
    obs["studio_python"] = str(py)
    obs["studio_python_exists"] = py.is_file()
    if py.is_file():
        p = subprocess.run([str(py), "-c", "import torch, sys; print(torch.__version__, getattr(torch.version, 'hip', None))"],
                           capture_output=True, text=True, env=env, timeout=300)
        obs["torch_check_clean_env"] = {"rc": p.returncode, "out": p.stdout[-300:], "err": p.stderr[-600:]}
    if dl_proc is not None:
        try:
            dl_proc.wait(timeout=50 * 60)
        except subprocess.TimeoutExpired:
            dl_proc.kill()
            obs["dl_timeout"] = True
        obs["dl_rc"] = dl_proc.returncode
        obs["dl_seconds"] = round(time.time() - obs["dl_started"], 1)
    obs["dl_log_tail"] = tail(dl_log, 20)
    obs["model_files"] = {f: (models / f).stat().st_size if (models / f).is_file() else None for f in SHARDS}
    save()
    if not py.is_file() or not all(obs["model_files"].values()):
        obs["fatal"] = "no Studio venv" if not py.is_file() else "model not downloaded"
        save()
        return 0

    child = out_dir / f"child_{args.state}.py"
    child.write_text(CHILD, encoding="utf-8")
    cres = out_dir / f"child_{args.state}.json"
    cfg = {"out": str(cres), "backend": str(args.checkout / "studio" / "backend"),
           "model_path": str(models / SHARDS[0]), "studio_log": str(out_dir / f"studio_{args.state}.log"),
           "std_log": str(out_dir / f"studio_std_{args.state}.log"),
           "search_roots": [str(shared), os.path.expanduser("~\\.unsloth")], "load_timeout_s": 25 * 60}
    cfgp = out_dir / f"child_{args.state}_cfg.json"
    cfgp.write_text(json.dumps(cfg), encoding="utf-8")
    cenv = dict(os.environ)  # keeps PYTHONPATH (audit hook + this checkout first) and the audit vars
    for k in ("UNSLOTH_STUDIO_HOME", "STUDIO_HOME"):
        cenv.pop(k, None)
    cenv["UNSLOTH_HOME"] = str(uhome)
    cenv["PYTHONPATH"] = os.pathsep.join([cenv.get("PYTHONPATH", ""), cfg["backend"]]).strip(os.pathsep)
    r = run([str(py), str(child), str(cfgp)], out_dir / f"child_{args.state}.log", env=cenv,
            cwd=cfg["backend"], timeout=40 * 60)
    obs["child_run"] = r
    obs["child_log_tail"] = tail(out_dir / f"child_{args.state}.log", 60)
    if cres.is_file():
        obs["load"] = json.loads(cres.read_text(encoding="utf-8"))
    obs["servers_after_child"] = llama_servers(str(work))
    obs["killed_after"] = kill_servers(str(work))
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
