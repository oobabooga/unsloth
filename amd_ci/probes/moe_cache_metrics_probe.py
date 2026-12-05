#!/usr/bin/env python3
"""Probe: do /metrics MoE cache counters include the lookups done on a HIP device? (unslothai/llama.cpp#259)

Builds the checkout with GGML_HIP for the runner's gfx (TheRock SDK wheels, or /opt/rocm), runs
llama-server with -cmoe and a MoE cache, LLAMA_MOE_CACHE_DEVICE=1 and =0 (host lookups control),
and records /metrics, per-request timings, the exit log's device lookup line and exit codes.
Observes only; criteria/moe_cache_metrics.py judges. JSON to --out only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_URL = "https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/stories15M_MOE-F16.gguf"
PROMPTS = ["Once upon a time", "The little dog", "In the morning, Lily"]


def run(cmd, log: Path, **kw) -> int:
    with open(log, "a", encoding = "utf-8") as f:
        f.write("+ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        return subprocess.run(list(map(str, cmd)), stdout = f, stderr = subprocess.STDOUT, **kw).returncode


def sdk(cache: Path, log: Path, gfx: str) -> dict:
    if Path("/opt/rocm/bin/hipconfig").exists():
        root = Path("/opt/rocm")
        return {"root": str(root), "clang": str(root / "llvm/bin/clang++"), "src": "/opt/rocm"}
    venv = cache / "sdk_venv"
    py = venv / "bin" / "python"
    if not py.exists():
        run([sys.executable, "-m", "venv", venv], log)
        run([py, "-m", "pip", "install", "-q", "--index-url", f"https://rocm.nightlies.amd.com/v2/{gfx}/",
             "rocm[libraries,devel]"], log)
        run([py, "-m", "pip", "install", "-q", "cmake", "ninja"], log)
    run([venv / "bin" / "rocm-sdk", "init"], log)
    root = subprocess.run([str(venv / "bin" / "rocm-sdk"), "path", "--root"], capture_output = True, text = True).stdout.strip()
    return {"root": root, "clang": str(Path(root) / "lib/llvm/bin/clang++"), "src": "therock", "bin": str(venv / "bin")}


def get(url, data = None, timeout = 120):
    req = urllib.request.Request(url, data = json.dumps(data).encode() if data else None,
                                 headers = {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout = timeout) as r:
        return r.read().decode()


def metrics(port):
    txt = get(f"http://127.0.0.1:{port}/metrics")
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^llamacpp:(moe_cache_\w+) ([0-9.e+]+)$", txt, re.M)}


def serve(bindir: Path, model: Path, log: Path, env: dict, device: int) -> dict:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    cmd = [str(bindir / "llama-server"), "-m", str(model), "-ngl", "99", "-cmoe", "--moe-cache-mib", "64",
           "--seed", "42", "-c", "1024", "--metrics", "--port", str(port), "-lv", "4"]
    res: dict = {"device_lookup_env": device, "ready": False, "requests": []}
    with open(log, "w", encoding = "utf-8") as lf:
        p = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, preexec_fn = os.setsid,
                             env = dict(env, LLAMA_MOE_CACHE_DEVICE = str(device)))
        try:
            for _ in range(600):
                if p.poll() is not None:
                    break
                try:
                    get(f"http://127.0.0.1:{port}/health", timeout = 2)
                    res["ready"] = True
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            if res["ready"]:
                for pr in PROMPTS:
                    r = json.loads(get(f"http://127.0.0.1:{port}/completion",
                                       {"prompt": pr, "n_predict": 64, "temperature": 0, "seed": 42}))
                    t = r.get("timings", {})
                    res["requests"].append({"content": r.get("content"), "hits": t.get("moe_cache_hits"),
                                            "misses": t.get("moe_cache_misses")})
                res["metrics"] = metrics(port)
        except Exception as e:  # noqa: BLE001
            res["error"] = repr(e)[:300]
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout = 60)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
    res["exit_code"] = p.returncode
    text = log.read_text(encoding = "utf-8", errors = "replace")
    m = re.search(r"device lookups \(ubatch <= 32\)\D*?(\d+)\D+?(\d+)", text)
    res["device_log_line"] = next((l.strip() for l in text.splitlines() if "device lookups" in l), None)
    res["device_log_hits"] = int(m.group(1)) if m else None
    res["rocm_buffer"] = bool(re.search(r"ROCm\d+ (model|compute) buffer size", text))
    res["host_reason"] = next((l.strip() for l in text.splitlines() if "lookups stay on the host" in l), None)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--gfx", default = "gfx1151")
    args = ap.parse_args()
    root = Path(os.environ.get("AMD_CI_WORK") or args.out.parent)
    cache = root / "r259_cache"
    cache.mkdir(parents = True, exist_ok = True)
    logs = args.out.parent
    blog = logs / f"{args.state}_build.log"
    obs: dict = {"state": args.state}
    obs["has_metrics_fields"] = "moe_cache_hits_total" in (args.checkout / "tools/server/server-task.cpp").read_text(encoding = "utf-8")
    s = sdk(cache, blog, args.gfx)
    obs["sdk"] = s["src"]
    env = dict(os.environ)
    if s.get("bin"):
        env["PATH"] = s["bin"] + os.pathsep + env["PATH"]
    env.update(ROCM_PATH = s["root"], HIP_PATH = s["root"], HIP_PLATFORM = "amd")
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(Path(s["root"]) / "lib"), env.get("LD_LIBRARY_PATH", "")])
    bdir = cache / f"build_{args.state}"
    t0 = time.time()
    rc = run(["cmake", "-S", args.checkout, "-B", bdir, "-G", "Ninja", "-DGGML_HIP=ON", f"-DGPU_TARGETS={args.gfx}",
              f"-DCMAKE_HIP_COMPILER={s['clang']}", f"-DCMAKE_PREFIX_PATH={s['root']}", "-DGGML_CUDA_FA=OFF",
              "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], blog, env = env)
    rc = rc or run(["cmake", "--build", bdir, "-j", os.cpu_count() or 8, "--target", "llama-server"], blog, env = env)
    obs["build_rc"], obs["build_s"] = rc, round(time.time() - t0)
    if rc == 0:
        bindir = bdir / "bin"
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(bindir), env["LD_LIBRARY_PATH"]])
        model = cache / "model.gguf"
        if not model.exists():
            urllib.request.urlretrieve(MODEL_URL, model)
        obs["dev_on"] = serve(bindir, model, logs / f"{args.state}_dev_on.log", env, 1)
        obs["dev_off"] = serve(bindir, model, logs / f"{args.state}_dev_off.log", env, 0)
    else:
        obs["build_tail"] = blog.read_text(encoding = "utf-8", errors = "replace").splitlines()[-30:]
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
