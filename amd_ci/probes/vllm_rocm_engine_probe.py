#!/usr/bin/env python3
"""Probe (unslothai/unsloth#22933): on a host whose /opt/rocm is unusable, does Studio's managed
vLLM engine install through engine_install._install and serve a model on the AMD GPU?

/opt/rocm is hidden from the checkout's engine_install (ROCM_HOME -> an empty dir), the selection and
support reason are recorded, then, unless refused, the real install runs into a fresh Studio home,
vllm serves a small model, one completion is asked, and the HIP libraries every server process
mapped are recorded. Observes only; criteria/vllm_rocm_engine.py judges. JSON to --out only.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _descendants(pid: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                ppid = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
                kids.setdefault(ppid, []).append(int(p.name))
            except Exception:  # noqa: BLE001
                pass
    out, todo = [], [pid]
    while todo:
        cur = todo.pop()
        out.append(cur)
        todo.extend(kids.get(cur, []))
    return out


def _hip_maps(pid: int) -> list[str]:
    libs = set()
    for p in _descendants(pid):
        try:
            for line in Path(f"/proc/{p}/maps").read_text().splitlines():
                path = line.split()[-1] if len(line.split()) >= 6 else ""
                if any(k in path for k in ("amdhip64", "hipblas", "rocblas", "hsa-runtime")):
                    libs.add(path)
        except Exception:  # noqa: BLE001
            pass
    return sorted(libs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    obs: dict = {"state": a.state}
    tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / f"vllm_probe_{a.state}"
    home = tmp / "studio"
    home.mkdir(parents = True, exist_ok = True)
    (tmp / "no-rocm").mkdir(exist_ok = True)
    os.environ["UNSLOTH_STUDIO_HOME"] = str(home)
    os.environ.setdefault("HF_HOME", str(Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "hf_home"))
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))

    def save():
        a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    try:
        from core.inference import engine_install as ei

        obs["host_rocm_version"] = ei.rocm_version()
        obs["gpu_platform"] = ei.gpu_platform()
        obs["host_lock"] = ei.profile("vllm")["lock"]
        ei.ROCM_HOME = tmp / "no-rocm"
        obs["hidden_rocm_version"] = ei.rocm_version()
        prof = ei.profile("vllm")
        obs["lock"], obs["version"] = prof["lock"], prof["version"]
        obs["reason"] = ei.support_reason("vllm")
        save()
        if obs["reason"]:
            return 0
        t0 = time.time()
        ei._install("vllm", threading.Event())
        obs["install_s"] = round(time.time() - t0, 1)
        st = ei.status("vllm")
        obs["install_state"] = st.get("state")
        obs["install_message"] = st.get("message")
        obs["install_log_tail"] = (st.get("log") or [])[-40:]
        info = ei.installed("vllm") or {}
        obs["installed_version"] = info.get("version")
        save()
        if not info.get("path"):
            return 0
        py = str(Path(info["path"]) / "bin" / "python")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}
        obs["torch"] = subprocess.run(
            [py, "-I", "-c", "import torch,vllm;print(torch.__version__, torch.version.hip, vllm.__version__, torch.cuda.get_device_name(0))"],
            capture_output = True, text = True, env = env, timeout = 600,
        ).stdout.strip()
        log = tmp / "vllm_server.log"
        port = 8765
        proc = subprocess.Popen(
            [py, "-I", "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--port", str(port),
             "--max-model-len", "1024", "--gpu-memory-utilization", "0.3", "--enforce-eager"],
            stdout = open(log, "wb"), stderr = subprocess.STDOUT, env = env, preexec_fn = os.setsid,
        )
        try:
            deadline = time.time() + 1500
            while time.time() < deadline and proc.poll() is None:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout = 5)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(5)
            obs["server_up"] = proc.poll() is None and time.time() < deadline
            if obs["server_up"]:
                body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "What is 2+3? Answer with one number."}],
                                   "max_tokens": 16, "temperature": 0}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                             {"Content-Type": "application/json"})
                resp = json.load(urllib.request.urlopen(req, timeout = 300))
                obs["completion"] = resp["choices"][0]["message"]["content"]
                obs["hip_libraries"] = _hip_maps(proc.pid)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(60)
            except Exception:  # noqa: BLE001
                pass
            obs["server_log_tail"] = log.read_text(errors = "replace").splitlines()[-60:]
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()[-4000:]
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
