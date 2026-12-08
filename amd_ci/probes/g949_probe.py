#!/usr/bin/env python3
"""G949 GGUF LoRA, packed (dequant + 16-bit GEMM) vs rotated int8 W8A8 frozen base, on gfx1151.

Observes only; JSON via --out. Measures at the head state (unsloth main + the ROCm int8 patch); base and any
other state record the environment and are listed as skipped (the comparison here is packed vs int8 inside the
head, not base vs head). Steps at head:
  1. the GW1 dependency set (job.py's list) + unsloth-zoo at job.py's pinned commit, torch family pinned;
  2. an env print (torch / HIP / arch / bf16 / unsloth.__file__ / unsloth_zoo);
  3. gw1/job.py --no-install --only <group> per group (via g949_launch.py), each with its own timeout, inside a
     total budget, G949_FORCE_INT8_SUPPORTED=1 (measurement only: gfx1151 is refused for users).
Each group's full log is kept next to --out; ROW / SUMMARY lines are parsed into the observation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = sys.platform == "win32"
ZOO = "9f9f0135d3e4637669e9a3710bdc4660f97207d6"
DEPS = ["transformers>=5.18", "trl", "peft", "accelerate", "datasets", "sentencepiece", "gguf", "protobuf",
        "bitsandbytes>=0.50", "hf_transfer", "typer", "rich", "pydantic", "pyyaml", "json5", "nest-asyncio",
        "structlog", "tyro", "cut_cross_entropy", "psutil", "packaging", "msgspec", "regex", "safetensors",
        "huggingface_hub", "torchao"]


def log_to(path: Path, text: str):
    with open(path, "a", encoding = "utf-8") as fh:
        fh.write(text)


def run_logged(cmd, log: Path, timeout, env = None, cwd = None):
    log_to(log, "\n$ " + " ".join(map(str, cmd)) + "\n")
    t = time.time()
    with open(log, "ab") as fh:
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
        p = subprocess.Popen(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, cwd = cwd, **kw)
        try:
            rc = p.wait(timeout = timeout)
        except subprocess.TimeoutExpired:
            if WIN:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output = True)
            else:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    p.kill()
            p.wait()
            rc = "timeout"
    log_to(log, f"\n[probe] rc={rc} wall={time.time() - t:.0f}s\n")
    return rc


def installer(py: str, log: Path):
    if subprocess.run([py, "-m", "pip", "--version"], capture_output = True).returncode == 0:
        return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "-q", "--python", py]
    run_logged([py, "-m", "ensurepip"], log, 600)
    return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]


def torch_pins(py: str, path: Path):
    code = ("import importlib.metadata as m\n"
            "for k in ('torch','torchvision','torchaudio','triton','pytorch-triton-rocm','triton-windows'):\n"
            "    try: print(f'{k}=={m.version(k)}')\n"
            "    except Exception: pass\n")
    p = subprocess.run([py, "-c", code], capture_output = True, text = True)
    path.write_text(p.stdout, encoding = "utf-8")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--groups", default = "acc_g_q4k,acc_g_q80,g_2x2048,g_1x512,big_2x2048")
    ap.add_argument("--budget-min", type = float, default = 165)
    ap.add_argument("--group-min", type = float, default = 75)
    a = ap.parse_args()
    out = Path(a.out)
    od = out.parent
    obs: dict = {"state": a.state, "platform": sys.platform, "python": sys.executable}
    if a.state != "head":
        obs["_skipped"] = ["training", "accuracy"]
        obs["note"] = "measured at head only (packed vs int8 inside one tree)"
        out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
        return
    t_start = time.time()
    tmp = Path(os.environ.get("RUNNER_TEMP") or od) / "g949work"
    tmp.mkdir(parents = True, exist_ok = True)
    py = sys.executable
    ilog = od / "g949_install.log"
    pins = tmp / "torch_pins.txt"
    obs["torch_pins"] = torch_pins(py, pins)
    inst = installer(py, ilog)
    cflag = ["-c", str(pins)]
    env = dict(os.environ)
    env["HF_HOME"] = str(tmp / "hf")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    rc = run_logged(inst + cflag + DEPS, ilog, 1800, env = env)
    obs["install_deps_rc"] = rc
    if rc != 0:
        obs["install_each"] = {d: run_logged(inst + cflag + [d], ilog, 900, env = env) for d in DEPS}
    re_flags = ["--reinstall", "--no-cache"] if "uv" in Path(inst[0]).name else ["--force-reinstall", "--no-cache-dir"]
    obs["installer"] = inst[0]
    obs["install_zoo_rc"] = run_logged(inst + cflag + ["--no-deps", *re_flags,
                                                       f"https://github.com/unslothai/unsloth-zoo/archive/{ZOO}.zip"],
                                       ilog, 900, env = env)
    env["G949_FORCE_INT8_SUPPORTED"] = "1"
    env["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
    code = ("import json, os, torch, importlib.metadata as m\n"
            "d = {'torch': torch.__version__, 'hip': torch.version.hip, 'cuda_available': torch.cuda.is_available()}\n"
            "p = torch.cuda.get_device_properties(0)\n"
            "d.update(arch = getattr(p, 'gcnArchName', None), device = p.name, vram_gb = p.total_memory / 1e9,\n"
            "         bf16 = torch.cuda.is_bf16_supported())\n"
            "import unsloth, unsloth_zoo\n"
            "d['unsloth_file'] = unsloth.__file__; d['unsloth_zoo_file'] = unsloth_zoo.__file__\n"
            "from unsloth.kernels import int8_lora as IL\n"
            "try: IL.int8_lora_supported(torch.device('cuda')); d['int8_gate'] = 'allowed'\n"
            "except Exception as e: d['int8_gate'] = repr(e)[:300]\n"
            "for k in ('transformers','trl','peft','unsloth_zoo','gguf','triton','pytorch-triton-rocm',\n"
            "          'triton-windows','datasets','accelerate','bitsandbytes','torchao'):\n"
            "    try: d[k] = m.version(k)\n"
            "    except Exception: d[k] = None\n"
            "print('G949ENV' + json.dumps(d))\n")
    p = subprocess.run([py, "-c", code], capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                       env = env, cwd = str(tmp))
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("G949ENV")), None)
    obs["env"] = json.loads(line[7:]) if line else {"error": ((p.stdout or "")[-1500:] + (p.stderr or "")[-3000:])}
    try:
        obs["head_commit"] = subprocess.run(["git", "-C", a.checkout, "rev-parse", "HEAD"], capture_output = True,
                                            text = True).stdout.strip()
        obs["head_dirty_files"] = subprocess.run(["git", "-C", a.checkout, "status", "--short"], capture_output = True,
                                                 text = True).stdout.strip().splitlines()[:40]
    except Exception as e:  # noqa: BLE001
        obs["head_commit"] = repr(e)
    out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    rows, summ, groups = [], [], {}
    for g in [x for x in a.groups.split(",") if x]:
        left = a.budget_min * 60 - (time.time() - t_start)
        if left < 300:
            groups[g] = "skipped: budget"
            continue
        wd = tmp / g
        wd.mkdir(parents = True, exist_ok = True)
        glog = od / f"g949_{g}.log"
        rc = run_logged([py, "-u", str(HERE / "g949_launch.py"), "--plan", "amd", "--no-install", "--only", g], glog,
                        min(left, a.group_min * 60), env = env, cwd = str(wd))
        groups[g] = rc
        txt = glog.read_text(encoding = "utf-8", errors = "replace")
        for ln in txt.splitlines():
            if ln.startswith("ROW "):
                try:
                    rows.append(json.loads(ln[4:]))
                except Exception:  # noqa: BLE001
                    pass
            elif ln.startswith("SUMMARY") or ln.startswith("TOTAL_WALL") or ln.startswith("DL "):
                summ.append(ln)
        for f in wd.glob("g949_*.json"):
            shutil.copy(f, od / f"{g}__{f.name}")
        obs.update(groups = groups, rows = rows, summary = summ)
        out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    obs["probe_wall_s"] = round(time.time() - t_start)
    out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


if __name__ == "__main__":
    main()
