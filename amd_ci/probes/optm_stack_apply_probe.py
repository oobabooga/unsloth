#!/usr/bin/env python3
"""Probe: Muon eager stack apply (UNSLOTH_MUON_STACK_APPLY; one cast of the update stack so the foreach add is one
multi-tensor kernel, stack views by unbind). gfx1151 never takes the CUDA graph step, so every Muon step here is
the eager path the change targets. Observes only. Per state:
  0. Windows venv only: install the training stack once when unsloth_zoo is missing (as the #18285 probe does)
  1. whether this checkout's muon.py carries the switch
  2. pytest of the Muon unit tests present in the checkout (`-o addopts= -m "gpu or not gpu"`), per-test junit
  3. optm_bench_cell.py: Qwen3 0.6B / 1.7B LoRA-shape optimizer step, two arms interleaved in one process
     (base: A/A pair; head: switch on / off), 5 rounds x 30 steps; weight sha256 after 10 fixed steps per arm
  4. optm_lora_cell.py: Qwen3-0.6B LoRA SFT, optim="muon", 60 steps (base x3; head on/off alternating x3 each)
JSON to --out, never stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = ["tests/test_muon_stack_apply.py", "tests/test_muon_optimizer.py", "tests/test_muon_cuda_graph.py", "tests/test_muon_fused_apply.py"]
SFT = {"base": [("run1", None), ("run2", None), ("run3", None)],
       "head": [("on1", "1"), ("off1", "0"), ("on2", "1"), ("off2", "0"), ("on3", "1"), ("off3", "0")]}
BENCH_ARMS = {"base": "a1,a2", "head": "on,off"}

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args()
ck = Path(a.checkout).resolve()
obs: dict = {"state": a.state, "checkout": str(ck), "platform": sys.platform}
work = Path(tempfile.mkdtemp(prefix = f"optm_{a.state}_"))


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def env_for(extra = None):
    e = dict(os.environ, PYTHONPATH = os.pathsep.join([str(ck)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
             UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1")
    for k in ("UNSLOTH_MUON_STACK_APPLY", "UNSLOTH_MUON_CUDA_GRAPH", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "PYTEST_ADDOPTS", "CI",
              "UNSLOTH_FORCE_FLOAT32", "UNSLOTH_VLLM_STANDBY"):
        e.pop(k, None)
    e.update({k: v for k, v in (extra or {}).items() if v is not None})
    return e


def run(cmd, timeout, **kw):
    try:
        p = subprocess.run(cmd, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = timeout, **kw)
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as e:
        return "timeout", str(e.stdout or "")[-2000:], ""


try:
    obs["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = ck, capture_output = True, text = True).stdout.strip()
except Exception as e:  # noqa: BLE001
    obs["commit"] = f"ERR {e}"

# 0. environment (Windows venv carries only torch + pytest)
rc, _, _ = run([a.python, "-c", "import unsloth_zoo, trl, peft, bitsandbytes"], 600, env = env_for(), cwd = str(work))
obs["stack_preinstalled"] = rc == 0
if rc != 0 and sys.platform == "win32":
    steps = []
    for cmd in (
        [a.python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "transformers==5.23.0", "trl==1.18.0",
         "peft==0.21.3", "accelerate", "datasets>=3.4.1,!=4.0.*,!=4.1.0,!=4.4.*,!=4.5.0,<5.0.0", "sentencepiece>=0.2.0",
         "protobuf", "huggingface_hub>=0.34.0", "bitsandbytes", "einops", "msgspec", "psutil", "tqdm", "regex", "pillow",
         "packaging", "numpy", "wheel", "requests", "filelock", "typing_extensions", "typer>=0.19.0,<0.29", "rich",
         "pydantic", "pyyaml", "json5>=0.9.25", "nest-asyncio", "structlog>=24.1.0", "click>=8.0", "tyro", "diffusers",
         "certifi", "triton-windows<3.7", "hf_transfer"],
        [a.python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "unsloth",
         "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@main"],
    ):
        r, so, se = run(cmd, 2400)
        steps.append({"cmd": " ".join(cmd[3:8]) + " ...", "rc": r, "tail": (so + se)[-1500:]})
    obs["stack_install"] = steps
rc, _, _ = run([a.python, "-c", "import pytest"], 300)
if rc != 0:  # the Studio venv (uv-built) may carry neither pytest nor pip
    tries = []
    for cmd in ([a.python, "-m", "pip", "install", "-q", "pytest"], ["uv", "pip", "install", "--python", a.python, "-q", "pytest"]):
        r, so, se = run(cmd, 600)
        tries.append({"cmd": " ".join(cmd[:4]), "rc": r, "tail": (so + se)[-400:]})
        if r == 0:
            break
    obs["pytest_install"] = tries
rc, so, se = run([a.python, "-m", "pip", "list", "--format=json"], 300)
if rc != 0:
    rc, so, se = run(["uv", "pip", "list", "--python", a.python, "--format=json"], 300)
try:
    want = ("torch", "transformers", "trl", "peft", "bitsandbytes", "unsloth", "unsloth_zoo", "unsloth-zoo", "accelerate",
            "datasets", "triton", "triton-windows", "pytorch-triton-rocm")
    obs["pip"] = {d["name"].lower(): d["version"] for d in json.loads(so) if d["name"].lower() in want}
except Exception as e:  # noqa: BLE001
    obs["pip"] = {"error": f"{e!r} {se[-300:]}"}
save()

# 1. this state's muon.py carries the stack apply switch (by path, no import)
mp = ck / "unsloth" / "optimizers" / "muon.py"
obs["stack_apply_in_source"] = mp.is_file() and "UNSLOTH_MUON_STACK_APPLY" in mp.read_text(encoding = "utf-8")

# 2. Muon unit tests present in this checkout (the stack apply test exists at the head only)
present = [t for t in TESTS if (ck / t).is_file()]
obs["test"] = {"present": bool(present), "files": present}
if present:
    junit = work / "junit.xml"
    cmd = [a.python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=", "-m", "gpu or not gpu",
           "--color=no", f"--junitxml={junit}", "-o", "junit_family=xunit1", *present]
    obs["test"]["cmd"] = " ".join(cmd[1:])
    r, so, se = run(cmd, a.timeout, cwd = ck, env = env_for({"UNSLOTH_COMPILE_LOCATION": str(work / "ucache_t")}))
    obs["test"].update({"rc": r, "tail": so[-5000:], "stderr_tail": se[-1500:]})
    cases = {}
    try:
        for c in ET.parse(junit).getroot().iter("testcase"):
            tid = f"{c.get('classname')}::{c.get('name')}"
            kid = next((k for k in c if k.tag in ("failure", "error", "skipped")), None)
            outcome = "passed" if kid is None else {"failure": "failed", "error": "error", "skipped": "skipped"}[kid.tag]
            msg = "" if kid is None else ((kid.get("message") or "") + "\n" + (kid.text or ""))
            cases[tid] = {"outcome": outcome, "message": msg[-1500:]}
    except (OSError, ET.ParseError) as e:
        obs["test"]["junit_error"] = repr(e)
    obs["test"]["cases"] = cases
save()


def cell(script, args, out, extra):
    r, so, se = run([a.python, "-u", str(HERE / script), *args, "--out", str(out)], a.timeout, cwd = str(work),
                    env = env_for(extra))
    try:
        c = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"stage": "no_output"}
    except Exception as e:  # noqa: BLE001
        c = {"stage": "bad_output", "error": repr(e)}
    c.update({"rc": r, "stderr_tail": se[-3000:], "stdout_tail": so[-1500:]})
    return c


# 3. optimizer-step microbench (two interleaved arms in one process)
obs["bench"] = cell("optm_bench_cell.py", ["--checkout", str(ck), "--arms", BENCH_ARMS.get(a.state, "on,off")],
                    work / "bench.json", {"UNSLOTH_COMPILE_LOCATION": str(work / "ucache_b")})
save()

# 4. Qwen3-0.6B LoRA SFT, optim="muon", 60 steps (head: switch on / off alternating)
obs["sft"] = {}
for name, switch in SFT.get(a.state, SFT["head"]):
    cw = work / f"w_{name}"
    cw.mkdir(exist_ok = True)
    obs["sft"][name] = cell("optm_lora_cell.py", ["--work", str(cw)], work / f"sft_{name}.json",
                            {"UNSLOTH_COMPILE_LOCATION": str(cw / "ucache"), "UNSLOTH_MUON_STACK_APPLY": switch})
    obs["sft"][name]["switch"] = switch
    save()
save()
