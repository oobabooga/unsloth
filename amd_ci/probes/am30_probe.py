#!/usr/bin/env python3
"""AM30 probe: base vs head regression check on ROCm for one merged GPU-path PR (observes only).

--item clip (#23326) | int8 (#23382) | decode_a / decode_b (#23392) | inkling (#23349). Per state:
  1. deps importable (missing ones pip installed with torch held; decode_b / inkling: transformers 5.27.1,
     trl 1.19.0, peft 0.22.0, which ship qwen4_moe / inkling2_loop)
  2. the PR's test files (each state's own copy; a file missing at the base is carried from the head bundle)
  3. clip: 3 optimizer control cells (am30_big_cell.py small8_pw / small8_mt / small32_mt: weight + state sha)
  4. am30_cell.py --item X, --repeats times (separate processes: A/A spread); int8 cells run with
     UNSLOTH_LORA_BASE_INT8=1 UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN=0
JSON to --out, never stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = {"clip": ["tests/test_own_8bit_clip_fold_gpu.py"], "int8": ["tests/test_int8_lora_cuda.py"],
         "decode_a": [], "decode_b": ["tests/test_generic_decode_graphs_qwen4.py", "tests/test_generic_decode_graphs.py"],
         "inkling": ["tests/test_inkling2_flex.py"]}
NEW_TF = ("decode_b", "inkling")
NEED = ("peft", "unsloth_zoo", "trl", "transformers", "datasets", "accelerate", "gguf", "pytest")

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--item", required = True, choices = sorted(TESTS))
ap.add_argument("--repeats", type = int, default = 3)
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--steps", type = int, default = 20)
ap.add_argument("--timeout", type = int, default = 1800)
ap.add_argument("--no-tests", action = "store_true")
ap.add_argument("--force-shim", action = "store_true", help = "UNSLOTH_BNB_SHIM=1 in the cells (the stand-in over a working bitsandbytes)")
a = ap.parse_args()
py = sys.executable
ck = Path(a.checkout).resolve()
work = Path(tempfile.mkdtemp(prefix = f"am30_{a.item}_{a.state}_"))
obs: dict = {"state": a.state, "item": a.item, "checkout": str(ck), "os": os.name}


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def env_for(extra = None):
    e = dict(os.environ, UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8",
             PYTHONUTF8 = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    for k in ("PYTEST_ADDOPTS", "UNSLOTH_LORA_BASE_INT8", "UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN", "UNSLOTH_INKLING2_FLEX",
              "UNSLOTH_DECODE_GENERIC_GRAPHS", "UNSLOTH_DEFER_GRAD_CLIP", "CI", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "UNSLOTH_GGUF_LORA_INT8",
              "UNSLOTH_INT8_LORA_CACHE_T", "UNSLOTH_GRPO_PREFIX_GROUPER", "UNSLOTH_GRPO_SEQ_PACKING",
              "UNSLOTH_GRPO_MICRO_BATCH_SCORING", "CUDA_VISIBLE_DEVICES", "UNSLOTH_BNB_SHIM_MULTI_TENSOR"):
        e.pop(k, None)
    e.update(extra or {})
    return e


def run(cmd, timeout, extra = None, cwd = None):
    try:
        p = subprocess.run(cmd, cwd = cwd or work, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", env = env_for(extra), timeout = timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        return "timeout", f"TIMEOUT {e}"


def probe_imports():
    code = ("import importlib, json, sys\nr = {}\n"
            f"for n in {list(NEED)!r} + ['torch']:\n"
            "    try:\n        m = importlib.import_module(n); r[n] = getattr(m, '__version__', 'ok')\n"
            "    except Exception as e:\n        r[n] = None; r[n + '_error'] = repr(e)[:300]\n"
            "try:\n    import torchao.quantization.qat; r['torchao_qat'] = True\n"
            "except Exception as e:\n    r['torchao_qat'] = False; r['torchao_qat_error'] = repr(e)[:300]\n"
            "try:\n    import kernels; r['kernels'] = getattr(kernels, '__version__', 'ok')\n"
            "except Exception:\n    r['kernels'] = None\n"
            "try:\n    import torch; r['hip'] = torch.version.hip; r['gpu'] = torch.cuda.is_available()\n"
            "except Exception:\n    pass\n"
            "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(r))\n")
    f = work / "imports.json"
    rc, out = run([py, "-c", code, str(f)], 900)
    return json.loads(f.read_text(encoding = "utf-8")) if f.is_file() else {"error": out[-800:]}


def pip(specs, torch_ver):
    cons = work / "constraints.txt"
    cons.write_text(f"torch=={torch_ver}\n", encoding = "utf-8")
    rc, out = run([py, "-m", "pip", "install", "-q", "-c", str(cons), *specs], 2400)
    if rc != 0 and shutil.which("uv"):
        rc, out = run(["uv", "pip", "install", "--python", py, "-c", str(cons), *specs], 2400)
    return rc, out[-2000:]


def deps():
    before = probe_imports()
    rec = {"before": before}
    specs = []
    for n in NEED:
        if not before.get(n) and n != "unsloth_zoo":  # the git zoo is installed (imports only after unsloth); never pip it
            specs.append({"torchao": "torchao>=0.15.0", "gguf": "gguf>=0.10.0"}.get(n, n))
    if a.item in NEW_TF and str(before.get("transformers") or "").split("+")[0] != "5.27.1":
        specs += ["transformers==5.27.1", "trl==1.19.0", "peft==0.22.0"]
    rec["installed"] = specs
    if specs and before.get("torch"):
        rec["pip_rc"], rec["pip_tail"] = pip(specs, before["torch"])
        rec["after"] = probe_imports()
    return rec


def run_tests():
    files = TESTS[a.item]
    carried = []
    for f in files:
        if not (ck / f).is_file() and (HERE / "am30_tests" / Path(f).name).is_file():
            shutil.copy(HERE / "am30_tests" / Path(f).name, ck / f)
            carried.append(f)
    sel = [f for f in files if Path(f).name.startswith("test_") and (ck / f).is_file()]
    if not sel:
        return {"rc": "no_tests", "cases": {}, "file": "", "carried_from_head": carried}
    junit = work / "junit.xml"
    rc, out = run([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "-rA", "--color=no",
                   f"--junitxml={junit}", "-o", "junit_family=xunit1", *sel], a.timeout,
                  {"UNSLOTH_COMPILE_LOCATION": str(work / "ucache_t"), "UNSLOTH_IS_PRESENT": "1"}, cwd = ck)
    cases = {}
    try:
        for case in ET.parse(junit).getroot().iter("testcase"):
            tid = f"{case.get('classname')}::{case.get('name')}"
            kids = {c.tag: c for c in case}
            oc = next((o for k, o in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")) if k in kids), "passed")
            el = kids.get({"error": "error", "failed": "failure", "skipped": "skipped"}.get(oc, ""), None)
            msg = "" if el is None else ((el.get("message") or "") + " " + (el.text or ""))[:600]
            cases[tid] = {"outcome": oc, "message": msg}
    except Exception as e:  # noqa: BLE001
        out += f"\nJUNIT {e!r}"
    return {"rc": rc, "cases": cases, "tail": out[-3000:], "file": " ".join(sel), "carried_from_head": carried}


def cell(tag, extra):
    cw = work / f"cell_{tag}"
    cw.mkdir(exist_ok = True)
    f = cw / "cell.json"
    rc, out = run([py, "-u", str(HERE / "am30_cell.py"), "--item", a.item, "--model", a.model, "--steps", str(a.steps), "--work", str(cw),
                   "--out", str(f)], a.timeout, {"UNSLOTH_COMPILE_LOCATION": str(cw / "ucache"), **extra}, cwd = cw)
    try:
        r = json.loads(f.read_text(encoding = "utf-8")) if f.is_file() else {"stage": "no_output"}
    except Exception as e:  # noqa: BLE001
        r = {"stage": "bad_output", "error": repr(e)}
    r["rc"] = rc
    r["output_tail"] = out[-2500:]
    r["env_extra"] = extra
    return r


if a.state not in ("base", "head"):
    obs["_skipped"] = ["deps", "tests", "cells"]
    obs["note"] = "regression mode compares base vs head only"
    save()
    sys.exit(0)

obs["commit"] = run(["git", "rev-parse", "HEAD"], 60, cwd = ck)[1].strip()
obs["deps"] = deps()
save()
obs["test"] = {"rc": "skipped", "cases": {}} if a.no_tests else run_tests()
save()
obs["opt"] = {}
if a.item == "clip":
    shim = {"UNSLOTH_BNB_SHIM": "1"} if a.force_shim else {}
    for oc, oenv in (("small8_pw", {"UNSLOTH_BNB_SHIM_MULTI_TENSOR": "0", **shim}), ("small8_mt", shim), ("small32_mt", shim)):
        of = work / f"opt_{oc}.json"
        rc, out = run([py, "-u", str(HERE / "am30_big_cell.py"), str(of), oc], a.timeout,
                      {"UNSLOTH_COMPILE_LOCATION": str(work / "ucache_opt"), **oenv})
        try:
            oo = json.loads(of.read_text(encoding = "utf-8")) if of.is_file() else {"error": "no output"}
        except Exception as e:  # noqa: BLE001
            oo = {"error": repr(e)}
        oo["rc"] = rc
        oo["output_tail"] = out[-1500:]
        obs["opt"][oc] = oo
        save()
obs["cells"] = {}
extra = {"UNSLOTH_LORA_BASE_INT8": "1", "UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN": "0"} if a.item == "int8" else {}
if a.force_shim:
    extra["UNSLOTH_BNB_SHIM"] = "1"
for i in range(a.repeats):
    obs["cells"][f"r{i}"] = cell(f"r{i}", extra)
    save()
