#!/usr/bin/env python3
"""AM27 probe: base vs head regression check on ROCm for one merged training change. Observes only.

--item distill|fp8|int4|muon|gguf. Per state:
  1. deps: torchao, peft, trl, transformers, datasets, gguf importable (missing ones pip installed with torch held);
     gguf item: transformers 5.18.0 (packed GGUF needs >= 5.18, unsloth caps at 5.18.0)
  2. the PR's test file (each state's own copy; gguf: the head's two new tests carried into the base)
  3. am27_cell.py --item X, --repeats times (separate processes: A/A spread), int4 item with
     UNSLOTH_QAT_WEIGHT_MEMO=0 (every step a memo miss, where the change acts) plus one default cell
The `merge` state (open PR only) is not measured: regression mode judges base vs head.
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
TESTS = {"actq": "tests/test_qat_lora_merged.py", "vocabft": "tests/test_qat_weight_memo.py"}
NEED = ("torchao", "peft", "unsloth_zoo", "trl", "transformers", "datasets", "accelerate", "gguf", "pytest")

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--item", required = True, choices = sorted(TESTS))
ap.add_argument("--repeats", type = int, default = 3)
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--steps", type = int, default = 12)
ap.add_argument("--timeout", type = int, default = 1800)
ap.add_argument("--no-tests", action = "store_true")
ap.add_argument("--caps", default = "", help = "int4 head only: extra memo-off cells with the row block element cap set to 1 << c (comma list)")
a = ap.parse_args()
py = sys.executable
ck = Path(a.checkout).resolve()
work = Path(tempfile.mkdtemp(prefix = f"am27_{a.item}_{a.state}_"))
obs: dict = {"state": a.state, "item": a.item, "checkout": str(ck), "os": os.name}


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def env_for(extra = None):
    e = dict(os.environ, UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8",
             PYTHONUTF8 = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    for k in ("PYTEST_ADDOPTS", "CI", "UNSLOTH_QAT_WEIGHT_MEMO", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE",
              "UNSLOTH_GC_KEEP_LAYERS", "UNSLOTH_QAT_DISTILL", "UNSLOTH_QAT_FP8_STE", "UNSLOTH_QAT_TRAINABLE_RECOMPUTE",
              "UNSLOTH_QAT_LORA_MODE", "UNSLOTH_QAT_LORA_FUSED"):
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
        if not before.get(n):
            specs.append({"torchao": "torchao>=0.15.0", "gguf": "gguf>=0.10.0"}.get(n, n))
    if not before.get("torchao_qat") and "torchao>=0.15.0" not in specs:
        specs.append("torchao>=0.15.0")
    if a.item == "gguf" and str(before.get("transformers") or "").split("+")[0] != "5.18.0":
        specs.append("transformers==5.18.0")
    rec["installed"] = specs
    if specs and before.get("torch"):
        rec["pip_rc"], rec["pip_tail"] = pip(specs, before["torch"])
        rec["after"] = probe_imports()
    return rec


def run_tests():
    test = TESTS[a.item]
    sel = []
    if a.item == "gguf":
        src = HERE / "am27_tests" / "test_gguf_packed_lora.py"  # the head's file (PR #23209)
        dst = ck / "tests" / "_am27_test_gguf_packed_lora.py"
        shutil.copy(src, dst)
        test, sel = str(dst.relative_to(ck)).replace("\\", "/"), ["-k", "repeated_default_packed_loads"]
    if not (ck / test).is_file():
        return {"rc": "absent", "cases": {}, "tail": f"{test} absent"}
    junit = work / "junit.xml"
    rc, out = run([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "-rA", "--color=no",
                   f"--junitxml={junit}", "-o", "junit_family=xunit1", test, *sel], a.timeout,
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
    return {"rc": rc, "cases": cases, "tail": out[-3000:], "file": test}


def cell(tag, extra):
    cw = work / f"cell_{tag}"
    cw.mkdir(exist_ok = True)
    f = cw / "cell.json"
    rc, out = run([py, "-u", str(HERE / "am27_cell.py"), "--item", a.item, "--model", a.model, "--steps", str(a.steps), "--work", str(cw),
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
obs["cells"] = {}
extra = {}
for i in range(a.repeats):
    obs["cells"][f"r{i}"] = cell(f"r{i}", extra)
    save()
if a.item == "vocabft":
    obs["cells"]["forced"] = cell("forced", {"UNSLOTH_QAT_TRAINABLE_RECOMPUTE": "1"})
    save()

if a.item == "int4" and a.state == "head" and a.caps:
    memo = ck / "unsloth" / "models" / "_qat_weight_memo.py"
    orig = memo.read_bytes()
    obs["variants"] = {}
    try:
        for c in [int(x) for x in a.caps.split(",") if x.strip()]:
            text = orig.decode("utf-8")
            needle = "(1 << 24) // w.shape[1]"
            obs["variants"][f"cap{c}_found"] = needle in text
            memo.write_bytes(text.replace(needle, f"(1 << {c}) // w.shape[1]").encode("utf-8"))
            for i in range(a.repeats):
                obs["variants"][f"cap{c}_r{i}"] = cell(f"cap{c}_r{i}", {"UNSLOTH_QAT_WEIGHT_MEMO": "0"})
                save()
    finally:
        memo.write_bytes(orig)
    save()
