#!/usr/bin/env python3
"""Probe: unsloth-zoo Qwen4 top-k QSA packed rows through a document flex BlockMask, one state, gfx1151 ROCm.
Observes only; JSON via --out.

0. Venv (built once under --venv, shared by both states): ROCm torch from AMD's gfx1151 index, the head checkout's
   deps with transformers overridden to --transformers (the zoo caps it below the Qwen4 top-k QSA release), unsloth
   --no-deps (import guard only), pytest. The state's checkout is first on PYTHONPATH (UNSLOTH_IS_PRESENT=1).
1. The head's tests/test_qwen4_qsa_doc_flex.py: at the base it does not exist, so it is copied in (recorded as
   borrowed). pytest runs it with a small plugin (fx1_qsa_stats_plugin) that records, per test, the change of
   QWEN4_QSA_DOC_FLEX_STATS, the _DOC_FLEX_FAILED latch, the max abs diff of each assert_close and each cosine.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMD_INDEX = "https://repo.amd.com/rocm/whl/gfx1151/"
TORCH_PIN = "torch==2.11.0+rocm7.13.0"
TEST = "tests/test_qwen4_qsa_doc_flex.py"
CLEAR_ENV = ("UNSLOTH_QWEN4_QSA_DOC_FLEX", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "PYTEST_ADDOPTS")


def _sh(cmd, log, timeout = 3600, env = None, cwd = None):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(cmd) + "\n").encode())
        fh.flush()
        try:
            return subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env, cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            return "timeout"
        except FileNotFoundError as e:
            fh.write(f"{e!r}\n".encode())
            return "not_found"


def _head_deps(head: str) -> list:
    import re
    try:
        import tomllib
        deps = tomllib.loads((Path(head) / "pyproject.toml").read_text(encoding = "utf-8"))["project"]["dependencies"]
    except Exception:  # noqa: BLE001
        return ["accelerate", "peft", "datasets", "trl", "numpy", "packaging", "psutil", "tqdm", "sentencepiece",
                "protobuf", "safetensors", "huggingface_hub", "regex", "typing_extensions"]
    return [d for d in deps if re.split(r"[<>=!~;\[ ]", d, maxsplit = 1)[0].strip().lower() not in ("transformers", "torch")]


def build_venv(venv: Path, head: str, transformers_pin: str, out_dir: Path) -> dict:
    py = venv / "bin" / "python"
    info: dict = {"venv": str(venv), "python": str(py)}
    marker = venv / ".amd_ci_ready"
    log = out_dir / "venv_build.log"
    if marker.is_file():
        info["reused"] = True
    else:
        uv = shutil.which("uv")
        info["uv"] = uv
        over = out_dir / "overrides.txt"
        over.write_text(f"transformers=={transformers_pin}\n", encoding = "utf-8")
        steps = []
        if uv:
            steps.append(("venv", [uv, "venv", "-q", "--seed", "--python", sys.executable, str(venv)]))
            pip = [uv, "pip", "install", "--python", str(py)]
            steps.append(("torch", pip + ["--index-url", AMD_INDEX, "--extra-index-url", "https://pypi.org/simple",
                                         "--index-strategy", "unsafe-best-match", TORCH_PIN]))
            steps.append(("deps", pip + ["--extra-index-url", "https://pypi.org/simple", "--override", str(over), head,
                                        f"transformers=={transformers_pin}", "pytest", "pytest-timeout"]))
            steps.append(("unsloth", pip + ["--extra-index-url", "https://pypi.org/simple", "--no-deps", "unsloth"]))
        else:
            steps.append(("venv", [sys.executable, "-m", "venv", str(venv)]))
            pip = [str(py), "-m", "pip", "install", "-q"]
            steps.append(("torch", pip + ["--index-url", AMD_INDEX, "--extra-index-url", "https://pypi.org/simple", TORCH_PIN]))
            steps.append(("deps", pip + ["--extra-index-url", "https://pypi.org/simple", "--no-deps", head]))
            # pip has no --override: install the head's own dependency list with transformers replaced by the pin.
            steps.append(("deps2", pip + ["--extra-index-url", AMD_INDEX, "--extra-index-url", "https://pypi.org/simple",
                                         TORCH_PIN, *_head_deps(head),
                                         f"transformers=={transformers_pin}", "requests", "pytest", "pytest-timeout"]))
            steps.append(("unsloth", pip + ["--extra-index-url", "https://pypi.org/simple", "--no-deps", "unsloth"]))
        info["steps"] = {}
        for name, cmd in steps:
            rc = _sh(cmd, log, timeout = 3000)
            info["steps"][name] = rc
            if rc != 0:
                info["error"] = f"step {name} rc={rc}"
                info["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-3000:]
                return info
        marker.write_text("ok", encoding = "utf-8")
    code = ("import json, torch, transformers; p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None; "
            "print('AMDCI' + json.dumps({'torch': torch.__version__, 'hip': torch.version.hip, 'transformers': transformers.__version__, "
            "'cuda_available': torch.cuda.is_available(), 'bf16': torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "
            "'device': p.name if p else None, 'arch': getattr(p, 'gcnArchName', None) if p else None}))")
    p = subprocess.run([str(py), "-c", code], capture_output = True, text = True)
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    info["env"] = json.loads(line[5:]) if line else {"error": (p.stderr or "")[-1500:]}
    return info


def _env(checkout: str, stats_file: Path | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = checkout + os.pathsep + str(HERE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["UNSLOTH_IS_PRESENT"] = "1"
    for k in CLEAR_ENV:
        env.pop(k, None)
    if stats_file is not None:
        env["FX1_QSA_STATS_OUT"] = str(stats_file)
    return env


def run_pytest(python: str, checkout: str, out_dir: Path, tag: str, timeout: int) -> dict:
    junit = out_dir / f"junit_{tag}.xml"
    stats = out_dir / f"stats_{tag}.json"
    has_to = subprocess.run([python, "-c", "import pytest_timeout"], capture_output = True).returncode == 0
    cmd = [python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-p", "fx1_qsa_stats_plugin",
           *(["--timeout", "1200"] if has_to else []), f"--junitxml={junit}", TEST]
    obs: dict = {"cmd": " ".join(cmd)}
    try:
        p = subprocess.run(cmd, cwd = checkout, env = _env(checkout, stats), capture_output = True, text = True, timeout = timeout)
        rc, out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as exc:
        rc, err = "timeout", "TimeoutExpired"
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    obs["rc"] = rc
    (out_dir / f"pytest_{tag}.log").write_text(out + "\n--- stderr ---\n" + err, encoding = "utf-8")
    obs["tail"] = out[-4000:]
    obs["stderr_tail"] = err[-1500:]
    passed, failed, skipped, msgs = [], [], {}, {}
    if junit.is_file():
        try:
            for tc in ET.parse(junit).getroot().iter("testcase"):
                tid = f"{tc.get('classname')}::{tc.get('name')}"
                kinds = {c.tag: c for c in tc}
                if "failure" in kinds or "error" in kinds:
                    failed.append(tid)
                    k = kinds.get("failure", kinds.get("error"))
                    msgs[tid] = ((k.get("message") or "") + "\n" + (k.text or "")[-1200:])[:1600]
                elif "skipped" in kinds:
                    skipped[tid] = (kinds["skipped"].get("message") or "")[:300]
                else:
                    passed.append(tid)
        except Exception as e:  # noqa: BLE001
            obs["junit_error"] = repr(e)
    obs.update(passed = sorted(passed), failed = sorted(failed), skipped = skipped, fail_msgs = msgs,
               n_passed = len(passed), n_failed = len(failed), n_skipped = len(skipped))
    if stats.is_file():
        try:
            obs["per_test"] = json.loads(stats.read_text(encoding = "utf-8"))
        except Exception as e:  # noqa: BLE001
            obs["per_test_error"] = repr(e)
    return obs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--head-checkout", required = True)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--use-python", default = None, help = "skip the venv build and use this interpreter (local harness check)")
    ap.add_argument("--transformers", default = "5.26.0")
    ap.add_argument("--timeout", type = int, default = 3600)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"{args.state}_artifacts"
    out_dir.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True, text = True).stdout.strip()
    src = Path(args.checkout) / "unsloth_zoo/temporary_patches/qwen4_exp.py"
    obs["has_doc_flex_stats"] = src.is_file() and "QWEN4_QSA_DOC_FLEX_STATS" in src.read_text(encoding = "utf-8")

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    if args.use_python:
        python = args.use_python
        obs["venv"] = {"python": python, "local": True}
    else:
        obs["venv"] = build_venv(args.venv.resolve(), args.head_checkout, args.transformers, out_dir)
        python = obs["venv"]["python"]
        if obs["venv"].get("error"):
            dump()
            return 0
    p = subprocess.run([python, "-c", "import unsloth_zoo; print('AMDCI' + unsloth_zoo.__file__)"],
                       cwd = args.checkout, env = _env(args.checkout), capture_output = True, text = True)
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    obs["unsloth_zoo_file"] = line[5:] if line else None
    obs["unsloth_zoo_import_error"] = None if line else (p.stdout + p.stderr)[-2000:]
    dump()
    dst = Path(args.checkout) / TEST
    obs["test_borrowed"] = not dst.is_file()
    if obs["test_borrowed"]:
        shutil.copyfile(Path(args.head_checkout) / TEST, dst)
    try:
        obs["pytest"] = run_pytest(python, args.checkout, out_dir, args.state, args.timeout)
    finally:
        if obs["test_borrowed"]:
            dst.unlink(missing_ok = True)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
