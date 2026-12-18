#!/usr/bin/env python3
"""AMDR probe: unsloth + unsloth-zoo main of 2026-12-16 (base) vs main of 2026-12-18 (head), at one state. Observes only.

The state's checkout is unsloth (core). unsloth-zoo is cloned at --zoo-base-sha (base) or --zoo-head-sha (head)
and appended to PYTHONPATH (ahead of site-packages). Each cell runs in its own process (amdr2_cell.py); then pytest
over the AMD-relevant test files of the two days of both repos (files absent at a state are recorded as such).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = os.name == "nt"
MISTRAL = "tiny_mistral"
# name -> (argv, extra env). sft16_a/b/c and muon_a/b repeat for the step-time noise floor (A/A).
CELLS = {
    "sft16_a": (["--mode", "sft", "--quant", "16"], {}),
    "sft16_b": (["--mode", "sft", "--quant", "16"], {}),
    "sft16_c": (["--mode", "sft", "--quant", "16"], {}),
    "sft4": (["--mode", "sft", "--quant", "4"], {}),
    "packed16": (["--mode", "sft", "--quant", "16", "--packing"], {}),
    "packed4": (["--mode", "sft", "--quant", "4", "--packing"], {}),
    "muon_a": (["--mode", "sft", "--quant", "16", "--optim", "muon"], {}),
    "muon_b": (["--mode", "sft", "--quant", "16", "--optim", "muon"], {}),
    "muon_nostack": (["--mode", "sft", "--quant", "16", "--optim", "muon"], {"UNSLOTH_MUON_STACK_APPLY": "0"}),
    "moe4": (["--mode", "moe", "--steps", "8"], {}),
    "grpo": (["--mode", "grpo", "--steps", "4"], {}),
    "grpo_kl_linear": (["--mode", "grpo", "--steps", "4"], {"UNSLOTH_GRPO_KL_CAP": "linear"}),
    "save16": (["--mode", "save", "--quant", "16"], {}),
    "save4": (["--mode", "save", "--quant", "4"], {}),
    "infer": (["--mode", "infer"], {}),
    # Longer timing repeats (60 steps), run on request via --cells.
    "t_sft16_a": (["--mode", "sft", "--quant", "16", "--steps", "60"], {}),
    "t_sft16_b": (["--mode", "sft", "--quant", "16", "--steps", "60"], {}),
    "t_sft16_c": (["--mode", "sft", "--quant", "16", "--steps", "60"], {}),
    "t_packed4_a": (["--mode", "sft", "--quant", "4", "--packing", "--steps", "60"], {}),
    "t_packed4_b": (["--mode", "sft", "--quant", "4", "--packing", "--steps", "60"], {}),
    "t_muon_a": (["--mode", "sft", "--quant", "16", "--optim", "muon", "--steps", "60"], {}),
    "t_muon_b": (["--mode", "sft", "--quant", "16", "--optim", "muon", "--steps", "60"], {}),
}
CORE_TESTS = [
    "tests/test_block_cudagraphs_packed_hf.py", "tests/test_block_cudagraphs_shared_kv.py",
    "tests/test_block_compile_rocm_cuda_stream.py", "tests/test_block_cudagraphs_gpu.py",
    "tests/test_block_cudagraphs_packed_gpu.py", "tests/test_block_cudagraphs_moe.py",
    "tests/test_block_cudagraphs_buckets_gpu.py", "tests/test_muon_stack_apply.py", "tests/test_muon_optimizer.py",
    "tests/test_glu_non_contiguous.py", "tests/test_nf4_non_contiguous_out.py",
    "tests/test_int4_packed_cache_and_strides.py", "tests/test_gguf_packed_int8_base.py",
    "tests/test_lora_offloaded_layer_adapters.py",
]
ZOO_TESTS = [
    "tests/test_grpo_kl_cap.py", "tests/test_grpo_adaptive_entropy.py", "tests/test_grpo_zero_advantage_skip.py",
    "tests/test_gguf_dequant_fast_launch.py", "tests/test_cpu_qlora_dequant_merge.py",
    "tests/test_cpu_tied_saved_embeddings.py", "tests/test_inkling2_replay_pin.py",
]
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32", "UNSLOTH_GATED_NORM_FP16", "UNSLOTH_OWN_8BIT_OPTIM",
         "UNSLOTH_ROCM_TUNABLEOP", "UNSLOTH_MULTI_LORA_TRITON", "UNSLOTH_BLOCK_CUDAGRAPHS", "UNSLOTH_BLOCK_COMPILE",
         "UNSLOTH_MUON_STACK_APPLY", "UNSLOTH_GRPO_KL_CAP")


def sh(cmd, log: Path, cwd = None, timeout = 1800):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode("utf-8"))
        fh.flush()
        try:
            return subprocess.run(cmd, cwd = cwd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout).returncode
        except Exception as e:  # noqa: BLE001
            fh.write(f"{e!r}\n".encode("utf-8"))
            return repr(e)


def make_env(checkout: str, zoo: str, extra: dict) -> dict:
    env = dict(os.environ)
    # differential.py already put the audit site + this checkout first; the zoo goes after them.
    pp = env.get("PYTHONPATH", "")
    if checkout not in pp.split(os.pathsep):
        pp = checkout + (os.pathsep + pp if pp else "")
    env["PYTHONPATH"] = pp + os.pathsep + zoo
    for k in CLEAR:
        env.pop(k, None)
    env["UNSLOTH_IS_PRESENT"] = "1"
    env.update(extra)
    return env


def run_pytest(root: str, tests: list, tag: str, env: dict, out_dir: Path, state: str, python: str,
               timeout: int) -> dict:
    present = [t for t in tests if (Path(root) / t).exists()]
    obs: dict = {"root": root, "selected": present, "absent_at_this_state": [t for t in tests if t not in present]}
    if not present:
        return obs
    junit = out_dir / f"junit_{state}_{tag}.xml"
    cmd = [python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=",
           "--continue-on-collection-errors", f"--junitxml={junit}", *present]
    obs["cmd"] = " ".join(cmd)
    try:
        p = subprocess.run(cmd, cwd = root, env = env, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = timeout)
        rc, out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as exc:
        so = exc.stdout or ""
        rc, out, err = -1, so.decode("utf-8", "replace") if isinstance(so, bytes) else so, "TimeoutExpired"
    (out_dir / f"pytest_{state}_{tag}.log").write_text(out + "\n--- stderr ---\n" + err, encoding = "utf-8")
    obs.update(rc = rc, tail = out[-4000:], stderr_tail = err[-1500:])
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
                    skipped[tid] = (kinds["skipped"].get("message") or "")[:200]
                else:
                    passed.append(tid)
        except Exception as e:  # noqa: BLE001
            obs["junit_error"] = repr(e)
    obs.update(passed = sorted(passed), failed = sorted(failed), skipped = skipped, fail_msgs = msgs,
               n_passed = len(passed), n_failed = len(failed), n_skipped = len(skipped))
    return obs


def run_cell(name: str, env: dict, out_dir: Path, state: str, python: str) -> dict:
    argv, extra = CELLS[name]
    out, log = out_dir / f"cell_{state}_{name}.json", out_dir / f"cell_{state}_{name}.log"
    model = out_dir / MISTRAL
    cmd = [python, "-u", str(HERE / "amdr2_cell.py"), "--out", str(out), "--model-dir", str(model), *argv]
    e = dict(env)
    e.update(extra)
    e["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{state}_{name}")
    with open(log, "wb") as fh:
        try:
            rc = subprocess.run(cmd, cwd = str(out_dir), env = e, stdout = fh, stderr = subprocess.STDOUT,
                                timeout = 1500).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec: dict = {"rc": rc}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as ex:  # noqa: BLE001
            rec["parse_error"] = repr(ex)
    else:
        rec["missing_output"] = True
    rec["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-2500:]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--zoo-base-sha", required = True)
    ap.add_argument("--zoo-head-sha", required = True)
    ap.add_argument("--zoo-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--cells", default = ",".join(CELLS))
    ap.add_argument("--no-pytest", action = "store_true")
    ap.add_argument("--timeout", type = int, default = 2400)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    checkout = str(Path(args.checkout).resolve())
    obs: dict = {"state": args.state, "checkout": checkout}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = checkout, capture_output = True,
                                     text = True).stdout.strip()
    obs["git_diff_shortstat"] = subprocess.run(["git", "diff", "--shortstat"], cwd = checkout, capture_output = True,
                                               text = True).stdout.strip()
    zsha = args.zoo_base_sha if args.state == "base" else args.zoo_head_sha
    zoo = out_dir / f"zoo_{args.state}"
    log = out_dir / f"zoo_setup_{args.state}.log"
    if not (zoo / ".git").exists():
        obs["zoo_clone"] = [sh(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", args.zoo_repo, str(zoo)], log),
                            sh(["git", "-c", "core.autocrlf=false", "checkout", "-q", "--detach", zsha], log,
                               cwd = str(zoo))]
    obs["zoo_dir"] = str(zoo)
    obs["zoo_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True,
                                     text = True).stdout.strip()
    obs["zoo_expected"] = zsha
    dump()
    env = make_env(checkout, str(zoo), {})
    obs["cells"] = {}
    if args.state != "merge":
        for name in [c for c in args.cells.split(",") if c in CELLS]:
            obs["cells"][name] = run_cell(name, env, out_dir, args.state, args.python)
            dump()
        if not args.no_pytest:
            penv = dict(env)
            penv["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{args.state}_pytest")
            obs["pytest_core"] = run_pytest(checkout, CORE_TESTS, "core", penv, out_dir, args.state, args.python,
                                            args.timeout)
            dump()
            # Zoo tests from the zoo checkout: the zoo first so its tests import their own tree.
            zenv = dict(penv)
            zenv["PYTHONPATH"] = str(zoo) + os.pathsep + penv["PYTHONPATH"]
            obs["pytest_zoo"] = run_pytest(str(zoo), ZOO_TESTS, "zoo", zenv, out_dir, args.state, args.python,
                                           args.timeout)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
