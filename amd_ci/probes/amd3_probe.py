#!/usr/bin/env python3
"""AMD3 probe: unsloth b1ab928eb3 + zoo daac4c575 vs main, base vs head, at one state. Observes only.

The state's checkout is unsloth (core). unsloth-zoo is cloned at --zoo-base-sha (base) or --zoo-head-sha (head)
and appended to PYTHONPATH (ahead of site-packages). Each cell runs in its own process (amdr_cell.py); then pytest
over the day's AMD-relevant test files of both repos (files absent at a state are recorded as such).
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
LLAMA3 = "tiny_llama3"
QWEN35 = "tiny_qwen35"
# name -> (argv, extra env). sft16 runs twice (A/A) for the step-time noise floor.
CELLS = {
    "sft16": (["--mode", "sft", "--quant", "16"], {}),
    "sft16_rep": (["--mode", "sft", "--quant", "16"], {}),
    "sft4": (["--mode", "sft", "--quant", "4"], {}),
    "opt_adamw8_own": (["--mode", "sft", "--quant", "16", "--optim", "adamw_8bit"], {}),
    "opt_paged8_4bit": (["--mode", "sft", "--quant", "4", "--optim", "paged_adamw_8bit"], {}),
    "resume8": (["--mode", "resume"], {}),
    "fullft_adamw8": (["--mode", "fullft", "--optim", "adamw_8bit"], {}),
    "fullft_muon": (["--mode", "fullft", "--optim", "muon"], {}),
    "fullft_muon_qwen35": (["--mode", "fullft", "--optim", "muon", "--arch", "qwen35"], {}),
    "dpo": (["--mode", "dpo"], {}),
    "gdn_fp16_default": (["--mode", "gdn"], {}),
    "gdn_fp16_gated1": (["--mode", "gdn"], {"UNSLOTH_GATED_NORM_FP16": "1"}),
    "multilora": (["--mode", "multilora"], {}),
    "save16": (["--mode", "save", "--quant", "16"], {}),
    "save4": (["--mode", "save", "--quant", "4"], {}),
    "infer": (["--mode", "infer"], {}),
    "flm16": (["--mode", "flm", "--quant", "16"], {}),
    "flm4": (["--mode", "flm", "--quant", "4"], {}),
    "grpo": (["--mode", "grpo", "--quant", "16"], {}),
    "sft16_adamw4": (["--mode", "sft", "--quant", "16", "--optim", "adamw_4bit_unsloth"], {}),
    # Follow-up: 8-bit Muon momentum forced on for the tiny models (split_fused on / off), #23717.
    "fullft_muon8_qwen35": (["--mode", "fullft", "--optim", "muon", "--arch", "qwen35", "--optim-args",
                             "momentum_8bit=true"], {"UNSLOTH_MUON_8BIT_MIN_NUMEL": "0"}),
    "fullft_muon8_qwen35_nosplit": (["--mode", "fullft", "--optim", "muon", "--arch", "qwen35", "--optim-args",
                                     "momentum_8bit=true,split_fused=false"], {"UNSLOTH_MUON_8BIT_MIN_NUMEL": "0"}),
    "fullft_muon8": (["--mode", "fullft", "--optim", "muon", "--optim-args", "momentum_8bit=true"],
                     {"UNSLOTH_MUON_8BIT_MIN_NUMEL": "0"}),
}
CORE_TESTS = [
    "tests/test_bf16_stochastic_rounding_v_floor.py", "tests/test_bnb_resume_moment_precision.py",
    "tests/test_cpu_peft_moe_layer_scope.py", "tests/test_dpo_reference_snapshot.py",
    "tests/test_fsdp2_bnb_optim_v_floor.py", "tests/test_fsdp2_float8_weights.py",
    "tests/test_gguf_packed_modules_to_save.py", "tests/test_grpo_prompt_mean_empty_rows.py",
    "tests/test_grpo_rloo_max_new_tokens_truncation.py", "tests/test_grpo_rloo_reference_snapshot.py",
    "tests/test_multi_lora.py", "tests/test_multi_lora_fp8_base.py", "tests/test_muon_gdn_split.py",
    "tests/test_muon_split_fused_8bit.py", "tests/test_pp_env_dft_args_subclass.py",
    "tests/test_pp_env_qat_distill_refusal.py", "tests/test_resume_adamw4bit_dense_lora_trainer.py",
    "tests/test_rl_reference_adapter_vocab_rope.py", "tests/test_trainer_resume_reference_adapter.py",
    "tests/test_own_8bit_embedding_state.py", "tests/test_bf16_stochastic_rounding_fused_gpu.py",
    "tests/test_own_8bit_optim_gpu.py", "tests/test_muon_optimizer.py", "tests/test_muon_bf16_stochastic_rounding.py",
    "tests/test_adamw_4bit_embedding_8bit.py",
]
# Multi-process gloo tests: own suite and timeout so one hang cannot eat the main suite's results.
CORE_GLOO_TESTS = [
    "tests/test_muon_fsdp2_split_fused_gloo.py", "tests/test_pp_env_qat_distill_gloo.py",
    "tests/test_fsdp2_native_resume_split_embedding_low_bit_gloo.py",
]
ZOO_TESTS = [
    "tests/test_cpu_backend.py", "tests/test_cpu_lora_mlp_off_frozen_experts.py", "tests/test_cpu_moe_expert_lora.py",
    "tests/test_cpu_preference_reference_and_cache.py", "tests/test_cpu_reference_rope.py",
    "tests/test_gated_norm_fp16.py", "tests/test_gemma3_attention_offload_hooks.py",
    "tests/test_merge_lora_bias_premerged.py", "tests/test_temporary_patches_imports.py",
]
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32", "UNSLOTH_GATED_NORM_FP16", "UNSLOTH_OWN_8BIT_OPTIM",
         "UNSLOTH_ROCM_TUNABLEOP", "UNSLOTH_MULTI_LORA_TRITON", "UNSLOTH_MUON_8BIT_MIN_NUMEL")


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


def run_pytest_per_file(root: str, tests: list, tag: str, env: dict, out_dir: Path, state: str, python: str,
                        timeout: int) -> dict:
    """Each file in its own pytest process with its own timeout: one hang or one process-wide patch stays local."""
    agg: dict = {"root": root, "per_file": {}, "passed": [], "failed": [], "skipped": {}, "fail_msgs": {},
                 "absent_at_this_state": [t for t in tests if not (Path(root) / t).exists()]}
    for i, t in enumerate(tests):
        if not (Path(root) / t).exists():
            continue
        o = run_pytest(root, [t], f"{tag}_{i:02d}", env, out_dir, state, python, timeout)
        agg["per_file"][t] = {k: o.get(k) for k in ("rc", "n_passed", "n_failed", "n_skipped")}
        if o.get("rc") == -1:
            agg["failed"].append(f"{t}::<file timed out after {timeout}s>")
        agg["passed"] += o.get("passed") or []
        agg["failed"] += o.get("failed") or []
        agg["skipped"].update(o.get("skipped") or {})
        agg["fail_msgs"].update(o.get("fail_msgs") or {})
    agg["passed"], agg["failed"] = sorted(agg["passed"]), sorted(agg["failed"])
    agg.update(n_passed = len(agg["passed"]), n_failed = len(agg["failed"]), n_skipped = len(agg["skipped"]))
    return agg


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
        so = exc.stdout
        rc, out, err = -1, (so.decode("utf-8", "replace") if isinstance(so, bytes) else (so or "")), "TimeoutExpired"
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


def run_cell(name: str, env: dict, out_dir: Path, state: str, python: str, cfg: Path) -> dict:
    argv, extra = CELLS[name]
    out, log = out_dir / f"cell_{state}_{name}.json", out_dir / f"cell_{state}_{name}.log"
    model = out_dir / (QWEN35 if ("gdn" in name or "qwen35" in argv) else LLAMA3 if "flm" in argv else MISTRAL)
    cmd = [python, "-u", str(HERE / "amd3_cell.py"), "--out", str(out), "--model-dir", str(model),
           "--qwen35-config", str(cfg), *argv]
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
    ap.add_argument("--cells", default = ",".join(c for c in CELLS if not c.startswith("fullft_muon8")))
    ap.add_argument("--no-pytest", action = "store_true")
    ap.add_argument("--core-tests", default = "", help = "comma list replacing CORE_TESTS; the gloo suite is skipped")
    ap.add_argument("--zoo-tests", default = "", help = "comma list replacing ZOO_TESTS")
    ap.add_argument("--per-file", type = int, default = 0, help = "seconds per core test file, each its own process")
    ap.add_argument("--no-zoo-pytest", action = "store_true")
    ap.add_argument("--core-gloo-tests", default = "", help = "comma list of gloo tests run as their own suite")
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
    cfg = HERE / "amd3_qwen35_config.json"
    obs["cells"] = {}
    if args.state != "merge":
        for name in [c for c in args.cells.split(",") if c in CELLS]:
            obs["cells"][name] = run_cell(name, env, out_dir, args.state, args.python, cfg)
            dump()
        obs["pytest_skipped"] = bool(args.no_pytest)
        if not args.no_pytest:
            penv = dict(env)
            penv["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{args.state}_pytest")
            core_tests = [t for t in args.core_tests.split(",") if t] or CORE_TESTS
            if args.per_file:
                obs["pytest_core"] = run_pytest_per_file(checkout, core_tests, "core", penv, out_dir, args.state,
                                                         args.python, args.per_file)
            else:
                obs["pytest_core"] = run_pytest(checkout, core_tests, "core", penv, out_dir, args.state, args.python,
                                                args.timeout)
            dump()
            if args.core_gloo_tests:
                obs["pytest_core_gloo"] = run_pytest(checkout, [t for t in args.core_gloo_tests.split(",") if t],
                                                     "core_gloo", penv, out_dir, args.state, args.python, 1800)
            elif not args.core_tests:
                obs["pytest_core_gloo"] = run_pytest(checkout, CORE_GLOO_TESTS, "core_gloo", penv, out_dir,
                                                     args.state, args.python, 1200)
            dump()
            # Zoo tests from the zoo checkout: the zoo first so its tests import their own tree.
            if args.no_zoo_pytest:
                dump()
                return 0
            zenv = dict(penv)
            zenv["PYTHONPATH"] = str(zoo) + os.pathsep + penv["PYTHONPATH"]
            obs["pytest_zoo"] = run_pytest(str(zoo), [t for t in args.zoo_tests.split(",") if t] or ZOO_TESTS, "zoo", zenv, out_dir, args.state, args.python,
                                           args.timeout)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
