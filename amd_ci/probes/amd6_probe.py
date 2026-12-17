#!/usr/bin/env python3
"""AMD6 probe (from the AMR probe): one unsloth PR (or commit pair) with a pinned unsloth-zoo per state, base vs head
(and the merge state when --merge-cells). Observes only.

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
Q06 = ["--model", "unsloth/Qwen3-0.6B", "--steps", "30", "--max-len", "256"]
L1B = ["--model", "unsloth/Llama-3.2-1B-Instruct", "--steps", "30", "--max-len", "256"]
# name -> (argv, extra env). *_rep cells repeat their twin (A/A spread for step time / peak memory).
Q06 = ["--model", "unsloth/Qwen3-0.6B", "--steps", "30", "--max-len", "256"]
NOHIPCC = {"__NO_HIPCC__": "1"}
CELLS = {
    "sft16": (["--mode", "sft", "--quant", "16", "--steps", "20"], {}),
    "sft16_rep": (["--mode", "sft", "--quant", "16", "--steps", "20"], {}),
    "sft16_pack": (["--mode", "sft", "--quant", "16", "--steps", "20", "--packing"], {}),
    "sft16_cg": (["--mode", "sft", "--quant", "16", "--steps", "20"], {"UNSLOTH_BLOCK_CUDAGRAPHS": "1"}),
    "q06_bf16": (["--mode", "sft", "--quant", "16", *Q06], {}),
    "q06_bf16_rep": (["--mode", "sft", "--quant", "16", *Q06], {}),
    "q06_4": (["--mode", "sft", "--quant", "4", *Q06], {}),
    "q06_4_rep": (["--mode", "sft", "--quant", "4", *Q06], {}),
    "q06_pack": (["--mode", "sft", "--quant", "16", "--packing", *Q06], {}),
    "q06_pack_rep": (["--mode", "sft", "--quant", "16", "--packing", *Q06], {}),
    "q06_pack_rep2": (["--mode", "sft", "--quant", "16", "--packing", *Q06], {}),
    "moe16": (["--mode", "moe", "--quant", "16", "--steps", "20"], {}),
    "moe16_rep": (["--mode", "moe", "--quant", "16", "--steps", "20"], {}),
    "moe4": (["--mode", "moe", "--quant", "4", "--steps", "20"], {}),
    "gdn16": (["--mode", "gdn", "--arch", "qwen35"], {}),
    "grpo": (["--mode", "grpo"], {}),
    "offload_none": (["--mode", "offload", "--offload-tag", "none", "--model", "unsloth/Qwen3-0.6B"], {"UNSLOTH_RETURN_LOGITS": "1"}),
    "offload_last": (["--mode", "offload", "--offload-tag", "last", "--model", "unsloth/Qwen3-0.6B"], {"UNSLOTH_RETURN_LOGITS": "1"}),
    "offload_tail": (["--mode", "offload", "--offload-tag", "tail", "--model", "unsloth/Qwen3-0.6B"], {"UNSLOTH_RETURN_LOGITS": "1"}),
    "offload_train": (["--mode", "offload", "--offload-tag", "train", "--model", "unsloth/Qwen3-0.6B"], {"UNSLOTH_RETURN_LOGITS": "1"}),
}
CORE_TESTS = [
    "tests/test_fp16_skip_watch.py", "tests/test_dora_misaligned_compile.py", "tests/test_decision_model.py",
    "tests/test_lora_init.py", "tests/test_label_smoothing_vlm_shift.py", "tests/test_stale_kernel_hint.py",
    "tests/python/test_prebuilt_cuda_wheels.py", "tests/test_adamw_4bit_trainable_tokens_bits.py",
    "tests/test_adamw_4bit_embedding_8bit.py", "tests/test_adamw_4bit_resume_embedding_bits.py",
    "tests/test_gc_keep_layers_full_finetuning.py", "tests/test_gradient_checkpointing_off_honoured.py",
    "tests/test_loraplus_trl_configs.py", "tests/test_dora_moe_expert_targets.py",
    "tests/test_grpo_scalerl_resampling.py", "tests/test_packed_mask_position_ids.py",
    "tests/test_vision_gc_offload_owner.py", "tests/test_grpo_packing_leak_probe.py",
    "tests/test_pissa_ref_adapter_copy.py", "tests/test_unsloth_device_map_process_vram.py",
    "tests/test_qat_zero_layer_warning.py", "tests/test_peft_lora_only_bias.py",
    "tests/test_embedding_lora_learning_rate.py", "tests/test_flex_mask_graph_breaks.py",
    "tests/test_muon_task_heads.py", "tests/test_parallel_env.py", "tests/test_block_cudagraphs_buckets.py",
    "tests/test_block_cudagraphs_buckets_gpu.py", "tests/test_block_cudagraphs_gpu.py",
    "tests/test_dora_traced_base_weight.py", "tests/test_compressed_tensors_int4.py",
    "tests/test_tokenizers_v1_compat.py", "tests/test_nonfinite_debug.py",
    "tests/test_multi_lora_compiled_inference_base_cpu.py", "tests/test_decode_promote.py",
    "tests/utils/test_rocm_sdpa_check.py", "tests/test_packed_modules_to_save.py",
    "tests/test_optimizer_state_offload_pin_budget.py", "tests/test_trl_fused_lm_head_llama4_backbone.py",
    "tests/test_align_special_tokens_baked_eos.py", "tests/test_muon_optimizer.py",
]
# Multi-process gloo tests: own suite and timeout so one hang cannot eat the main suite's results.
CORE_GLOO_TESTS = [
    "tests/test_muon_fsdp2_8bit_gloo.py", "tests/test_muon_fsdp2_split_fused_gloo.py",
    "tests/test_fsdp2_native_muon_8bit_trainer_gloo.py", "tests/test_fsdp2_native_trainer_args_gloo.py",
    "tests/test_lora_init_rank_agreement_gloo.py", "tests/test_fsdp2_native_adamw4bit_embedding_bits_resume_gloo.py",
]
ZOO_TESTS = [
    "tests/test_moe_gc_legacy_router_replay.py", "tests/test_mistral_large4_kv_sharing_checkpoint.py",
    "tests/test_grpo_luspo_zero_advantage_skip.py", "tests/test_grpo_zero_advantage_skip.py",
    "tests/test_lora_init_seed.py", "tests/test_process_vram_budget.py", "tests/test_block_swap_layer_major_moe.py",
    "tests/test_manual_grouped_mm_compile.py", "tests/test_moe_gc_experts_interface_routing.py",
    "tests/test_moe_gc_qwen3_moe_legacy_routing.py", "tests/test_moe_gc_torch_reentrant_checkpoint.py",
    "tests/test_routing_replay_checkpoint_divergent_recompute.py", "tests/test_sequence_tiling_compiled_moe_routing.py",
    "tests/test_loss_normalization_contract.py", "tests/test_mxfp4_experts_forward_routed.py",
    "tests/test_grpo_rollout_correction.py", "tests/test_grpo_zero_step_compiles_once.py",
    "tests/test_merge_standalone_trainable_tokens.py", "tests/test_pixtral_kernelized_init.py",
    "tests/test_block_swap.py", "tests/test_moe_wrapper_router_logits_default.py",
    "tests/test_fused_ce_logits_scaling_through_getattr.py", "tests/test_vllm_save_lora_extra_adapter_state.py",
    "tests/test_temporary_patches_imports.py",
]
# Studio unit tests of #23973 (torch 2.15 wheel reuse) and #23974 (user-level C compiler), from studio/backend.
STUDIO_TESTS = [
    "tests/test_wheel_utils_windows_kernels.py", "tests/test_linux_user_c_compiler.py",
]
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32", "UNSLOTH_GATED_NORM_FP16", "UNSLOTH_OWN_8BIT_OPTIM",
         "UNSLOTH_ROCM_TUNABLEOP", "UNSLOTH_MULTI_LORA_TRITON", "UNSLOTH_MUON_8BIT_MIN_NUMEL",
         "UNSLOTH_BLOCK_CUDAGRAPHS", "UNSLOTH_BLOCK_COMPILE", "UNSLOTH_MOE_BACKEND", "UNSLOTH_GC_KEEP_LAYERS")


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
    model = out_dir / (QWEN35 if ("gdn" in name or "qwen35" in argv) else LLAMA3 if "flm" in argv
                       else "tiny_mistral_odd" if "mistral_odd" in argv else MISTRAL)
    cmd = [python, "-u", "-X", "faulthandler", str(HERE / "amd6_cell.py"), "--out", str(out), "--model-dir", str(model),
           "--qwen35-config", str(cfg), "--checkout-root", str(env.get("AMD6_CHECKOUT", "")), *argv]
    e = dict(env)
    e.update(extra)
    if e.pop("__NO_HIPCC__", None):
        # The reporter's box: no ROCm HIP SDK, so no hipcc anywhere on PATH (ROCm runtime libs stay).
        # A dir holding hipcc is replaced by a mirror of its other entries (symlinks), so cc / gcc / ld stay.
        keep = []
        for i, d in enumerate(x for x in e.get("PATH", "").split(os.pathsep) if x):
            if not any((Path(d) / n).exists() for n in ("hipcc", "hipcc.bat", "hipcc.pl")):
                keep.append(d)
                continue
            m = out_dir / f"nohipcc_path_{state}_{name}_{i}"
            m.mkdir(parents = True, exist_ok = True)
            for f in Path(d).iterdir():
                if f.name.startswith("hipcc") or (m / f.name).exists():
                    continue
                try:
                    (m / f.name).symlink_to(f)
                except OSError:
                    pass
            keep.append(str(m))
        e["PATH"] = os.pathsep.join(keep)
        e.pop("HIPCC", None)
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
    ap.add_argument("--zoo-merge-sha", default = "")
    ap.add_argument("--zoo-head-patch", default = "", help = "diff (beside this probe) applied to the head zoo")
    ap.add_argument("--merge-cells", default = "", help = "cells also run at the merge state (needs --zoo-merge-sha)")
    ap.add_argument("--studio-tests", default = "")
    ap.add_argument("--zoo-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--cells", default = ",".join(CELLS))
    ap.add_argument("--no-studio-pytest", action = "store_true")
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
    zsha = {"base": args.zoo_base_sha, "head": args.zoo_head_sha}.get(args.state) or args.zoo_merge_sha or args.zoo_head_sha
    zoo = out_dir / f"zoo_{args.state}"
    log = out_dir / f"zoo_setup_{args.state}.log"
    if not (zoo / ".git").exists():
        obs["zoo_clone"] = [sh(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", args.zoo_repo, str(zoo)], log),
                            sh(["git", "-c", "core.autocrlf=false", "checkout", "-q", "--detach", zsha], log,
                               cwd = str(zoo))]
    if args.state == "head" and args.zoo_head_patch and "zoo_patch" not in obs:
        obs["zoo_patch"] = sh(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn",
                               str(HERE / args.zoo_head_patch)], log, cwd = str(zoo))
    obs["zoo_diff_shortstat"] = subprocess.run(["git", "diff", "--shortstat"], cwd = zoo, capture_output = True,
                                               text = True).stdout.strip()
    obs["zoo_dir"] = str(zoo)
    obs["zoo_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True,
                                     text = True).stdout.strip()
    obs["zoo_expected"] = zsha
    dump()
    env = make_env(checkout, str(zoo), {"AMD6_CHECKOUT": checkout})
    cfg = HERE / "amr_qwen35_config.json"
    obs["cells"] = {}
    obs["unknown_cells"] = [c for c in (args.cells + "," + args.merge_cells).split(",") if c and c not in CELLS]
    if args.state == "merge":
        mc = [c for c in args.merge_cells.split(",") if c in CELLS]
        for name in mc:
            obs["cells"][name] = run_cell(name, env, out_dir, args.state, args.python, cfg)
            dump()
        obs["_skipped"] = [c for c in args.cells.split(",") if c not in mc] + ["pytest"]
    if args.state != "merge":
        for name in [c for c in args.cells.split(",") if c in CELLS]:
            obs["cells"][name] = run_cell(name, env, out_dir, args.state, args.python, cfg)
            dump()
        obs["pytest_skipped"] = bool(args.no_pytest)
        if not args.no_pytest:
            penv = dict(env)
            penv["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{args.state}_pytest")
            core_tests = [t for t in args.core_tests.split(",") if t]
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
            elif False:
                obs["pytest_core_gloo"] = run_pytest(checkout, CORE_GLOO_TESTS, "core_gloo", penv, out_dir,
                                                     args.state, args.python, 1200)
            dump()
            if args.studio_tests:
                obs["pytest_studio"] = run_pytest(str(Path(checkout) / "studio" / "backend"),
                                                  [t for t in args.studio_tests.split(",") if t], "studio",
                                                  penv, out_dir, args.state, args.python, 900)
            dump()
            # Zoo tests from the zoo checkout: the zoo first so its tests import their own tree.
            if args.no_zoo_pytest or not args.zoo_tests:
                dump()
                return 0
            zenv = dict(penv)
            zenv["PYTHONPATH"] = str(zoo) + os.pathsep + penv["PYTHONPATH"]
            obs["pytest_zoo"] = run_pytest(str(zoo), [t for t in args.zoo_tests.split(",") if t], "zoo", zenv, out_dir, args.state, args.python,
                                           args.timeout)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
