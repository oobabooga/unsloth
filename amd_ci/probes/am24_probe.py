#!/usr/bin/env python3
"""Probe for unsloth-zoo #3681 (ROCm: benchmark_combo_kernel off, combo kernels on) at one state. Observes only.

Runs am24_cell.py in a fresh process per run, each with its own empty TORCHINDUCTOR_CACHE_DIR, TRITON_CACHE_DIR
and UNSLOTH_COMPILE_LOCATION (every run is a cold compile), --repeats times per case, interleaved
(full, moe, full, moe, ...). Builds the random-weight Qwen3-MoE checkpoint once per job (shared by both states,
seeded, so both states train the same weights). Counts compile-error lines in each run's log."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

BUILD_MOE = r'''
import sys, torch
from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
d = sys.argv[1]
cfg = Qwen3MoeConfig(vocab_size = 151936, hidden_size = 2048, intermediate_size = 6144, moe_intermediate_size = 768,
                     num_hidden_layers = 2, num_attention_heads = 32, num_key_value_heads = 4, head_dim = 128,
                     num_experts = 128, num_experts_per_tok = 8, decoder_sparse_step = 1, mlp_only_layers = [],
                     norm_topk_prob = True, max_position_embeddings = 4096, rope_theta = 1000000.0,
                     tie_word_embeddings = False, torch_dtype = "bfloat16")
torch.manual_seed(1234)
m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
m.save_pretrained(d)
AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B").save_pretrained(d)
print("built", sum(p.numel() for p in m.parameters()))
'''

BUILD_GPTOSS = r'''
import sys, torch
from transformers import AutoTokenizer, GptOssConfig, GptOssForCausalLM
d = sys.argv[1]
cfg = GptOssConfig(num_hidden_layers = 2, num_local_experts = 32, num_experts_per_tok = 4, hidden_size = 2880,
                   intermediate_size = 2880, num_attention_heads = 64, num_key_value_heads = 8, head_dim = 64,
                   layer_types = ["sliding_attention", "full_attention"], tie_word_embeddings = False,
                   torch_dtype = "bfloat16")
torch.manual_seed(1234)
m = GptOssForCausalLM(cfg).to(torch.bfloat16)
m.save_pretrained(d)
AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b").save_pretrained(d)
print("built", sum(p.numel() for p in m.parameters()))
'''

ERR_RE = re.compile(r"(InductorError|BackendCompilerFailed|LoweringException|torch\._dynamo\.exc\.|"
                    r"Dynamic shape on reduction dimension|CompilationError|Unsupported:|recompil|"
                    r"graph break|Traceback \(most recent call last\))", re.I)


def _env(checkout: str, cache: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = checkout + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["UNSLOTH_IS_PRESENT"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
    env["TRITON_CACHE_DIR"] = str(cache / "triton")
    env["UNSLOTH_COMPILE_LOCATION"] = str(cache / "unsloth_compiled_cache")
    for k in ("UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "UNSLOTH_COMBO_KERNELS"):
        env.pop(k, None)
    return env


def build_moe(python: str, moe_dir: Path, log: Path, src: str = BUILD_MOE) -> dict:
    if (moe_dir / "config.json").is_file() and any(moe_dir.glob("*.safetensors")):
        return {"built": False, "reused": True}
    moe_dir.mkdir(parents = True, exist_ok = True)
    t = time.time()
    with open(log, "wb") as fh:
        rc = subprocess.run([python, "-c", src, str(moe_dir)], stdout = fh, stderr = subprocess.STDOUT,
                            timeout = 1800).returncode
    return {"built": rc == 0, "rc": rc, "secs": round(time.time() - t, 1)}


def run_cell(python, checkout, case, idx, state, out_dir: Path, work: Path, steps, moe_dir, timeout) -> dict:
    tag = f"{state}_{case}_r{idx}"
    out, log = out_dir / f"cell_{tag}.json", out_dir / f"cell_{tag}.log"
    cache = work / tag
    shutil.rmtree(cache, ignore_errors = True)
    cache.mkdir(parents = True)
    cmd = [python, str(HERE / "am24_cell.py"), "--case", case, "--out", str(out), "--steps", str(steps),
           "--moe-dir", str(moe_dir)]
    t = time.time()
    with open(log, "wb") as fh:
        try:
            rc = subprocess.run(cmd, cwd = str(cache), env = _env(checkout, cache), stdout = fh,
                                stderr = subprocess.STDOUT, timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec: dict = {"rc": rc, "wall": round(time.time() - t, 1)}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["parse_error"] = repr(e)
    else:
        rec["missing_output"] = True
    text = log.read_text(encoding = "utf-8", errors = "replace")
    hits = [ln.strip()[:300] for ln in text.splitlines() if ERR_RE.search(ln)]
    rec["err_lines_n"] = len(hits)
    rec["err_lines"] = hits[:40]
    rec["log_tail"] = text[-3000:]
    shutil.rmtree(cache, ignore_errors = True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--cases", default = "full,moe")
    ap.add_argument("--repeats", type = int, default = 2)
    ap.add_argument("--steps", type = int, default = 25)
    ap.add_argument("--timeout", type = int, default = 1500)
    ap.add_argument("--ensure-triton-windows", default = "",
                    help = "Windows: pip spec installed when `import triton` fails (Inductor needs Triton)")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    root = Path(os.environ.get("RUNNER_TEMP") or out_dir) / "am24"
    work = root / "runs"
    moe_dir = root / "moe_model"
    obs: dict = {"state": args.state, "checkout": args.checkout, "runs": {}}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout,
                                     capture_output = True, text = True).stdout.strip()
    cases = args.cases.split(",")
    if args.ensure_triton_windows and os.name == "nt":
        chk = [args.python, "-c", "import triton; print(triton.__version__)"]
        r = subprocess.run(chk, capture_output = True, text = True)
        rec = {"before": (r.stdout.strip() or r.stderr.strip()[-200:])}
        if r.returncode != 0:
            ins = subprocess.run([args.python, "-m", "pip", "install", "-q", args.ensure_triton_windows],
                                 capture_output = True, text = True, timeout = 900)
            rec["install_rc"], rec["install_tail"] = ins.returncode, (ins.stdout + ins.stderr)[-1500:]
            r = subprocess.run(chk, capture_output = True, text = True)
        rec["after"] = r.stdout.strip() or r.stderr.strip()[-300:]
        obs["triton_windows"] = rec
    if "moe" in cases:
        obs["moe_build"] = build_moe(args.python, moe_dir, out_dir / f"moe_build_{args.state}.log")
    if "gptoss" in cases:
        obs["gptoss_build"] = build_moe(args.python, root / "gptoss_model", out_dir / f"gptoss_build_{args.state}.log",
                                        BUILD_GPTOSS)
    for i in range(args.repeats):
        for case in cases:
            obs["runs"].setdefault(case, []).append(
                run_cell(args.python, args.checkout, case, i, args.state, out_dir, work,
                         min(args.steps, 10) if case == "gptoss" else args.steps,
                         root / "gptoss_model" if case == "gptoss" else moe_dir, args.timeout))
            args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
