#!/usr/bin/env python3
"""Probe: tiny bf16 LoRA SFT (text-only Inkling-2 Mini fake + tiny Qwen3-MoE) at one unsloth-zoo state, with the
matching unsloth commit for that state. Observes only; JSON to --out.

The state's zoo checkout is first on PYTHONPATH (differential.py); the unsloth tree for the state (cloned here at
--uns-base / --uns-head) follows it, ahead of site-packages. Shared setup (pinned transformers / trl / peft, the
random-weight Inkling fake, model downloads) runs once and is reused by every state."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE.parent / "fixtures"
UNS_URL = "https://github.com/unslothai/unsloth"
INK_TOK_REPO = "unsloth/Inkling-2-Mini"
QWEN_MOE = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"

BUILD_FAKE = r'''
import json, os, shutil, sys, torch
from huggingface_hub import hf_hub_download, HfApi
from transformers import AutoConfig, AutoModelForCausalLM
fix, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
shutil.copy(os.path.join(fix, "ik18_inkling_text_config.json"), os.path.join(out, "config.json"))
shutil.copy(os.path.join(fix, "ik18_inkling_generation_config.json"), os.path.join(out, "generation_config.json"))
info = {"tokenizer_repo": "%s" % sys.argv[3]}
try:
    info["tokenizer_sha"] = HfApi().model_info(sys.argv[3]).sha
except Exception as e:
    info["tokenizer_sha"] = "unknown: " + repr(e)[:200]
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
    p = hf_hub_download(sys.argv[3], f)
    shutil.copy(p, os.path.join(out, f))
cfg = AutoConfig.from_pretrained(out)
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
g = torch.Generator().manual_seed(0)
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith(("query", "static_weight", "proj")) or "e_score_correction_bias" in n:
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        elif n.endswith("gate.weight"):
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    for n, b in m.named_buffers():
        if "e_score_correction_bias" in n:
            b.copy_(torch.randn(b.shape, generator=g) * 0.05)
m.to(torch.bfloat16).save_pretrained(out)
info["class"] = type(m).__name__
info["params_m"] = sum(p.numel() for p in m.parameters()) / 1e6
info["model_type"] = cfg.model_type
from huggingface_hub import snapshot_download
info["qwen_moe_path"] = snapshot_download(sys.argv[4])
json.dump(info, open(os.path.join(out, "ik18_build.json"), "w"))
'''


def sh(cmd, log: Path, timeout = 3600, env = None, cwd = None):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode())
        fh.flush()
        try:
            return subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env,
                                  cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def base_env(work: Path) -> dict:
    env = dict(os.environ)
    env["HF_HOME"] = str(work / "hf")
    env["UNSLOTH_IS_PRESENT"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def setup_once(work: Path, python: str, log: Path) -> dict:
    marker = work / "setup.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding = "utf-8"))
    info: dict = {"t0": time.time()}
    env = base_env(work)
    pins = Path(os.environ.get("AMD_CI_WORK", str(work))) / "torch_pins.txt"
    cmd = [python, "-m", "pip", "install", "-q"] + (["-c", str(pins)] if pins.is_file() else []) + [
        "transformers==5.27.0", "trl==1.20.0", "peft==0.22.0"]
    info["pip_rc"] = sh(cmd, log, timeout = 1800, env = env)
    if sys.platform == "win32":
        # No ROCm triton wheel for Windows on AMD's index; triton-windows (3.7 line pairs with torch 2.11).
        info["triton_windows_rc"] = sh([python, "-m", "pip", "install", "triton-windows>=3.7,<3.8"], log, timeout = 900,
                                       env = env)
        t = subprocess.run([python, "-c", "import triton, triton.backends; print(triton.__version__, triton.__file__, "
                            "sorted(getattr(triton.backends, 'backends', {}).keys()))"],
                           capture_output = True, text = True, env = env)
        info["triton_import"] = (t.stdout + t.stderr)[-3000:]
    info["pip_freeze"] = subprocess.run([python, "-m", "pip", "freeze"], capture_output = True, text = True,
                                        env = env).stdout[-8000:]
    fake = work / "fake_mini_tiny_text"
    info["fake_rc"] = sh([python, "-c", BUILD_FAKE, str(FIX), str(fake), INK_TOK_REPO, QWEN_MOE], log, timeout = 1800,
                         env = env)
    bj = fake / "ik18_build.json"
    if bj.is_file():
        info["fake"] = json.loads(bj.read_text(encoding = "utf-8"))
    info["fake_path"] = str(fake)
    info["setup_s"] = round(time.time() - info.pop("t0"), 1)
    marker.write_text(json.dumps(info, indent = 1), encoding = "utf-8")
    return info


def clone_unsloth(work: Path, state: str, sha: str, log: Path) -> dict:
    dst = work / f"uns_{state}"
    if not (dst / "unsloth" / "__init__.py").is_file():
        dst.mkdir(parents = True, exist_ok = True)
        for c in (["git", "init", "-q"], ["git", "-c", "core.autocrlf=false", "fetch", "-q", "--depth", "1", UNS_URL, sha],
                  ["git", "-c", "core.autocrlf=false", "checkout", "-q", "FETCH_HEAD"]):
            sh(c, log, timeout = 900, cwd = str(dst))
    got = subprocess.run(["git", "rev-parse", "HEAD"], cwd = str(dst), capture_output = True, text = True).stdout.strip()
    return {"path": str(dst), "want": sha, "got": got, "ok": got == sha}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--uns-base", required = True)
    ap.add_argument("--uns-head", required = True)
    ap.add_argument("--steps", type = int, default = 25)
    ap.add_argument("--reps", type = int, default = 2)
    a = ap.parse_args()
    a.out = a.out.resolve()
    out_dir = a.out.parent
    work = Path(os.environ.get("AMD_CI_WORK") or out_dir.parent) / "ik18"
    work.mkdir(parents = True, exist_ok = True)
    log = out_dir / f"ik18_setup_{a.state}.log"
    obs: dict = {"state": a.state, "checkout": a.checkout,
                 "zoo_git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd = a.checkout, capture_output = True,
                                                text = True).stdout.strip()}
    obs["setup"] = setup_once(work, a.python, log)
    sha = a.uns_base if a.state == "base" else a.uns_head
    obs["unsloth_tree"] = clone_unsloth(work, a.state, sha, log)
    env = base_env(work)
    env["PYTHONPATH"] = env.get("PYTHONPATH", "") + os.pathsep + obs["unsloth_tree"]["path"]
    env["UNSLOTH_COMPILE_LOCATION"] = str(work / f"compile_cache_{a.state}")
    cwd = work / f"cwd_{a.state}"
    cwd.mkdir(exist_ok = True)
    models = {"inkling2_mini_text": obs["setup"].get("fake_path"), "qwen3moe": QWEN_MOE}
    obs["runs"] = {}
    for rep in range(a.reps):
        for name, path in models.items():
            key = f"{name}#r{rep}"
            o = out_dir / f"cell_{a.state}_{name}_r{rep}.json"
            lg = out_dir / f"cell_{a.state}_{name}_r{rep}.log"
            t = time.time()
            rc = sh([a.python, str(HERE / "ik18_sft_cell.py"), "--model", str(path), "--out", str(o), "--steps",
                     str(a.steps), "--workdir", str(cwd)], lg, timeout = 2400, env = env, cwd = str(cwd))
            rec: dict = {"rc": rc, "wall_s": round(time.time() - t, 1)}
            if o.is_file():
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            else:
                rec["missing_output"] = True
            rec["log_tail"] = lg.read_text(encoding = "utf-8", errors = "replace")[-2500:]
            obs["runs"][key] = rec
            a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
