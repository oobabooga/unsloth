#!/usr/bin/env python3
"""AW1: 2026-12-05 merges (Qwen4 block compile, GGUF int8, decode gates, Muon / optimizers, zoo #3342 / #3343) on
gfx1151 Windows. Observes only; JSON via --out.

Arms are pinned (unsloth SHA, unsloth-zoo SHA) pairs checked out by this probe as worktrees:
  state base -> arm base (unsloth + zoo main at 2026-12-04 18:00 UTC); cells in --aa run twice (A/A)
  state head -> arm head (unsloth main + zoo main at scaffold time)
Cells (one process each): sft16, q4x (block-compile census from its log), full_adamw8bit, full_muon, gen4.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, sh, state_env, tail  # noqa: E402

MODEL = "unsloth/Qwen3-0.6B"
CENSUS = {"block_compile_failed": r"block compile failed", "not_block_compiled": r"is not block compiled",
          "recompiles": r"Recompiling function", "graph_breaks": r"Graph break", "fallback": r"[Ff]alling back",
          "warnings": r"Warning", "tracebacks": r"Traceback \(most recent call last\)"}


def git(cwd, *a):
    p = subprocess.run(["git", *a], cwd = cwd, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


def worktree(work: Path, name: str, url: str, sha: str) -> str:
    src = work / f"aw1_src_{name}"
    if not src.exists():
        rc = subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", "--filter=blob:none", url, str(src)]).returncode
        if rc != 0:
            raise RuntimeError(f"clone {url} failed")
    wt = work / f"aw1_wt_{name}_{sha[:12]}"
    if not wt.exists():
        git(src, "fetch", "-q", "origin", sha)
        rc, _, err = git(src, "-c", "core.autocrlf=false", "worktree", "add", "-q", "--detach", str(wt), sha)
        if rc != 0:
            raise RuntimeError(f"worktree {sha}: {err[-400:]}")
    return str(wt)


def census(log: Path) -> dict:
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    out = {k: len(re.findall(v, text)) for k, v in CENSUS.items()}
    out["block_compile_failed_lines"] = [ln[:300] for ln in text.splitlines() if "block compile failed" in ln][:8]
    out["fallback_lines"] = sorted({ln.strip()[:200] for ln in text.splitlines()
                                    if re.search(CENSUS["fallback"], ln)})[:10]
    return out


def run_json(cmd, log: Path, out: Path, env, cwd, timeout):
    rc = sh(cmd, log, timeout = timeout, env = env, cwd = cwd)
    rec: dict = {"rc": rc}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["parse_error"] = repr(e)
    else:
        rec["missing_output"] = True
    rec["census"] = census(log)
    rec["log_tail"] = tail(log, 3000)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--use-current", action = "store_true")
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--transformers", default = "5.26.0")
    ap.add_argument("--trl", default = "1.19.0")
    ap.add_argument("--peft", default = "0.22.0")
    ap.add_argument("--extra-pip", nargs = "*", default = ["gguf>=0.19.0"])
    ap.add_argument("--arm", action = "append", default = [], help = "name=state:unsloth_sha:zoo_sha")
    ap.add_argument("--cells", default = "sft16,q4x,full_adamw8bit,full_muon,gen4")
    ap.add_argument("--aa", default = "sft16,q4x,full_adamw8bit,full_muon,gen4")
    ap.add_argument("--cell-timeout", type = int, default = 2400)
    ap.add_argument("--arm-cells", action = "append", default = [],
                    help = "name=c1,c2 (per-arm cell list; a cell may carry env as c+KEY=VAL+KEY2=VAL)")
    args = ap.parse_args()
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform, "arms": {}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    arms = []
    for spec in args.arm:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        if parts[0] == args.state:
            arms.append((name, parts[1], parts[2]))
    obs["arm_specs"] = list(args.arm)
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error"):
        return 0
    py = obs["env"]["python"]
    hf_root = Path(os.environ.get("AMD_CI_WORK") or work.parent.parent)
    hf = {"HF_HOME": str(hf_root / "aw1_hf_home"), "HF_HUB_DISABLE_XET": "1"}
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    dl_log = work / "aw1_download.log"
    if not (hf_root / "aw1_download.ok").exists():
        code = f"from huggingface_hub import snapshot_download as s\nprint(s({MODEL!r}))\n"
        rc = sh([py, "-c", code], dl_log, timeout = 1800, env = state_env([], hf))
        obs["download_rc"] = rc
        if rc == 0:
            (hf_root / "aw1_download.ok").write_text("ok", encoding = "utf-8")
    else:
        obs["download_rc"] = 0
    obs["download_tail"] = tail(dl_log, 600)
    dump()
    for name, u_sha, z_sha in arms:
        a: dict = {"unsloth_sha": u_sha, "zoo_sha": z_sha, "cells": {}}
        obs["arms"][name] = a
        try:
            uck = worktree(work, "unsloth", "https://github.com/unslothai/unsloth", u_sha)
            zck = worktree(work, "zoo", "https://github.com/unslothai/unsloth-zoo", z_sha)
        except Exception as e:  # noqa: BLE001
            a["error"] = repr(e)[:800]
            dump()
            continue
        a["unsloth_git_head"] = git(uck, "rev-parse", "HEAD")[1]
        a["zoo_git_head"] = git(zck, "rev-parse", "HEAD")[1]
        a["paths"] = {"unsloth": uck, "zoo": zck}
        paths = [uck, zck]
        cdir_root = work / f"aw1_{args.state}_{name}"
        cdir_root.mkdir(parents = True, exist_ok = True)
        per = dict(x.split("=", 1) for x in args.arm_cells)
        wanted = [c for c in re.split("[,/]", per.get(name, args.cells)) if c]
        aa = [x for x in re.split("[,/]", args.aa) if x]
        runs = [(c, c) for c in wanted]
        if name == "base":
            runs += [(c + "@aa", c) for c in wanted if c in aa]
        for tag, cspec in runs:
            c, *envs = cspec.split("+")
            cdir = cdir_root / ("run_" + "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in tag))
            cdir.mkdir(parents = True, exist_ok = True)
            o, log = cdir / "cell.json", cdir / "cell.log"
            extra = {**hf, "UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache"),
                     **dict(e.split("=", 1) for e in envs)}
            base_cmd = [py, "-u", str(HERE / "aw1_cell.py"), "--out", str(o)]
            if c == "sft16":
                cmd = base_cmd + ["--cell", "sft16", "--steps", "20", "--model", MODEL]
            elif c == "q4x":
                extra["TORCH_LOGS"] = "recompiles,graph_breaks"
                cmd = base_cmd + ["--cell", "q4x", "--steps", "6", "--checkout", uck, "--workdir", str(cdir)]
            elif c.startswith("full_"):
                cmd = base_cmd + ["--cell", "full", "--steps", extra.get("AW2_STEPS", "10"), "--model", MODEL,
                                  "--optim", {"full_adamw8bit": "adamw_8bit", "full_muon": "muon", "full_adamw": "adamw_torch",
                                              "full_adamw4bit": "adamw_4bit_unsloth"}[c]]
            elif c == "pytestsub":
                cmd = [py, "-m", "pytest", "-q", "-rA", "-o", "addopts=", "-p", "no:cacheprovider",
                       "tests/test_bf16_stochastic_rounding_subnormal.py"]
                rc = sh(cmd, log, timeout = 1500, env = state_env(paths, extra), cwd = uck)
                text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
                a["cells"][tag] = {"rc": rc, "pytest_lines": [ln[:300] for ln in text.splitlines()
                                   if ln.startswith(("PASSED", "FAILED", "ERROR", "SKIPPED")) or " passed" in ln or " failed" in ln][:40],
                                   "log_tail": tail(log, 3000)}
                dump()
                continue
            elif c in ("srdiag", "srfull", "sqrtprobe"):
                cmd = base_cmd + ["--cell", c, "--model", MODEL]
            else:
                cmd = base_cmd + ["--cell", "gen4", "--model", MODEL]
            cpaths = paths
            if extra.get("AW2_TRITON"):
                tdir = work / ("aw2_tri_" + re.sub(r"[^A-Za-z0-9]", "_", extra["AW2_TRITON"]))
                if not (tdir / ".ok").exists():
                    trc = sh([py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "--target",
                              str(tdir), extra["AW2_TRITON"]], work / (tdir.name + ".log"), timeout = 1200)
                    if trc == 0:
                        (tdir / ".ok").write_text("ok", encoding = "utf-8")
                    obs.setdefault("alt_triton_rc", {})[extra["AW2_TRITON"]] = trc
                cpaths = [str(tdir)] + paths
            a["cells"][tag] = run_json(cmd, log, o, state_env(cpaths, extra), str(cdir), args.cell_timeout)
            dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
