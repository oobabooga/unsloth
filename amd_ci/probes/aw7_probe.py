#!/usr/bin/env python3
"""AW3 G773: training-path merges 2026-12-05 20:45 -> 2026-12-06 08:30 UTC on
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
from train5_probe import build_env, pytest_one, sh, state_env, tail  # noqa: E402

MODEL = "unsloth/Qwen3-0.6B"
CENSUS = {"offload_lines": r"offload_layers|[Bb]lock [Ss]wap", "moe_lines": r"(?i)(grouped|moe backend|triton moe)", "block_compile_failed": r"block compile failed", "not_block_compiled": r"is not block compiled",
          "recompiles": r"Recompiling function", "graph_breaks": r"Graph break", "fallback": r"[Ff]alling back",
          "warnings": r"Warning", "tracebacks": r"Traceback \(most recent call last\)"}


def git(cwd, *a):
    p = subprocess.run(["git", *a], cwd = cwd, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


def worktree(work: Path, name: str, url: str, sha: str, root: Path, pr_ref: str = "") -> str:
    src = work / f"aw3_src_{name}"
    if not src.exists():
        rc = subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "--filter=blob:none", url, str(src)]).returncode
        if rc != 0:
            raise RuntimeError(f"clone {url} failed")
    wt = root / "_w" / f"{name[0]}{sha[:8]}"
    if not wt.exists():
        rc, _, _ = git(src, "fetch", "-q", "origin", sha)
        if rc != 0 and pr_ref:
            git(src, "fetch", "-q", "origin", pr_ref)
        rc, _, err = git(src, "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "worktree", "add", "-q", "--detach", str(wt), sha)
        if rc != 0:
            raise RuntimeError(f"worktree {sha}: {err[-400:]}")
    return str(wt)


def census(log: Path) -> dict:
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    out = {k: len(re.findall(v, text)) for k, v in CENSUS.items()}
    out["offload_text"] = [ln.strip()[:300] for ln in text.splitlines() if re.search(CENSUS["offload_lines"], ln)][:12]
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
    ap.add_argument("--cells", default = "sft16,qlora,dora,full_adamw8bit,full_adamw4bit,full_muon,moe,gen4")
    ap.add_argument("--aa", default = "sft16,qlora,dora,full_adamw8bit,full_adamw4bit,full_muon,moe,gen4")
    ap.add_argument("--pyt-tests", default = "", help = "u:tests/a.py,z:tests/b.py (pytest cell, per arm checkout)")
    ap.add_argument("--cell-timeout", type = int, default = 2400)
    ap.add_argument("--g927-cells", default = "", help = "G927 feature cells for the g927 cell (comma list)")
    ap.add_argument("--g927-timeout", type = int, default = 2400)
    ap.add_argument("--dec-batches", default = "1,16,64")
    ap.add_argument("--qlora-steps", type = int, default = 20)
    ap.add_argument("--arm-pyt", action = "append", default = [], help = "name=u:tests/a.py+z:tests/b.py (per-arm pytest list)")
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
            arms.append((name, parts[1], parts[2], parts[3] if len(parts) > 3 else ""))
    obs["arm_specs"] = list(args.arm)
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error"):
        return 0
    py = obs["env"]["python"]
    hf_root = Path(os.environ.get("AMD_CI_WORK") or work.parent.parent)
    hf = {"HF_HOME": str(hf_root / "aw3_hf_home"), "HF_HUB_DISABLE_XET": "1"}
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    dl_log = work / "aw3_download.log"
    if not (hf_root / "aw3_download.ok").exists():
        code = f"from huggingface_hub import snapshot_download as s\nprint(s({MODEL!r}))\n"
        rc = sh([py, "-c", code], dl_log, timeout = 1800, env = state_env([], hf))
        obs["download_rc"] = rc
        if rc == 0:
            (hf_root / "aw3_download.ok").write_text("ok", encoding = "utf-8")
    else:
        obs["download_rc"] = 0
    obs["download_tail"] = tail(dl_log, 600)
    dump()
    for name, u_sha, z_sha, pr_ref in arms:
        a: dict = {"unsloth_sha": u_sha, "zoo_sha": z_sha, "cells": {}}
        obs["arms"][name] = a
        try:
            uck = worktree(work, "unsloth", "https://github.com/unslothai/unsloth", u_sha, Path(args.checkout))
            zck = worktree(work, "zoo", "https://github.com/unslothai/unsloth-zoo", z_sha, Path(args.checkout), pr_ref)
        except Exception as e:  # noqa: BLE001
            a["error"] = repr(e)[:800]
            dump()
            continue
        a["unsloth_git_head"] = git(uck, "rev-parse", "HEAD")[1]
        a["zoo_git_head"] = git(zck, "rev-parse", "HEAD")[1]
        a["paths"] = {"unsloth": uck, "zoo": zck}
        paths = [uck, zck]
        cdir_root = work / f"aw7_{args.state}_{name}"
        cdir_root.mkdir(parents = True, exist_ok = True)
        per = dict(x.split("=", 1) for x in args.arm_cells)
        wanted = [c for c in re.split("[,/]", per.get(name, args.cells)) if c and c != "none"]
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
            base_cmd = [py, "-u", str(HERE / "aw3_cell.py"), "--out", str(o)]
            if c == "pyt":
                rec = {"stage": "done", "tests": {}}
                apyt = dict(x.split("=", 1) for x in args.arm_pyt)
                specs = apyt[name].split("+") if name in apyt else args.pyt_tests.split(",")
                for spec in [x for x in specs if x]:
                    repo, t = spec.split(":", 1)
                    ck = uck if repo == "u" else zck
                    if not (Path(ck) / t).is_file():
                        rec["tests"][spec] = {"absent": True}
                        continue
                    ttag = "".join(ch if ch.isalnum() else "_" for ch in spec)[-60:]
                    rec["tests"][spec] = pytest_one(py, ck, t, paths, cdir, ttag, args.cell_timeout)
                    dump()
                a["cells"][tag] = rec
                dump()
                continue
            if c in ("sft16", "qlora", "dora"):
                cmd = base_cmd + ["--cell", c, "--steps", str(args.qlora_steps if c == "qlora" else 20), "--model", MODEL]
            elif c.startswith("moecold_"):
                # cold start: every cache (MoE autotune under ~, Triton, Inductor, compile) fresh inside this run dir
                home = cdir / "home"
                (home / ".cache").mkdir(parents = True, exist_ok = True)
                extra.update({"HOME": str(home), "USERPROFILE": str(home), "TRITON_CACHE_DIR": str(cdir / "triton_cache"),
                              "TORCHINDUCTOR_CACHE_DIR": str(cdir / "inductor_cache"), "UNSLOTH_ENABLE_LOGGING": "1"})
                shape = c.split("_", 1)[1]
                cmd = base_cmd + ["--cell", "moecold", "--shape", shape, "--steps", "12" if shape == "tiny" else "8", "--model", MODEL]
            elif c in ("moec", "moenc"):
                # AW11: tiny Qwen3-MoE LoRA with torch.compile on (moec) / off (moenc: Dynamo + Unsloth compile disabled)
                extra.update({"TORCH_LOGS": "graph_breaks,recompiles", "UNSLOTH_ENABLE_LOGGING": "1"})
                if c == "moenc":
                    extra.update({"TORCHDYNAMO_DISABLE": "1", "UNSLOTH_COMPILE_DISABLE": "1"})
                cmd = base_cmd + ["--cell", "moe", "--steps", "12", "--model", MODEL]
            elif c.startswith("g9_"):
                # AW12 G917 / G918 diagnostics (g9_diag.py); a trailing _rN is a repeat
                nm = re.sub(r"_r\d+$", "", c[3:])
                g9 = {"tiny_hf_fp32": ["--case", "tiny_hf", "--dtype", "fp32"], "tiny_hf_half": ["--case", "tiny_hf"],
                      "tiny_gguf": ["--case", "tiny_gguf"], "tiny_gguf_train": ["--case", "tiny_gguf_train"],
                      "q3_gguf": ["--case", "q3_gguf", "--new", "32"], "q3_hf_half": ["--case", "q3_hf", "--new", "32"],
                      "q3_hf_fp32": ["--case", "q3_hf", "--new", "32", "--dtype", "fp32"],
                      "q35_gguf": ["--case", "q35_gguf", "--new", "32"], "q35_hf_half": ["--case", "q35_hf", "--new", "32"]}
                if nm.startswith("moe_"):
                    _, var, seq = nm.split("_")
                    dargs = ["--case", "moe", "--variant", var, "--seq", seq]
                    extra.update({"TORCH_LOGS": "graph_breaks,recompiles"})
                    if var == "nocompile":
                        extra.update({"TORCHDYNAMO_DISABLE": "1", "UNSLOTH_COMPILE_DISABLE": "1"})
                else:
                    dargs = g9[nm]
                cmd = [py, "-u", str(HERE / "g9_diag.py"), "--out", str(o), "--checkout", uck, "--workdir", str(cdir), *dargs]
            elif c == "g927":
                cmd = [py, "-u", str(HERE / "g927_run.py"), "--cells", args.g927_cells, "--out", str(o),
                       "--workdir", str(cdir / "w"), "--python", py, "--cell-timeout", str(args.g927_timeout)]
            elif c == "moe":
                cmd = base_cmd + ["--cell", "moe", "--steps", "12", "--model", MODEL]
            elif c == "ggufauto":
                extra["UNSLOTH_ENABLE_LOGGING"] = "1"
                cmd = base_cmd + ["--cell", "q4x", "--steps", "6", "--checkout", uck, "--workdir", str(cdir), "--offload", "auto", "--gen-check"]
            elif c == "dec":
                cmd = [py, "-u", str(HERE / "g884_cell.py"), "--out", str(o), "--phases", "e2e", "--batches", args.dec_batches,
                       "--limits", "ship,shipb", "--gen-reps", "3", "--new-tokens", "64"]
            elif c == "q4x":
                extra["TORCH_LOGS"] = "recompiles,graph_breaks"
                cmd = base_cmd + ["--cell", "q4x", "--steps", "6", "--checkout", uck, "--workdir", str(cdir)]
            elif c.startswith("full_"):
                cmd = base_cmd + ["--cell", "full", "--steps", "10", "--model", MODEL,
                                  "--optim", {"full_adamw8bit": "adamw_8bit", "full_adamw4bit": "adamw_4bit_unsloth", "full_muon": "muon", "full_adamw": "adamw_torch"}[c]]
            elif c in ("srdiag", "srfull"):
                cmd = base_cmd + ["--cell", c, "--model", MODEL]
            else:
                cmd = base_cmd + ["--cell", "gen4", "--model", MODEL]
            a["cells"][tag] = run_json(cmd, log, o, state_env(paths, extra), str(cdir), args.cell_timeout)
            dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
