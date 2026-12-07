#!/usr/bin/env python3
"""AW9 G884 (diagnostic): bitsandbytes fused 4-bit GEMM vs Unsloth dequantize + GEMM on gfx1151.
Builds one venv (ROCm torch for gfx1151 + the Unsloth stack), then per bitsandbytes variant in --bnb (the
continuous-release wheel Studio installs on ROCm, then PyPI), runs g884_cell.py against this state's unsloth checkout
and a zoo worktree at --zoo-sha. --head-only skips the base state."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, pip_cmd, sh, state_env, tail  # noqa: E402
from aw7_probe import git, worktree  # noqa: E402

PREVIEW = ("https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/continuous-release_main/"
           "bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_x86_64.whl")
VARIANTS = {"preview": [PREVIEW], "pypi": ["bitsandbytes>=0.50.0,<1"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", required = True)
    ap.add_argument("--torch-spec", required = True)
    ap.add_argument("--torch-index", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--bnb", default = "preview:micro,e2e;pypi:micro")
    ap.add_argument("--head-only", action = "store_true")
    ap.add_argument("--cell-args", default = "")
    args = ap.parse_args()
    args.out = args.out.resolve()
    work = args.out.parent
    import os
    scratch = Path(os.environ.get("AMD_CI_WORK") or work.parent) / "g884_scratch"
    scratch.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "runs": {}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    if args.head_only and args.state != "head":
        obs["_skipped"] = ["everything: the measurement runs inside the head state only"]
        dump()
        return 0
    try:
        zck = worktree(scratch, "zoo", "https://github.com/unslothai/unsloth-zoo", args.zoo_sha, Path(args.checkout))
    except Exception as e:  # noqa: BLE001
        obs["error"] = repr(e)[:800]
        dump()
        return 0
    uck = str(Path(args.checkout).resolve())
    obs["paths"] = {"unsloth": uck, "zoo": zck}
    obs["unsloth_git_head"] = git(uck, "rev-parse", "HEAD")[1]
    obs["zoo_git_head"] = git(zck, "rev-parse", "HEAD")[1]
    venv = Path(args.venv)
    bd = work / f"build_{args.state}"
    bd.mkdir(parents = True, exist_ok = True)
    ns = types.SimpleNamespace(use_current = False, venv = venv, torch_spec = args.torch_spec, torch_index = args.torch_index,
                               transformers = "5.26.0", trl = "1.19.0", peft = "0.22.0", extra_pip = [])
    obs["build"] = build_env(ns, bd)
    dump()
    py = str(venv / "bin" / "python")
    if not Path(py).is_file():
        obs["error"] = "venv build failed"
        dump()
        return 0
    for item in [x for x in args.bnb.split(";") if x]:
        name, phases = item.split(":", 1)
        r: dict = {"phases": phases}
        obs["runs"][name] = r
        d = work / f"g884_{args.state}_{name}"
        d.mkdir(parents = True, exist_ok = True)
        log = d / "install.log"
        r["install_rc"] = sh(pip_cmd(py) + ["--force-reinstall", "--no-deps", *VARIANTS[name]], log, timeout = 1500)
        r["install_tail"] = tail(log, 800)
        dump()
        o, clog = d / "cell.json", d / "cell.log"
        env = state_env([uck, zck], {"TRITON_CACHE_DIR": str(scratch / f"triton_{args.state}"),
                                     "TORCHINDUCTOR_CACHE_DIR": str(scratch / f"inductor_{args.state}"),
                                     "UNSLOTH_COMPILE_LOCATION": str(scratch / f"ucc_{args.state}_{name}"),
                                     "HF_HOME": str(scratch / "hf_home"), "HF_HUB_DISABLE_XET": "1"})
        r["rc"] = sh([py, "-u", str(HERE / "g884_cell.py"), "--out", str(o), "--phases", phases, *args.cell_args.split()],
                     clog, timeout = 5400, env = env, cwd = str(d))
        if o.is_file():
            try:
                r["cell"] = json.loads(o.read_text(encoding = "utf-8"))
            except Exception as e:  # noqa: BLE001
                r["parse_error"] = repr(e)
        r["log_tail"] = tail(clog, 3000)
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
