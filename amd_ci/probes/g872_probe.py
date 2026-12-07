#!/usr/bin/env python3
"""AW8 G872 (diagnostic): triton_kernels MXFP4 matmul_ogs on gfx1151. Head state only (base recorded and skipped).
For each venv in --venvs (built by the earlier batch targets; torch 2.11 / Triton 3.6 and torch 2.15 / Triton 3.9), install
triton_kernels from the triton release branch matching the venv's Triton (no deps), then run g872_cell.py against
unsloth + zoo at --unsloth-sha / --zoo-sha (worktrees under the state checkout)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, pip_cmd, sh, state_env, tail  # noqa: E402
import types  # noqa: E402
from aw7_probe import git, worktree  # noqa: E402

TK_URL = "git+https://github.com/triton-lang/triton.git@{ref}#subdirectory=python/triton_kernels"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venvs", required = True, help = "comma list of venv dirs")
    ap.add_argument("--torch-specs", default = "", help = "semicolon list, one per venv: spec@index (builds a missing venv)")
    ap.add_argument("--unsloth-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    args = ap.parse_args()
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "runs": {}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    if args.state != "head":
        obs["_skipped"] = ["everything: the measurement runs inside the head state only"]
        dump()
        return 0
    try:
        uck = worktree(work, "unsloth", "https://github.com/unslothai/unsloth", args.unsloth_sha, Path(args.checkout))
        zck = worktree(work, "zoo", "https://github.com/unslothai/unsloth-zoo", args.zoo_sha, Path(args.checkout))
    except Exception as e:  # noqa: BLE001
        obs["error"] = repr(e)[:800]
        dump()
        return 0
    obs["paths"] = {"unsloth": uck, "zoo": zck}
    obs["unsloth_git_head"] = git(uck, "rev-parse", "HEAD")[1]
    obs["zoo_git_head"] = git(zck, "rev-parse", "HEAD")[1]
    dump()
    specs = [x for x in args.torch_specs.split(";") if x]
    for i, venv in enumerate([Path(v) for v in args.venvs.split(",") if v]):
        name = venv.name
        r: dict = {"venv": str(venv)}
        obs["runs"][name] = r
        py = str(venv / "bin" / "python")
        if i < len(specs) and not (venv / ".train5_ready").is_file():
            spec, index = specs[i].split("@", 1)
            bd = work / f"build_{name}"
            bd.mkdir(parents = True, exist_ok = True)
            ns = types.SimpleNamespace(use_current = False, venv = venv, torch_spec = spec, torch_index = index,
                                       transformers = "5.26.0", trl = "1.19.0", peft = "0.22.0", extra_pip = [])
            r["build"] = build_env(ns, bd)
            dump()
        if not Path(py).is_file():
            r["error"] = "venv absent (earlier target did not build it)"
            dump()
            continue
        d = work / f"g872_{name}"
        d.mkdir(parents = True, exist_ok = True)
        log = d / "install.log"
        p = subprocess.run([py, "-c", "import triton, importlib.util as u; print('AMDCI', triton.__version__, bool(u.find_spec('triton_kernels')))"],
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace")
        line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), "")
        parts = line.split()
        r["triton"] = parts[1] if len(parts) > 1 else (p.stderr or "")[-300:]
        r["triton_kernels_preinstalled"] = len(parts) > 2 and parts[2] == "True"
        if not r["triton_kernels_preinstalled"] and len(parts) > 1:
            mm = ".".join(parts[1].split(".")[:2])
            attempts = []
            for ref in (f"release/{mm}.x", f"v{mm}.0", "main"):
                rc = sh(pip_cmd(py) + ["--no-deps", TK_URL.format(ref = ref)], log, timeout = 1500)
                attempts.append((ref, rc))
                if rc == 0:
                    break
            r["install_attempts"] = attempts
            r["install_tail"] = tail(log, 1500)
        dump()
        o, clog = d / "cell.json", d / "cell.log"
        env = state_env([uck, zck], {"HF_HUB_OFFLINE": "1", "TRITON_CACHE_DIR": str(d / "triton_cache"),
                                     "TORCHINDUCTOR_CACHE_DIR": str(d / "inductor_cache"),
                                     "UNSLOTH_COMPILE_LOCATION": str(d / "unsloth_compiled_cache"),
                                     "UNSLOTH_ENABLE_LOGGING": "1"})
        r["rc"] = sh([py, "-u", str(HERE / "g872_cell.py"), "--out", str(o)], clog, timeout = 3600, env = env, cwd = str(d))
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
