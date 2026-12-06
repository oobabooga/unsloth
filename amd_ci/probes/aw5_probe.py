#!/usr/bin/env python3
"""AW5 G811: Studio training worker on gfx1151 Windows, Windows ROCm blanket TORCHDYNAMO_DISABLE on (current main)
vs off (TORCHDYNAMO_DISABLE=0, which the worker leaves in place). Observes only; JSON via --out.

Both states run the same pinned unsloth / unsloth-zoo main SHAs (worktrees inside the state checkout); each state
runs one eager cell and one dynamo cell, so the four runs interleave eager, dynamo, eager, dynamo on one box
(base state = repeat 1, head state = repeat 2: the A/A pairs). Each cell has fresh Inductor / Triton / Unsloth
compile caches (cold, like a first Studio run).
Env (once per box): the probe's interpreter (ROCm torch installed by the workflow), transformers / trl / peft at
unsloth's pins, triton-windows at Studio's ROCm torch 2.11 pairing, Studio's requirements/studio.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import PYPI, STACK, pip_cmd, sh, state_env, tail  # noqa: E402

MODEL = "unsloth/Qwen3-0.6B"


def git(cwd, *a):
    p = subprocess.run(["git", *a], cwd = cwd, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


def worktree(work: Path, name: str, url: str, sha: str, root: Path) -> str:
    src = work / f"aw5_src_{name}"
    if not src.exists():
        rc = subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", "-c", "core.longpaths=true",
                             "--filter=blob:none", url, str(src)]).returncode
        if rc != 0:
            raise RuntimeError(f"clone {url} failed")
    wt = root / "_w" / name[0]
    if not wt.exists():
        git(src, "fetch", "-q", "origin", sha)
        rc, _, err = git(src, "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "worktree", "add", "-q",
                         "--detach", str(wt), sha)
        if rc != 0:
            raise RuntimeError(f"worktree {sha}: {err[-400:]}")
    return str(wt)


def build_env(work: Path, uck: str, a) -> dict:
    log = work / "aw5_env_build.log"
    py = sys.executable
    marker = Path(py).resolve().parent.parent / ".aw5_ready"
    info: dict = {"python": py}
    if marker.is_file():
        info["reused"] = True
    else:
        reqs = Path(uck) / "studio" / "backend" / "requirements" / "studio.txt"
        # datasets / huggingface-hub pins conflict with trl's floor; the core stack above keeps its own.
        keep = [ln for ln in reqs.read_text(encoding = "utf-8").splitlines()
                if not ln.strip().lower().startswith(("datasets", "huggingface-hub", "huggingface_hub"))]
        freqs = work / "aw5_studio_reqs.txt"
        freqs.write_text("\n".join(keep) + "\n", encoding = "utf-8")
        steps = [
            ("stack", pip_cmd(py) + ["--extra-index-url", PYPI, f"transformers=={a.transformers}", f"trl=={a.trl}",
                                     f"peft=={a.peft}", *STACK, a.triton]),
            ("studio_reqs", pip_cmd(py) + ["--extra-index-url", PYPI, "-r", str(freqs),
                                           f"transformers=={a.transformers}", f"trl=={a.trl}", f"peft=={a.peft}", a.triton]),
            ("unsloth_meta", pip_cmd(py) + ["--extra-index-url", PYPI, "--no-deps", "unsloth", "unsloth_zoo"]),
        ]
        info["steps"] = {}
        for name, cmd in steps:
            rc = sh(cmd, log, timeout = 3000)
            info["steps"][name] = rc
            if rc != 0:
                info["error"] = f"step {name} rc={rc}"
                info["log_tail"] = tail(log)
                return info
        if info["steps"].get("studio_reqs") != 0:
            info["studio_reqs_tail"] = tail(log, 2500)
        marker.write_text("ok", encoding = "utf-8")
    code = ("import json, torch, importlib.metadata as m\n"
            "ok = torch.cuda.is_available(); p = torch.cuda.get_device_properties(0) if ok else None\n"
            "d = {'torch': torch.__version__, 'hip': torch.version.hip, 'cuda_available': ok,\n"
            "     'arch': getattr(p, 'gcnArchName', None) if p else None, 'device': p.name if p else None}\n"
            "for k in ('transformers', 'trl', 'peft', 'bitsandbytes', 'triton', 'triton-windows', 'torchvision',\n"
            "          'unsloth', 'unsloth_zoo', 'accelerate', 'datasets', 'fastapi', 'huggingface_hub'):\n"
            "    try: d[k] = m.version(k)\n"
            "    except Exception: d[k] = None\n"
            "print('AMDCI' + json.dumps(d))\n")
    p = subprocess.run([py, "-c", code], capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    info["env"] = json.loads(line[5:]) if line else {"error": (p.stderr or "")[-1500:]}
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--use-current", action = "store_true")
    ap.add_argument("--unsloth-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--transformers", default = "5.18.0")
    ap.add_argument("--trl", default = "1.19.0")
    ap.add_argument("--peft", default = "0.22.0")
    ap.add_argument("--triton", default = "triton-windows>=3.8,<3.9")
    ap.add_argument("--steps", type = int, default = 30)
    ap.add_argument("--cells", default = "eager,dynamo")
    ap.add_argument("--cell-timeout", type = int, default = 3000)
    args = ap.parse_args()
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform, "cells": {},
                 "unsloth_sha": args.unsloth_sha, "zoo_sha": args.zoo_sha}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    if args.state not in ("base", "head"):
        obs["_skipped"] = ["merge state: base and head carry the A/A pairs"]
        dump()
        return 0
    try:
        uck = worktree(work, "unsloth", "https://github.com/unslothai/unsloth", args.unsloth_sha, Path(args.checkout))
        zck = worktree(work, "zoo", "https://github.com/unslothai/unsloth-zoo", args.zoo_sha, Path(args.checkout))
    except Exception as e:  # noqa: BLE001
        obs["error"] = repr(e)[:800]
        dump()
        return 0
    obs["unsloth_git_head"] = git(uck, "rev-parse", "HEAD")[1]
    obs["zoo_git_head"] = git(zck, "rev-parse", "HEAD")[1]
    obs["paths"] = {"unsloth": uck, "zoo": zck}
    obs["env"] = build_env(work, uck, args)
    dump()
    if obs["env"].get("error"):
        return 0
    py = obs["env"]["python"]
    hf_root = Path(os.environ.get("AMD_CI_WORK") or work.parent.parent)
    hf = {"HF_HOME": str(hf_root / "aw5_hf_home"), "HF_HUB_DISABLE_XET": "1"}
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    dl_log = work / "aw5_download.log"
    snap_file = hf_root / "aw5_download.path"
    if not snap_file.exists():
        code = ("import sys\nfrom huggingface_hub import snapshot_download as s\n"
                f"p = s({MODEL!r})\nopen(sys.argv[1], 'w', encoding='utf-8').write(p)\n")
        tmp = hf_root / "aw5_download.tmp"
        rc = sh([py, "-c", code, str(tmp)], dl_log, timeout = 1800, env = state_env([], hf))
        obs["download_rc"] = rc
        if rc == 0 and tmp.is_file():
            tmp.replace(snap_file)
    else:
        obs["download_rc"] = 0
    obs["download_tail"] = tail(dl_log, 600)
    if not snap_file.exists():
        dump()
        return 0
    model_dir = snap_file.read_text(encoding = "utf-8").strip()
    obs["model_dir"] = model_dir
    dump()
    backend = str(Path(uck) / "studio" / "backend")
    for c in [x for x in args.cells.split(",") if x]:
        cdir = work / f"aw5_{args.state}_{c}"
        cdir.mkdir(parents = True, exist_ok = True)
        o, log = cdir / "cell.json", cdir / "cell.log"
        extra = {**hf, "HF_HUB_OFFLINE": "1", "UNSLOTH_IS_PRESENT": "1",
                 "UNSLOTH_STUDIO_HOME": str(cdir / "studio_home"),
                 "HF_DATASETS_CACHE": str(cdir / "hf_datasets"),
                 "UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache"),
                 "TORCHINDUCTOR_CACHE_DIR": str(cdir / "inductor_cache"),
                 "TRITON_CACHE_DIR": str(cdir / "triton_cache"),
                 "TORCH_LOGS": "recompiles,graph_breaks"}
        if c == "dynamo":
            extra["TORCHDYNAMO_DISABLE"] = "0"
        cmd = [py, "-u", str(HERE / "aw5_studio_cell.py"), "--out", str(o), "--model", model_dir,
               "--backend", backend, "--workdir", str(cdir / "wd"), "--steps", str(args.steps)]
        rc = sh(cmd, log, timeout = args.cell_timeout, env = state_env([uck, zck, backend], extra), cwd = str(cdir))
        rec: dict = {"rc": rc}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        else:
            rec["missing_output"] = True
        text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
        rec["log_census"] = {
            "dynamo_disabled_line": "torch.compile (dynamo) disabled" in text,
            "msvc_gate_disabled": "C toolchain has no CRT headers" in text or "Triton not found on Windows" in text,
            "triton_enabled_line": "Triton available" in text,
            "recompiles": text.count("Recompiling function"),
            "graph_breaks": text.count("Graph break"),
            "tracebacks": text.count("Traceback (most recent call last)"),
            "block_compile_failed": text.count("block compile failed"),
        }
        rec["log_tail"] = tail(log, 3000)
        obs["cells"][c] = rec
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
