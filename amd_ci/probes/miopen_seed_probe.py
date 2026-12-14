#!/usr/bin/env python3
"""Probe for unslothai/unsloth#23480: is the shipped MIOpen user db in MIOPEN_USER_DB_PATH when the process's
first conv runs, and does MIOpen then open it? Each arm runs in a fresh child (MIOpen reads the path once).

Arms:
  pipe_first     install_for_pipe before the first conv (the Wan-first order; positive control, both trees)
  h3_conv_first  H3-Image's _rocm_miopen_immediate, one conv, then install_for_pipe (the PR's defect order)
  warm_release   torch_warmup._warm_hardware, an earlier pipe installed and released, then the first conv

The conv replays a shipped ufdb record exactly (48->256, 3x3, pad 1, fp16, 1x48x44x80), so MIOpen looks that
key up in the user find-db; MIOPEN_LOG_LEVEL=7 lines naming the seeded db directory are counted."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_CHILD = r'''
import json, os, sys, time
backend, arm, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, backend)
res = {"arm": arm}
try:
    import torch
    res["torch"] = torch.__version__
    res["hip"] = getattr(torch.version, "hip", None)
    from core.inference import diffusion_rocm_miopen_db as md
    res["module_file"] = md.__file__
    ok, why = md.eligible("cuda")
    res["eligible"] = [bool(ok), str(why)]
    if ok:
        res["stack"] = md.current_stack(why)
        src = md.shipped_db(res["stack"])
        res["shipped_db"] = src.name if src else None

    class Pipe:
        pass

    def conv():
        x = torch.randn(1, 48, 44, 80, device="cuda", dtype=torch.float16)
        w = torch.randn(256, 48, 3, 3, device="cuda", dtype=torch.float16)
        y = torch.nn.functional.conv2d(x, w, padding=1)
        torch.cuda.synchronize()
        return float(y.float().abs().mean())

    if arm == "pipe_first":
        keep = Pipe()  # a temporary pipe is collected at once and its finalizer drops the claim
        res["install"] = md.install_for_pipe(keep, "cuda", None)
    elif arm == "h3_conv_first":
        from core.inference import diffusion_minimax_h3_image_speed as h3
        res["h3_hook"] = h3._rocm_miopen_immediate("cuda", None)
    elif arm == "warm_release":
        from utils import torch_warmup
        torch_warmup._warm_hardware(None)
        p = Pipe()
        res["install_earlier"] = md.install_for_pipe(p, "cuda", None)
        md.release(p)
    res["env_at_first_conv"] = os.environ.get(md.USER_DB_ENV)
    res["immediate"] = bool(getattr(getattr(torch.backends, "miopen", None), "immediate", False))
    sys.stderr.write("\n@@FIRST_CONV_START@@\n"); sys.stderr.flush()
    res["conv_mean"] = conv()
    sys.stderr.write("\n@@FIRST_CONV_END@@\n"); sys.stderr.flush()
    if arm == "h3_conv_first":
        late = Pipe()
        res["install_late"] = md.install_for_pipe(late, "cuda", None)
        res["env_after_late_install"] = os.environ.get(md.USER_DB_ENV)
        res["conv_mean_2"] = conv()
except BaseException as exc:
    import traceback
    res["error"] = repr(exc)
    res["traceback"] = traceback.format_exc()[-3000:]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(res, f)
'''


def _run(python: str, backend: Path, arm: str, tmp: Path) -> dict:
    out = tmp / f"{arm}.json"
    child = tmp / "child.py"
    child.write_text(_CHILD, encoding = "utf-8")
    env = dict(os.environ)
    for k in ("MIOPEN_USER_DB_PATH", "MIOPEN_FIND_MODE", "MIOPEN_FIND_ENFORCE", "UNSLOTH_DIFFUSION_ROCM_MIOPEN_DB"):
        env.pop(k, None)
    env["MIOPEN_LOG_LEVEL"] = "7"
    env["UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR"] = str(tmp / f"cache_{arm}")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(backend), env.get("PYTHONPATH", "")) if p)
    try:
        p = subprocess.run([python, str(child), str(backend), arm, str(out)], env = env, cwd = str(tmp),
                           capture_output = True, text = True, errors = "replace", timeout = 900)
        rc, err = p.returncode, (p.stderr or "") + (p.stdout or "")
    except subprocess.TimeoutExpired as exc:
        rc, err = "timeout", str(exc.stderr or "")
    try:
        res = json.loads(out.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        res = {"arm": arm, "error": f"no result (rc={rc})"}
    res["rc"] = rc
    first = err.split("@@FIRST_CONV_START@@", 1)[-1].split("@@FIRST_CONV_END@@", 1)[0] if "@@FIRST_CONV_START@@" in err else ""
    db = res.get("shipped_db") or "gfx1151_torch2.11.0_hip714_win_wan22ti2v5b"
    lines = err.splitlines()
    res["log_lines"] = len(lines)
    res["log_mentions_db"] = sum(1 for ln in lines if db in ln)
    res["first_conv_log_mentions_db"] = sum(1 for ln in first.splitlines() if db in ln)
    res["log_db_samples"] = [ln[-300:] for ln in lines if db in ln][:4]
    res["log_ufdb_samples"] = [ln[-300:] for ln in lines if "ufdb" in ln.lower()][:4]
    res["log_tail"] = lines[-15:] if res.get("error") else []
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    ap.add_argument("--repeats", type = int, default = 2)
    args = ap.parse_args()
    backend = (args.checkout / args.subdir).resolve()
    arms = {}
    with tempfile.TemporaryDirectory(dir = os.environ.get("RUNNER_TEMP")) as d:
        for arm in ("pipe_first", "h3_conv_first", "warm_release"):
            arms[arm] = []
            for i in range(args.repeats):
                tmp = Path(d) / f"{arm}_{i}"
                tmp.mkdir()
                arms[arm].append(_run(sys.executable, backend, arm, tmp))
    args.out.write_text(json.dumps({"state": args.state, "backend": str(backend), "arms": arms}, indent = 1),
                        encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
