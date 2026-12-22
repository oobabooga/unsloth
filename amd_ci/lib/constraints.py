#!/usr/bin/env python3
"""Pin the torch family this interpreter has, so no later install can swap the ROCm wheels out.

A later `pip install lpips` / `datasets` / a PR's requirements resolves torch again, and PyPI's torch
(CUDA or CPU, no `+rocm` local version) satisfies a bare `torch>=2` just as well, so the ROCm build was
silently replaced and the GPU vanished. Run this right after torch is installed; it writes
`name==version` for torch, torchvision, torchaudio, triton, pytorch-triton-rocm and every rocm* /
rocm-sdk* distribution present, and (with --github-env) exports PIP_CONSTRAINT and UV_CONSTRAINT so
every later step's pip and uv honour it. A later install that needs another torch then FAILS with a
resolver error naming the pin, instead of succeeding on the wrong wheel.

Exit 1 when torch is not installed at all: that is also the "torch before the first probe" check.

  "$AMD_CI_PY" amd_ci/lib/constraints.py --out "$AMD_CI_WORK/constraints.txt" --github-env
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from importlib import metadata
from pathlib import Path

PINNED = {"torch", "torchvision", "torchaudio", "triton", "pytorch-triton-rocm"}
PINNED_PREFIXES = ("rocm",)


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pins() -> dict[str, str]:
    out: dict[str, str] = {}
    for dist in metadata.distributions():
        name = _norm(dist.metadata.get("Name") or "")
        if name and (name in PINNED or name.startswith(PINNED_PREFIXES)):
            out[name] = dist.version
    return dict(sorted(out.items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--github-env", action = "store_true", help = "append PIP_CONSTRAINT / UV_CONSTRAINT to $GITHUB_ENV")
    args = ap.parse_args()
    got = pins()
    if "torch" not in got:
        print(f"FATAL: torch is not installed in {sys.executable}; nothing to pin, and a probe that "
              f"needs torch would fail later with less to go on")
        return 1
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text("".join(f"{k}=={v}\n" for k, v in got.items()), encoding = "utf-8")
    print(f"pinned {len(got)} package(s) into {args.out}:")
    for k, v in got.items():
        print(f"  {k}=={v}")
    if args.github_env:
        env = os.environ.get("GITHUB_ENV")
        if not env:
            print("FATAL: --github-env outside a GitHub job (GITHUB_ENV unset)")
            return 1
        with open(env, "a", encoding = "utf-8") as fh:
            fh.write(f"PIP_CONSTRAINT={args.out}\nUV_CONSTRAINT={args.out}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
