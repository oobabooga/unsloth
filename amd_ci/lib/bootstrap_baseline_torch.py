#!/usr/bin/env python3
"""Install torch into a FRESH baseline interpreter (run with that interpreter), from one index only.

A separate helper, not inline pip lines: the job's Studio venv already has its pinned ROCm torch, and an
inline `pip install` later in the same job reads (to lint E110) as re-resolving that torch. This one
targets only the interpreter running it, which has no torch yet.

  "$P" amd_ci/lib/bootstrap_baseline_torch.py default|rock TORCH_VERSION VISION_VERSION
"""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("default", "rock"):
        print("usage: bootstrap_baseline_torch.py default|rock TORCH_VERSION VISION_VERSION", file = sys.stderr)
        return 2
    arm, tv, vv = sys.argv[1:]
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run([*pip, "-q", "--upgrade", "pip"], check = False)
    if arm == "default":
        env = {**os.environ, "PIP_CONFIG_FILE": os.devnull}
        cmd = [*pip, "--index-url", "https://download.pytorch.org/whl/rocm7.2", "torch", "torchvision", "torchaudio"]
    else:
        env = None
        cmd = [*pip, "--index-url", "https://repo.amd.com/rocm/whl/gfx1151/", f"torch=={tv}", f"torchvision=={vv}",
               "torchaudio"]
    return subprocess.run(cmd, env = env).returncode


if __name__ == "__main__":
    sys.exit(main())
