#!/usr/bin/env python3
"""Hardware gate. Fails the run rather than skipping it.

A skip reads as "nothing to see here" in the UI, which is the wrong summary for
"the machine we were asked to test on was not the machine we got". Every gate
failure here is exit 1.

Usage:
  python gate.py --require rocm gpu --expect-arch gfx1151 --out $AMD_CI_WORK/out/host.json
  python gate.py --host-only --expect-arch gfx1151 --out $AMD_CI_WORK/out/host_pre.json

--host-only is the gate BEFORE any venv exists. `--no-torch --require rocm gpu` cannot pass there
(rocm and gpu are read out of torch, so without torch they are always False) and the template used to
swallow that failure with `|| echo`, so the step checked nothing. --host-only reads what the kernel
says instead: /dev/kfd present and every KFD GPU node's gfx_target_version (110501 = gfx1151) on Linux,
the video controller name on Windows.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from capability import archs_from_windows_video_controllers, detect, windows_video_controllers  # noqa: E402


def kfd_archs(root: Path = Path("/sys/class/kfd/kfd/topology/nodes")) -> list[str]:
    """gfx names of the KFD GPU nodes (CPU nodes report gfx_target_version 0)."""
    out = []
    for props in sorted(root.glob("*/properties")):
        try:
            text = props.read_text(encoding = "utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            k, _, v = line.partition(" ")
            if k == "gfx_target_version" and v.strip().isdigit() and int(v) > 0:
                n = int(v)
                out.append(f"gfx{n // 10000}{(n // 100) % 100:x}{n % 100:x}")
    return out


def host_only(expect_arch: str | None, out: Path | None) -> int:
    import json
    import platform
    info: dict = {"system": platform.system()}
    problems = []
    if info["system"] == "Windows":
        info["video_controllers"] = windows_video_controllers()
        info["archs"] = archs_from_windows_video_controllers(info["video_controllers"])
    else:
        info["kfd"] = os.path.exists("/dev/kfd")
        info["kfd_rw"] = os.access("/dev/kfd", os.R_OK | os.W_OK) if info["kfd"] else False
        info["archs"] = kfd_archs()
        if not info["kfd_rw"]:
            problems.append("/dev/kfd is missing or not read/write for this user: no ROCm device can open")
    if expect_arch and (not info["archs"] or any(expect_arch not in a for a in info["archs"])):
        problems.append(f"expected arch containing {expect_arch!r}, got {info['archs']}")
    info["problems"] = problems
    text = json.dumps(info, indent = 2)
    print(text)
    if out:
        out.parent.mkdir(parents = True, exist_ok = True)
        out.write_text(text, encoding = "utf-8")
    if problems:
        print("\nHOST GATE FAILED:\n" + "\n".join(f"  - {p}" for p in problems))
        return 1
    print("\nhost gate ok (torch not checked yet; the gate after install does that)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require", nargs = "*", default = [],
                    help = "capabilities that must be present, else exit 1")
    ap.add_argument("--expect-arch", default = None,
                    help = "substring every GPU arch must contain, e.g. gfx1151")
    ap.add_argument("--min-gpus", type = int, default = 0)
    ap.add_argument("--out", type = Path, default = None)
    ap.add_argument("--no-torch", action = "store_true")
    ap.add_argument("--host-only", action = "store_true",
                    help = "no torch: /dev/kfd + KFD gfx_target_version (Linux), video controller (Windows)")
    args = ap.parse_args()
    if args.host_only:
        if args.require or args.min_gpus or args.no_torch:
            print("--host-only checks /dev/kfd and the arch only; --require / --min-gpus / --no-torch are "
                  "torch-derived and belong to the gate after install", file = sys.stderr)
            return 2
        return host_only(args.expect_arch, args.out)

    p = detect(require_torch = not args.no_torch)
    print(p.to_json())
    if args.out:
        args.out.parent.mkdir(parents = True, exist_ok = True)
        args.out.write_text(p.to_json(), encoding = "utf-8")

    problems: list[str] = []
    for cap in args.require:
        if not p.capabilities.get(cap, False):
            problems.append(f"required capability missing: {cap}")
    if args.min_gpus and p.gpu_count < args.min_gpus:
        problems.append(f"need >= {args.min_gpus} GPUs, found {p.gpu_count}")
    if args.expect_arch:
        bad = [a for a in p.gpu_archs if args.expect_arch not in a]
        if bad or not p.gpu_archs:
            problems.append(f"expected arch containing {args.expect_arch!r}, got {p.gpu_archs}")

    if problems:
        print("\nGATE FAILED:")
        for x in problems:
            print(f"  - {x}")
        print("\nThis is a failure, not a skip: the run was asked for hardware it did not get, "
              "and a green skip would misreport that as nothing to see.")
        return 1

    print("\ngate ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
