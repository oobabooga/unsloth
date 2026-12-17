#!/usr/bin/env python3
"""Probe for unslothai/unsloth#23488: `import unsloth` on a Windows ROCm GPU whose kernel pack is missing.

Reproduces the mixed-arch install (wheel built for another card) on a single-GPU box: the device's
torch/.kpack/torch_<arch>.kpack is renamed to a pack for another arch, so libtorch_hip has no kernels
for the device while the pack directory still names one concrete arch. Restored in a finally.
Each child imports this state's checkout (PYTHONPATH from differential.py)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

KERNEL = "import torch; x = torch.ones(1024, device='cuda') * 2; print('KERNEL_OK', float(x.sum().item()), flush=True)"
CHILD = (
    "import sys, torch;"
    "p = torch.cuda.get_device_properties(0);"
    "print('ARCH', getattr(p, 'gcnArchName', ''), flush=True);"
    "print('ARCHLIST', ','.join(torch.cuda.get_arch_list()), flush=True);"
    "import unsloth;"
    "print('IMPORT_OK', unsloth.__file__, flush=True)"
)
DECOY = "gfx1100"


def run_child(cwd: Path, code: str = CHILD) -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd = cwd, env = env,
                           capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = 900)
        out = r.stdout + "\n" + r.stderr
        return {"rc": r.returncode, "import_ok": "IMPORT_OK" in r.stdout, "kernel_ok": "KERNEL_OK" in r.stdout,
                "warned": "cannot run this PyTorch build" in out,
                "warning": next((l for l in out.splitlines() if "cannot run this PyTorch build" in l), None),
                "arch": next((l.split()[1] for l in r.stdout.splitlines()
                              if l.startswith("ARCH ") and len(l.split()) > 1), None),
                "arch_list": next((l[9:] for l in r.stdout.splitlines() if l.startswith("ARCHLIST ")), None),
                "tail": out[-1500:]}
    except subprocess.TimeoutExpired as e:
        return {"rc": None, "error": f"timeout: {e}"[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()

    obs: dict = {"state": args.state, "platform": sys.platform, "python": sys.executable}
    spec = importlib.util.find_spec("torch")
    pack_dir = Path(spec.origin).parent / ".kpack" if spec and spec.origin else None
    obs["pack_dir"] = str(pack_dir)
    obs["packs_before"] = sorted(p.name for p in pack_dir.iterdir()) if pack_dir and pack_dir.is_dir() else None
    obs["control"] = run_child(args.checkout)
    arch = (obs["control"].get("arch") or "").split(":")[0].strip().lower()
    obs["device_arch"] = arch
    src = pack_dir / f"torch_{arch}.kpack" if pack_dir and arch else None
    obs["variants"] = {}
    if src is None or not src.is_file() or arch == DECOY or (pack_dir / f"torch_{DECOY}.kpack").exists():
        obs["simulated"] = False
    else:
        obs["simulated"] = True
        aside = pack_dir.parent / f"_aside_{src.name}"
        decoy = pack_dir / f"torch_{DECOY}.kpack"
        # rename: the device's pack under another arch's name; empty_decoy: pack gone, empty other-arch file.
        for variant in ("rename", "empty_decoy"):
            v: dict = {}
            try:
                if variant == "rename":
                    os.replace(src, decoy)
                else:
                    os.replace(src, aside)
                    decoy.write_bytes(b"")
                v["packs_during"] = sorted(p.name for p in pack_dir.iterdir())
                v["kernel"] = run_child(args.checkout, KERNEL)
                v["sim"] = run_child(args.checkout)
            finally:
                if variant == "rename":
                    if decoy.exists():
                        os.replace(decoy, src)
                else:
                    if decoy.exists():
                        decoy.unlink()
                    if aside.exists():
                        os.replace(aside, src)
            v["restored"] = src.is_file() and not decoy.exists() and not aside.exists()
            obs["variants"][variant] = v
        obs["restored"] = all(v["restored"] for v in obs["variants"].values())
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
