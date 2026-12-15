#!/usr/bin/env python3
"""Probe: do the published unslothai/audio.cpp bundles for this OS run Kokoro TTS + Moonshine STT
on gfx1151, through Vulkan and on the CPU? Uses the checkout's scripts/unsloth/validate_bundle.py.

Observes only; criteria/audiocpp_bundle_runs.py judges. Writes JSON to --out.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tag", default="v0.9.6-unsloth.1")
    a = ap.parse_args()
    validator = a.checkout / "scripts" / "unsloth" / "validate_bundle.py"
    obs: dict = {"tag": a.tag, "validator": str(validator), "runs": {}}
    work = Path(tempfile.gettempdir()) / "acpp-amd"
    for backend, only in (("vulkan", r"x64-vulkan\."), ("cpu", r"x64-cpu\.")):
        res = Path(tempfile.mkdtemp()) / "r.json"
        r = subprocess.run([sys.executable, str(HERE / "xplat_smoke.py"), "--tag", a.tag, "--backend", backend,
                            "--only", only, "--validator", str(validator), "--work", str(work),
                            "--out", str(res), "--timeout", "1200"],
                           capture_output=True, text=True, errors="replace", timeout=3600)
        try:
            data = json.loads(res.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"results": []}
        obs["runs"][backend] = {"rc": r.returncode, "results": data.get("results", []),
                                "platform": data.get("platform"), "tail": (r.stdout + r.stderr)[-4000:]}
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
