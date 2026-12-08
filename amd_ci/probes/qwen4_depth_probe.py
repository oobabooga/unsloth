#!/usr/bin/env python3
"""Probe: the default MTP draft depth this checkout picks for a resident Qwen4 with the 12-07 head forced on."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    try:
        import torch
        obs["torch_gpu"] = bool(torch.cuda.is_available())
        obs["hip"] = getattr(torch.version, "hip", None)
        if obs["torch_gpu"]:
            p = torch.cuda.get_device_properties(0)
            obs["arch"] = getattr(p, "gcnArchName", None)
            obs["is_integrated"] = getattr(p, "is_integrated", None)
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    os.environ["UNSLOTH_QWEN4_MTP_NEW_HEAD"] = "on"
    try:
        sys.path.insert(0, str(args.checkout / "studio" / "backend"))
        import core.inference.llama_cpp as lc
        obs["module_file"] = lc.__file__
        backend = lc.LlamaCppBackend()
        names = ("unsloth/Qwen4-35B-A3B-GGUF",)
        has_gpu = lc.LlamaCppBackend._effective_gpu_count() > 0
        obs["has_gpu"] = has_gpu
        new_head = False
        if hasattr(backend, "_qwen4_new_mtp_head"):
            obs["family"] = backend._mtp_draft_gpu_backend()
            new_head = backend._qwen4_new_mtp_head(names, None)
            obs["depth"] = lc._mtp_default_draft_n_max(has_gpu, names, (), new_head = new_head)
        else:
            obs["depth"] = lc._mtp_default_draft_n_max(has_gpu, names, ())
        obs["new_head_applies"] = new_head
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
