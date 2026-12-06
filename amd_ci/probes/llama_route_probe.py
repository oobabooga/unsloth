#!/usr/bin/env python3
"""Probe: which llama.cpp prebuilt does THIS checkout's installer route this host to?"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


def _kfd_dump() -> list[dict]:
    root = Path("/sys/class/kfd/kfd/topology/nodes")
    out = []
    try:
        nodes = sorted(root.iterdir())
    except OSError as e:
        return [{"error": str(e)}]
    for node in nodes:
        rec = {"node": node.name}
        try:
            props = dict(l.split(None, 1) for l in (node / "properties").read_text(encoding="utf-8").splitlines() if len(l.split(None, 1)) == 2)
            rec["gfx_target_version"] = props.get("gfx_target_version")
            rec["banks"] = []
            for bank in sorted((node / "mem_banks").iterdir()):
                bp = dict(l.split(None, 1) for l in (bank / "properties").read_text(encoding="utf-8").splitlines() if len(l.split(None, 1)) == 2)
                rec["banks"].append({"heap_type": bp.get("heap_type"), "size_in_bytes": bp.get("size_in_bytes")})
        except OSError as e:
            rec["error"] = str(e)
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "kfd": _kfd_dump()}
    try:
        path = args.checkout / "studio" / "install_llama_prebuilt.py"
        spec = importlib.util.spec_from_file_location("ilp_under_test", path)
        ilp = importlib.util.module_from_spec(spec)
        sys.modules["ilp_under_test"] = ilp
        spec.loader.exec_module(ilp)
        obs["module_file"] = ilp.__file__
        host = ilp.detect_host()
        obs["host"] = {k: getattr(host, k, None) for k in ("is_linux", "has_rocm", "rocm_gfx_target", "rocm_gfx_targets", "has_physical_nvidia")}
        obs["icd_present"] = ilp._amd_vulkan_icd_present()
        routes = {}
        for backend in (None, "rocm", "vulkan"):
            r = ilp.route_backend_request(backend=backend, published_repo=ilp.DEFAULT_PUBLISHED_REPO, published_release_tag="", host=host)
            routes[str(backend)] = {
                "routed_has_rocm": r.host.has_rocm,
                "routed_has_intel_gpu": getattr(r.host, "has_intel_gpu", None),
                "persist": r.persist_llama_backend,
                "persist_gfx": r.persist_rocm_gfx,
                "rocm_fallback": r.rocm_fallback_host is not None,
            }
        obs["routes"] = routes
        if hasattr(ilp, "_kfd_rdna4_min_vram_bytes"):
            obs["rdna4_reader_as_is"] = ilp._kfd_rdna4_min_vram_bytes()
            obs["rdna4_prefer"] = ilp._should_prefer_vulkan_for_amd_rdna4_linux(host)
            # Widen the reader's arch set to this host's real gfx so it parses real sysfs.
            ilp.LINUX_VULKAN_PREFERRED_DGPU_GFX_TARGETS = frozenset(ilp._host_rocm_gfx_targets(host))
            obs["reader_widened_bytes"] = ilp._kfd_rdna4_min_vram_bytes()
    except Exception as e:  # noqa: BLE001
        import traceback
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-2000:]
    args.out.write_text(json.dumps(obs, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
