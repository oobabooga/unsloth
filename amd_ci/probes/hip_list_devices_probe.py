#!/usr/bin/env python3
"""Probe (unslothai/unsloth#22115): the real Windows ROCm llama.cpp prebuilt's --list-devices
output, read through THIS checkout's parser (regexes + APU classifier lifted by ast, no imports).

Observes only; criteria/hip_list_devices.py judges. Stdlib only. JSON to --out, never stdout.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Optional

LLAMA = ("core", "inference", "llama_cpp.py")
WORKER = ("core", "training", "worker.py")
LLAMA_NAMES = {"_LIST_DEVICES_HEADER", "_LISTED_DEVICE_RE", "_LISTED_ROCM_ID_RE",
               "_LISTED_DEVICE_MEMORY_RE", "_listed_device_rows"}
WORKER_NAMES = {"_ROCM_APU_NAME_RE", "_rocm_classify_unified_memory"}
SIM_NAME = "AMD Radeon RX 9070 XT"


def lift(path: Path, names: set, ns: dict) -> list:
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            tgt = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.FunctionDef):
            tgt = [node.name]
        else:
            continue
        if names.intersection(tgt):
            exec(compile(ast.Module(body = [node], type_ignores = []), str(path), "exec"), ns)
            found += tgt
    return sorted(found)


def inventory(ns: dict, rows: list) -> tuple[list, list]:
    """Mirror of hip_device_inventory's row loop on the lifted pieces."""
    from types import SimpleNamespace

    kept, apus = [], []
    for ident, description in rows:
        idm = ns["_LISTED_ROCM_ID_RE"].match(ident)
        mem = ns["_LISTED_DEVICE_MEMORY_RE"].match(description)
        if not idm or not mem:
            continue
        name = mem.group(1).strip()
        total, free = int(mem.group(2)), min(int(mem.group(3)), int(mem.group(2)))
        if total <= 0:
            continue
        row = {"index": int(idm.group(1)), "name": name, "free_mib": free, "total_mib": total}
        (apus if ns["_rocm_classify_unified_memory"](SimpleNamespace(name = name))[1] else kept).append(row)
    return kept, apus


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--release", default = "b13042-mix-4eb7550")
    ap.add_argument("--gfx", default = "gfx1151")
    args = ap.parse_args()

    root = Path(os.environ.get("AMD_CI_WORK") or args.out.parent)
    cache = root / "hip_list_cache"
    cache.mkdir(parents = True, exist_ok = True)
    osname = "windows" if os.name == "nt" else "linux"
    ext = "zip" if osname == "windows" else "tar.gz"
    obs: dict = {"state": args.state, "os": osname, "release": args.release, "gfx": args.gfx}
    bundle = cache / f"bundle_{osname}_{args.gfx}"
    if not (bundle / ".done").exists():
        arc = cache / f"bundle.{ext}"
        url = (f"https://github.com/unslothai/llama.cpp/releases/download/{args.release}/"
               f"app-{args.release}-{osname}-x64-rocm-{args.gfx}.{ext}")
        with urllib.request.urlopen(url, timeout = 900) as r, open(arc, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        shutil.rmtree(bundle, ignore_errors = True)
        bundle.mkdir(parents = True)
        if ext == "zip":
            with zipfile.ZipFile(arc) as z:
                z.extractall(bundle)
        else:
            import tarfile
            with tarfile.open(arc) as t:
                t.extractall(bundle)
        (bundle / ".done").write_text("", encoding = "utf-8")
    exe_name = "llama-server.exe" if osname == "windows" else "llama-server"
    exe = next(iter(sorted(bundle.rglob(exe_name))), None)
    obs["exe"] = str(exe.relative_to(bundle)) if exe else None
    obs["ggml_libs"] = sorted({p.name for p in bundle.rglob("*ggml-*")}) if exe else []
    env = {k: v for k, v in os.environ.items()
           if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")}
    if exe:
        env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
        r = subprocess.run([str(exe), "--list-devices"], capture_output = True, encoding = "utf-8",
                           errors = "replace", timeout = 120, env = env, cwd = str(exe.parent))
        obs["list_rc"] = r.returncode
        obs["stdout"] = r.stdout[-4000:]
        obs["stderr_tail"] = r.stderr[-3000:]
        (args.out.parent / f"{args.state}_list_devices.txt").write_text(
            f"rc={r.returncode}\n--- stdout\n{r.stdout}\n--- stderr\n{r.stderr}", encoding = "utf-8")
    backend = args.checkout / "studio" / "backend"
    ns: dict = {"re": re, "Any": Any, "Optional": Optional}
    obs["lifted"] = lift(backend.joinpath(*LLAMA), LLAMA_NAMES, ns) + lift(backend.joinpath(*WORKER), WORKER_NAMES, ns)
    obs["api_present"] = "def hip_device_inventory(" in backend.joinpath(*LLAMA).read_text(encoding = "utf-8")
    rows = ns["_listed_device_rows"](obs.get("stdout")) if "_listed_device_rows" in ns else None
    obs["rows"] = rows
    if rows is not None and "_LISTED_ROCM_ID_RE" in ns:
        obs["inventory"], obs["apu_skipped"] = inventory(ns, rows)
        # Same real row with a discrete name: proves the memory columns size a card.
        sim = [(i, re.sub(r"^.*?(\s*\(\d+ MiB, \d+ MiB free\)\s*)$", SIM_NAME + r"\1", d)) for i, d in rows]
        obs["simulated_discrete_inventory"], _ = inventory(ns, sim)
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
