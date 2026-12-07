#!/usr/bin/env python3
"""Managed Strata on this host through Studio's own code: support gate, install, load, generate.

Observes only. At the base only the gate is recorded (the head carries the install and load).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from types import SimpleNamespace

MODEL = "unsloth/Qwen4-35B-A3B-GGUF"
GGUF = "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
MIN_FREE_GB = 90


def _appdata_snapshot() -> dict:
    """The user's own %APPDATA%\\Strata (a standalone Strata's settings and profiles): name -> (size, mtime_ns)."""
    root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata"
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in root.rglob("*") if p.is_file()}


def _save(path: Path, obs: dict) -> None:
    path.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


def _stage(obs, path, name, fn):
    t0 = time.monotonic()
    try:
        obs[name] = {"ok": True, **(fn() or {})}
    except Exception as exc:
        obs[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                     "traceback": traceback.format_exc()[-4000:]}
    obs[name]["seconds"] = round(time.monotonic() - t0, 1)
    _save(path, obs)
    return obs[name]["ok"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--install-timeout", type = int, default = 1800)
    args = ap.parse_args()

    args.out = args.out.resolve()
    backend = Path(args.checkout).resolve() / "studio" / "backend"
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    obs: dict = {"state": args.state, "system": platform.system(), "machine": platform.machine()}
    _save(args.out, obs)

    from core.inference import engine_install as ei

    def gate():
        try:
            import torch
            dev = {"hip": torch.version.hip, "cuda_available": torch.cuda.is_available(),
                   "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
                   if torch.cuda.is_available() else None}
        except Exception as exc:
            dev = {"torch_error": repr(exc)}
        return {"gpu_platform": ei.gpu_platform(),
                "support_reason": ei.support_reason("strata", wait = True),
                "strata_version": ei.SERVER_ENGINES["strata"].version
                if "strata" in getattr(ei, "SERVER_ENGINES", {}) else None,
                "torch": dev}

    _stage(obs, args.out, "gate", gate)
    obs["appdata_before"] = _appdata_snapshot()
    _save(args.out, obs)
    if obs["gate"].get("support_reason") is not None or not obs["gate"]["ok"]:
        return 0

    def install():
        ei.start_install("strata", repair = True)
        deadline = time.monotonic() + args.install_timeout
        while time.monotonic() < deadline:
            st = ei.status("strata")
            if st["job"].get("state") != "running":
                break
            time.sleep(5)
        st = ei.status("strata")
        info = ei.installed("strata") or {}
        if not (st["installed"] and st["job"].get("state") != "error"):
            raise RuntimeError(f"install ended: {json.dumps(st['job'], default = str)[-3000:]}")
        return {"status_job": st["job"].get("state"), "message": st["job"].get("message"),
                "installed_version": st["installed_version"], "path": info.get("path")}

    if not _stage(obs, args.out, "install", install):
        return 0

    free_gb = shutil.disk_usage(ei.engine_root()).free / 1e9
    obs["disk_free_gb"] = round(free_gb, 1)
    if free_gb < MIN_FREE_GB:
        obs["load"] = {"ok": False, "error": f"only {free_gb:.0f} GB free; need {MIN_FREE_GB}"}
        _save(args.out, obs)
        return 0

    from core.inference.managed_engine import ManagedEngine, validate_load
    managed = ManagedEngine("strata")

    def load():
        gpu_ids = validate_load("strata", SimpleNamespace(
            gpu_ids = None, gguf_variant = "UD-IQ3_XXS", model_path = MODEL))
        env = dict(os.environ)
        managed.start(MODEL, 4096, gpu_ids, env, None, {"gguf_file": GGUF}, False, model_path = None)
        return {"gpu_ids": gpu_ids, "base_url": managed.base_url, "context": managed.context,
                "alive": managed.alive()}

    try:
        loaded = _stage(obs, args.out, "load", load)
        obs["engine_log_tail"] = list(managed._tail)[-80:]
        if loaded:
            def generate():
                req = urllib.request.Request(
                    managed.base_url.rstrip("/") + "/v1/chat/completions",
                    data = json.dumps({"model": MODEL, "max_tokens": 64, "temperature": 0,
                                       "messages": [{"role": "user", "content":
                                                     "What is 17 + 25? Reply with just the number."}]}).encode(),
                    headers = {"Authorization": f"Bearer {managed.key}",
                               "Content-Type": "application/json"})
                t0 = time.monotonic()
                with urllib.request.urlopen(req, timeout = 600) as r:
                    body = json.loads(r.read())
                msg = body["choices"][0]["message"]
                return {"content": msg.get("content"), "reasoning": (msg.get("reasoning_content") or "")[:400],
                        "usage": body.get("usage"), "wall_s": round(time.monotonic() - t0, 2)}
            _stage(obs, args.out, "generate", generate)
    finally:
        try:
            managed.stop()
            obs["stopped"] = not managed.alive()
        except Exception as exc:
            obs["stop_error"] = repr(exc)
        obs["engine_log_tail"] = list(managed._tail)[-80:]
        obs["appdata_after"] = _appdata_snapshot()
        root = ei.engine_root() / "strata"
        obs["engine_files"] = sorted(str(p.relative_to(root)) for p in root.rglob("strata-*")
                                     if p.is_dir() or p.suffix in (".gz", ".zip"))[:40] if root.exists() else []
        _save(args.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
