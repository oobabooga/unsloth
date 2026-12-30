#!/usr/bin/env python3
"""Reads this PC's real page file through the checkout, then sizes saved chats beside a load that nearly fills the commit."""
import argparse, json, sys, winreg
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
args = ap.parse_args()
obs = {"state": args.state}
try:
    sys.path.insert(0, str(args.checkout / "studio" / "backend"))
    from core.inference import llama_cpp as L

    obs["file"] = L.__file__
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, L._MEMORY_MANAGEMENT_KEY) as key:
        for name in ("PagingFiles", "ExistingPageFiles", "AutomaticManagedPagefile"):
            try:
                obs[name] = winreg.QueryValueEx(key, name)[0]
            except OSError as e:
                obs[name] = repr(e)
    obs["build"] = sys.getwindowsversion().build
    pagefile = L._windows_pagefile_state()
    obs["pagefile"] = pagefile._asdict() if pagefile else None
    headroom = L._windows_host_commit_headroom_mib()
    obs["headroom_mib"] = headroom
    if hasattr(L, "_pagefile_grows_ahead_mib"):
        obs["commit_limit_mib"] = L._windows_commit_limit_mib()
        obs["grows_ahead_mib"] = L._pagefile_grows_ahead_mib()
    obs["cache_ram"] = {}
    for label, left in (("tight", 500), ("roomy", 20000)):
        b = L.LlamaCppBackend()
        b._sched_commit_fits = True
        b._windows_launch_commit_bytes = lambda *a, _n = max(0, headroom - left), **k: (0, _n * 1024**2)
        b._one_saved_chat_mib = lambda cmd, env: 4390
        cmd = ["llama-server", "-m", "m.gguf", "-c", "237568", "--parallel", "4", "--cache-ram", "8192"]
        notes = []
        if hasattr(b, "_spare_page_file_drive"):
            cmd, notes = b._spare_page_file_drive(cmd, [(0, 15100)], {}, backend = "cuda", own_cache_ram = True)
        obs["cache_ram"][label] = [int(cmd[-1]), notes]
except Exception as e:  # noqa: BLE001
    obs["error"] = f"{type(e).__name__}: {e}"
args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
