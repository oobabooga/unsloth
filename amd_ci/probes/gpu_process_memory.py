"""GPU memory the browser's own processes hold, from the driver: Windows perf counters, Linux amdgpu fdinfo. None when it cannot be read."""
from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

import psutil


def _browser_pids() -> set[int]:
    me = psutil.Process(os.getpid())
    out = set()
    for proc in me.children(recursive=True):
        try:
            if re.search(r"edge|chrom|headless", proc.name(), re.I):
                out.add(proc.pid)
        except psutil.Error:
            pass
    return out


def gpu_process_mib() -> float | None:
    pids = _browser_pids()
    total = 0.0
    if platform.system() == "Windows":
        script = ("(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue)"
                  ".CounterSamples | ForEach-Object { $_.InstanceName + ' ' + $_.CookedValue }")
        got = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=120)
        seen = False
        for line in got.stdout.splitlines():
            found = re.match(r"pid_(\d+)_\S* (\S+)", line.strip())
            if found:
                seen = True
                if int(found.group(1)) in pids:
                    total += float(found.group(2).replace(",", "."))
        return round(total / 2**20, 1) if seen else None
    clients: dict[str, float] = {}
    for pid in pids:
        for info in Path(f"/proc/{pid}/fdinfo").glob("*"):
            try:
                text = info.read_text(encoding="utf-8")
            except OSError:
                continue
            if "drm-driver" not in text:
                continue
            client = re.search(r"drm-client-id:\s*(\d+)", text)
            size = sum(int(n) for n in re.findall(r"drm-memory-(?:vram|gtt):\s*(\d+)", text))
            if client:
                clients[client.group(1)] = size / 1024
    return round(sum(clients.values()), 1) if clients else None
