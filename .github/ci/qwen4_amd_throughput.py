"""Measure repeated-request throughput with the same Qwen4 settings on both backends."""

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def request(base, route, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + route, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def wait_until_ready(process, base):
    deadline = time.monotonic() + 480
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            if request(base, "/health", timeout=2)["status"] == "ok":
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError("llama-server failed to become ready")


def sample_memory(pid, output, stop):
    # Match the child process exactly. Adapter counters are also useful on an APU,
    # where per-process and adapter-level accounting can differ.
    query = (
        f"$prefix='pid_{pid}_'; "
        "$process=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
        "| Where-Object { $_.Name.StartsWith($prefix) } | Select-Object Name,DedicatedUsage,SharedUsage); "
        "$adapter=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory "
        "| Select-Object Name,DedicatedUsage,SharedUsage); "
        "$hostMemory=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory "
        "| Select-Object AvailableMBytes,CommittedBytes,CommitLimit; "
        "@{process=$process;adapter=$adapter;host=$hostMemory} | ConvertTo-Json -Compress -Depth 4"
    )
    with output.open("w", encoding="utf-8") as log:
        while not stop.is_set():
            sample = {"time": time.time()}
            try:
                result = subprocess.run(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                     "$ErrorActionPreference='Stop'; " + query],
                    capture_output=True, text=True, check=True, timeout=12,
                )
                sample.update(json.loads(result.stdout))
            except (subprocess.SubprocessError, ValueError) as exc:
                sample["error"] = str(exc)
            print(json.dumps(sample), file=log, flush=True)
            stop.wait(2)


def benchmark(root, backend):
    out = root / "out"
    server = next((root / backend).rglob("llama-server.exe"))
    env = dict(os.environ)
    env["PATH"] = str(server.parent) + os.pathsep + env["PATH"]
    devices = subprocess.run(
        [str(server), "--list-devices"], cwd=server.parent, env=env,
        capture_output=True, text=True, check=True, timeout=45,
    )
    listing = devices.stdout + devices.stderr
    (out / f"{backend}-devices.txt").write_text(listing, encoding="utf-8")
    pattern = r"\bROCm\d+\b" if backend.startswith("rocm") else r"\bVulkan\d+\b"
    device = None
    for line in listing.splitlines():
        if "AMD" in line or backend.startswith("rocm"):
            device = re.search(pattern, line, re.IGNORECASE)
            if device:
                break
    if not device:
        raise RuntimeError(f"No expected AMD device in --list-devices for {backend}")

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [
        str(server), "--host", "127.0.0.1", "--port", str(port), "--device", device[0],
        "--model", str(root / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        "--mmproj", str(root / "mmproj-F16.gguf"), "--parallel", "1",
        "--ctx-size", "65536", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--flash-attn", "on", "--fit", "on", "--fit-ctx", "65536",
        "--fit-target", "2458", "--load-mode", "mmap", "--lazy-mode", "off",
        "--override-tensor", "per_layer_token_embd=CPU",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
    ]
    (out / f"{backend}-command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    with (out / f"{backend}-server.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=server.parent, env=env, stdout=log, stderr=log)
        stop = threading.Event()
        sampler = threading.Thread(
            target=sample_memory, args=(process.pid, out / f"{backend}-memory.jsonl", stop),
        )
        sampler.start()
        try:
            wait_until_ready(process, base)
            # Change the first words between cold prompts to avoid long prefix hits.
            body = ("The workshop records a measurement and explains how it was checked. " * 290
                    + "\nWrite a detailed numbered inspection checklist for the workshop.\n")
            phases = [("first", "Apple", False, 0)]
            phases += [(f"repeat-{i}", word, False, 0) for i, word in
                       enumerate(("Boat", "Castle", "Dog", "Echo", "Flower"), 1)]
            phases += [
                ("after-idle", "Garden", False, 30),
                ("cache-fill", "House", True, 0),
                ("cache-hit", "House", True, 0),
            ]
            with (out / f"{backend}-timings.jsonl").open("w", encoding="utf-8") as timings_log:
                for label, prefix, cache, idle in phases:
                    time.sleep(idle)
                    started = time.time()
                    completion = request(base, "/completion", {
                        "prompt": prefix + "\n" + body, "n_predict": 256,
                        "ignore_eos": True, "temperature": 0, "cache_prompt": cache,
                    }, timeout=180)
                    row = {"phase": label, "start": started, "end": time.time(),
                           "cache_prompt": cache, "timings": completion["timings"]}
                    print(json.dumps(row), file=timings_log, flush=True)
                    print(backend, json.dumps(row), flush=True)
        finally:
            stop.set()
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            sampler.join()


def main():
    root = Path(sys.argv[1]).resolve()
    failed = False
    for backend in ("rocm-gfx1151", "vulkan"):
        try:
            benchmark(root, backend)
        except (OSError, RuntimeError, KeyError, StopIteration, subprocess.SubprocessError) as exc:
            print(f"{backend}: {exc!r}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
