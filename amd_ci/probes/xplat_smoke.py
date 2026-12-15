#!/usr/bin/env python3
"""Run validate_bundle.py --smoke on every published audio.cpp bundle that fits this host.

usage: xplat_smoke.py --tag TAG [--repo unslothai/audio.cpp] [--backend auto|cpu|cuda|vulkan|metal]
                      [--only REGEX] [--validator PATH] [--out results.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "audiocpp-xplat-smoke"}
WHEELS = {12: ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cufft-cu12"],
          13: ["nvidia-cuda-runtime", "nvidia-cublas", "nvidia-cufft"]}

PATCH = r'''
import re, sys, runpy
sys.path.insert(0, sys.argv[1])
import validate_bundle as v
_stop = v.Server.stop
def stop(self):
    _stop(self)
    pat = re.compile(r"cuda|vulkan|metal|gpu|device|backend|ggml|error|warn", re.I)
    lines = [l for l in self.tail(200000).splitlines() if pat.search(l)]
    print("---- server log (filtered) ----")
    print("\n".join(lines[:60]))
    print("---- end server log ----", flush=True)
v.Server.stop = stop
sys.exit(v.main(sys.argv[2:]))
'''


def host_tokens() -> tuple[str, str]:
    s = sys.platform
    osn = "ubuntu" if s.startswith("linux") else "macos" if s == "darwin" else "windows"
    m = platform.machine().lower()
    arch = "arm64" if m in ("arm64", "aarch64") else "x64"
    return osn, arch


def fetch(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
            return dest
        except OSError as exc:
            print(f"download {url} attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"could not download {url}")


def gpu_names() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    r = subprocess.run([exe, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]


def cuda_libdirs(major: int, cache: Path) -> list[str]:
    target = cache / f"cuda{major}-wheels"
    if not (target / ".done").is_file():
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
               "--only-binary", ":all:", "--target", str(target), *WHEELS[major]]
        print("+ " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        (target / ".done").write_text("ok")
    pats = ["libcudart.so*", "libcublas.so*", "libcublasLt.so*", "libcufft.so*"] if os.name != "nt" else \
        ["cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll", "cufft64_*.dll"]
    dirs = sorted({str(Path(p).parent) for pat in pats for p in glob.glob(str(target / "**" / pat), recursive=True)})
    print(f"cuda{major} runtime dirs: {dirs}", flush=True)
    return dirs


class GpuSampler(threading.Thread):
    """Peak MiB nvidia-smi attributes to audiocpp_server while a bundle runs (proof the GPU was used)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop_evt = threading.Event()

    def run(self):
        exe = shutil.which("nvidia-smi")
        while exe and not self.stop_evt.is_set():
            r = subprocess.run([exe, "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            for line in r.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and "audiocpp_server" in parts[0] and parts[1].isdigit():
                    self.peak = max(self.peak, int(parts[1]))
            time.sleep(0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repo", default="unslothai/audio.cpp")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--only", default="")
    ap.add_argument("--validator", default=str(HERE / "validate_bundle.py"))
    ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "acpp-xplat"))
    ap.add_argument("--out", default="xplat_results.json")
    ap.add_argument("--timeout", default="900")
    a = ap.parse_args()

    work = Path(a.work)
    osn, arch = host_tokens()
    rel = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://github.com/{a.repo}/releases/download/{a.tag}/audio-cpp-prebuilt-manifest.json", headers=UA)))
    names = sorted({x.get("asset") or x.get("name") for x in rel.get("assets", []) if isinstance(x, dict)} - {None})
    if not names:
        names = sorted(re.findall(r'"(audio-[^"]+-bin-[^"]+\.(?:zip|tar\.gz))"', json.dumps(rel)))
    mine = [n for n in names if f"-bin-{osn}-{arch}-" in n and re.search(a.only, n)]
    gpus = gpu_names()
    print(f"host {osn}-{arch} {platform.platform()} gpus={gpus}\nbundles: {mine}", flush=True)
    results = []
    for name in mine:
        accel = re.search(rf"-{arch}-(.+?)\.(zip|tar\.gz)$", name).group(1)
        kind = re.match(r"[a-z]+", accel).group(0)
        backend = a.backend
        if backend == "auto":
            backend = "cuda" if kind == "cuda" and gpus else "cpu"
        if kind == "cuda" and backend == "cpu" and osn == "ubuntu" and not Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").exists() \
                and not glob.glob("/usr/lib*/**/libcuda.so.1", recursive=True):
            results.append({"asset": name, "backend": backend, "verdict": "SKIP", "why": "no libcuda.so.1 on host"})
            continue
        if backend not in ("cpu", kind):
            continue
        expect = "cpu" if kind == "cpu" else f"cpu,{kind}"
        bundle = fetch(f"https://github.com/{a.repo}/releases/download/{a.tag}/{name}", work / "dl" / name)
        args = ["--bundle", str(bundle), "--expect-backends", expect, "--smoke", "--backend", backend,
                "--models-dir", str(work / "models"), "--timeout", a.timeout]
        if kind == "cuda":
            major = int(re.search(r"cuda(\d+)", accel).group(1))
            if osn == "windows":
                rt = f"audio-{a.tag}-cudart-windows-{arch}-cuda{major}.zip"
                z = fetch(f"https://github.com/{a.repo}/releases/download/{a.tag}/{rt}", work / "dl" / rt)
                d = work / f"cudart{major}"
                if not d.is_dir():
                    shutil.unpack_archive(str(z), str(d))
                args += ["--lib-path", str(d)]
            else:
                args += ["--lean-cuda", str(major)]
                for d in cuda_libdirs(major, work):
                    args += ["--lib-path", d]
        sampler = GpuSampler()
        sampler.start()
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, "-c", PATCH, str(Path(a.validator).parent), *args],
                           capture_output=True, text=True, errors="replace")
        sampler.stop_evt.set()
        out = r.stdout + r.stderr
        print(f"\n===== {name} backend={backend}\n{out}", flush=True)
        took = re.findall(r"took ([\d.]+)s", out)
        verdict = "PASS" if r.returncode == 0 else "FAIL"
        if verdict == "PASS" and backend == "cuda" and shutil.which("nvidia-smi") and sampler.peak == 0:
            verdict = "FAIL"
            out += "\nno GPU memory was attributed to audiocpp_server: CUDA backend not engaged"
        results.append({"asset": name, "backend": backend, "verdict": verdict, "rc": r.returncode,
                        "tts_s": float(took[0]) if took else None, "gpu_peak_mib": sampler.peak,
                        "wall_s": round(time.monotonic() - t0, 1),
                        "transcript": (re.findall(r"transcript \(HTTP \d+\): (.*)", out) or [""])[0],
                        "fails": re.findall(r"^FAIL: (.*)$", out, re.M)[:5],
                        "log": re.findall(r"---- server log \(filtered\) ----\n(.*?)---- end server log", out, re.S)})
    summary = {"tag": a.tag, "host": f"{osn}-{arch}", "platform": platform.platform(), "gpus": gpus,
               "results": results}
    Path(a.out).write_text(json.dumps(summary, indent=1))
    print("\nXPLAT_SUMMARY " + json.dumps(summary), flush=True)
    for x in results:
        print(f"{x['verdict']:5s} {x['asset']} backend={x['backend']} tts={x.get('tts_s')} gpu_mib={x.get('gpu_peak_mib')}")
    ran = [x for x in results if x["verdict"] != "SKIP"]
    return 0 if ran and all(x["verdict"] == "PASS" for x in ran) else 1


if __name__ == "__main__":
    raise SystemExit(main())
