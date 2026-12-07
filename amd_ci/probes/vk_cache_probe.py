#!/usr/bin/env python3
"""Probe: does ggml-vulkan's freed-buffer cache grow the gfx1151 footprint above sd-cli --max-vram?

Uses the published unslothai/stable-diffusion.cpp Vulkan bundle (--tag; its ggml-vulkan is the same code as fork
master 0a509fc: only a CUDA patch differs). Z-Image Turbo 1024 px, 8 steps, --offload-to-cpu --clip-on-cpu, seed 42.

Arms, interleaved per repeat (rotated order), one fresh sd-cli per run:
  cap_default  --max-vram CAP, environment as shipped (sd.cpp asks ggml-vulkan to enable its buffer cache)
  cap_reuse0   --max-vram CAP, GGML_VK_REUSE_BUFFERS=0 (ggml-vulkan's own off switch for that cache)
  unc_default / unc_reuse0  the same uncapped (--max-vram -1), once each at the end, as the control.

Per run: rc, s/step, sampling / total seconds, sha256 of the PNG, the `ggml_vulkan: N = ... | uma: X` line, and the
peak GPU memory of the sd-cli process, sampled while it runs:
  Linux    /proc/<pid>/fdinfo DRM accounting (drm-{memory,resident,total}-{vram,gtt}, summed over the process's DRM
           clients) every 50 ms, plus the amdgpu sysfs mem_info_{vram,gtt}_used of the card minus its idle value.
  Windows  PowerShell Get-Counter on `GPU Process Memory(pid_<pid>_*)` Dedicated / Shared Usage and `GPU Adapter
           Memory(*)` Dedicated / Shared Usage (minus idle), about once a second.

The shared half runs once per job (both states are the same unsloth checkout; the binary is not part of the state).
Observes only; criteria/vk_cache.py judges. Writes JSON via --out only.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

REPO = "unslothai/stable-diffusion.cpp"
HF = "https://huggingface.co"
FILES = {
    "dit": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"),
    "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"),
    "vae": ("unsloth/FLUX.1-schnell", "ae.safetensors"),
}
PROMPT = "a red fox sitting in fresh snow at sunrise, soft golden light, detailed fur, photograph"
WIN = sys.platform == "win32"
EXE = ".exe" if WIN else ""
RX = {
    "sampling_s": re.compile(r"sampling completed, taking ([0-9.]+) ?(m?s)"),
    "te_s": re.compile(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"),
    "vae_s": re.compile(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"),
    "gen_s": re.compile(r"generate_image completed in ([0-9.]+) ?(m?s)"),
}
UMA = re.compile(r"ggml_vulkan: \d+ = (.*?) \| uma: (\d)")


def say(msg: str) -> None:
    print(f"[vk_cache {time.strftime('%H:%M:%S')}] {msg}", flush = True)


def wjson(path: Path, obj) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_env() -> dict:
    return {k: v for k, v in os.environ.items()
            if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD", "AUTH"))}


def fetch(url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"url": url, "cached": True, "bytes": dest.stat().st_size}
    t0 = time.time()
    curl = "curl.exe" if WIN else "curl"
    rc = subprocess.run([curl, "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5", "-o", str(dest) + ".part",
                         url], env = clean_env()).returncode
    if rc != 0:
        return {"url": url, "error": f"curl rc={rc}"}
    os.replace(str(dest) + ".part", dest)
    return {"url": url, "bytes": dest.stat().st_size, "seconds": round(time.time() - t0, 1)}


# ---- memory sampling -------------------------------------------------------------------------------------------
def linux_proc_mem(pid: int) -> dict:
    clients: dict = {}
    for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            txt = open(fd, encoding = "utf-8", errors = "replace").read()
        except OSError:
            continue
        if "drm-client-id" not in txt:
            continue
        ident, mem = {}, {}
        for line in txt.splitlines():
            k, _, v = line.partition(":")
            v = v.split()
            if k in ("drm-pdev", "drm-client-id") and v:
                ident[k] = v[0]
            elif k.startswith("drm-") and k.split("-")[1] in ("memory", "resident", "total") and len(v) == 2:
                mult = {"KiB": 1024, "MiB": 1 << 20, "GiB": 1 << 30}.get(v[1])
                if mult:
                    mem[k] = int(v[0]) * mult
        clients[(ident.get("drm-pdev"), ident.get("drm-client-id"))] = mem
    tot: dict = {}
    for mem in clients.values():
        for k, v in mem.items():
            tot[k] = tot.get(k, 0) + v
    out = {"n_clients": len(clients)}
    for kind in ("memory", "resident", "total"):
        out[f"{kind}_vram"] = tot.get(f"drm-{kind}-vram", 0)
        out[f"{kind}_gtt"] = tot.get(f"drm-{kind}-gtt", 0)
    out["vram"] = max(out[f"{k}_vram"] for k in ("memory", "resident", "total"))
    out["gtt"] = max(out[f"{k}_gtt"] for k in ("memory", "resident", "total"))
    out["sum"] = max(out[f"{k}_vram"] + out[f"{k}_gtt"] for k in ("memory", "resident", "total"))
    return out


def linux_sys_mem() -> dict:
    out = {"vram": 0, "gtt": 0}
    for d in glob.glob("/sys/class/drm/card*/device"):
        for kind in ("vram", "gtt"):
            try:
                out[kind] += int(open(f"{d}/mem_info_{kind}_used", encoding = "utf-8").read().strip())
            except (OSError, ValueError):
                pass
    out["sum"] = out["vram"] + out["gtt"]
    return out


WIN_SAMPLER = r"""
$p = [int]$args[0]; $out = $args[1]
$c = @("\GPU Process Memory(pid_${p}_*)\Dedicated Usage", "\GPU Process Memory(pid_${p}_*)\Shared Usage",
       "\GPU Adapter Memory(*)\Dedicated Usage", "\GPU Adapter Memory(*)\Shared Usage")
while ($true) {
  if (-not (Get-Process -Id $p -ErrorAction SilentlyContinue)) { break }
  $d = 0.0; $s = 0.0; $ad = 0.0; $as = 0.0; $n = 0
  try {
    $smp = (Get-Counter -Counter $c -ErrorAction SilentlyContinue).CounterSamples
    foreach ($x in $smp) {
      $path = $x.Path.ToLower()
      if ($path -like '*gpu process memory*dedicated usage') { $d += $x.CookedValue; $n += 1 }
      elseif ($path -like '*gpu process memory*shared usage') { $s += $x.CookedValue }
      elseif ($path -like '*gpu adapter memory*dedicated usage') { $ad += $x.CookedValue }
      elseif ($path -like '*gpu adapter memory*shared usage') { $as += $x.CookedValue }
    }
    Add-Content -Path $out -Value ("{0} {1} {2} {3} {4}" -f [int64]$d, [int64]$s, [int64]$ad, [int64]$as, $n)
  } catch { Add-Content -Path $out -Value ("ERR " + $_.Exception.Message) }
  Start-Sleep -Milliseconds 100
}
"""

WIN_IDLE = r"""
$smp = (Get-Counter -Counter @("\GPU Adapter Memory(*)\Dedicated Usage", "\GPU Adapter Memory(*)\Shared Usage")).CounterSamples
$ad = 0.0; $as = 0.0
foreach ($x in $smp) { $path = $x.Path.ToLower(); if ($path -like '*dedicated usage') { $ad += $x.CookedValue } else { $as += $x.CookedValue } }
Write-Output ("{0} {1}" -f [int64]$ad, [int64]$as)
"""


def win_idle() -> dict:
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", WIN_IDLE], capture_output = True,
                           text = True, errors = "replace", timeout = 60)
        a, b = p.stdout.strip().splitlines()[-1].split()
        return {"vram": int(a), "gtt": int(b), "sum": int(a) + int(b)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def sample_run(cmd: list, env: dict, log_path: Path, timeout_s: int, work: Path) -> dict:
    """Run cmd, sample its GPU memory until it exits. Returns rc, wall, peaks (bytes)."""
    rec: dict = {}
    idle = win_idle() if WIN else linux_sys_mem()
    rec["sys_idle"] = idle
    t0 = time.time()
    with open(log_path, "w", encoding = "utf-8", errors = "replace") as fh:
        p = subprocess.Popen(cmd, stdout = fh, stderr = subprocess.STDOUT, stdin = subprocess.DEVNULL, env = env)
        peaks = {"proc_vram": 0, "proc_gtt": 0, "proc_sum": 0, "sys_vram": 0, "sys_gtt": 0, "sys_sum": 0}
        n = {"samples": 0}
        stop = threading.Event()
        sampler = None
        if WIN:
            sfile = work / f"winsamp_{p.pid}.txt"
            sfile.unlink(missing_ok = True)
            ps1 = work / "winsamp.ps1"
            ps1.write_text(WIN_SAMPLER, encoding = "utf-8")
            sampler = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                        "-File", str(ps1), str(p.pid), str(sfile)],
                                       stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        else:
            def loop():
                while not stop.is_set():
                    m = linux_proc_mem(p.pid)
                    s = linux_sys_mem()
                    peaks["proc_vram"] = max(peaks["proc_vram"], m["vram"])
                    peaks["proc_gtt"] = max(peaks["proc_gtt"], m["gtt"])
                    peaks["proc_sum"] = max(peaks["proc_sum"], m["sum"])
                    peaks["sys_vram"] = max(peaks["sys_vram"], s["vram"] - idle["vram"])
                    peaks["sys_gtt"] = max(peaks["sys_gtt"], s["gtt"] - idle["gtt"])
                    peaks["sys_sum"] = max(peaks["sys_sum"], s["sum"] - idle["sum"])
                    n["samples"] += 1
                    stop.wait(0.05)
            th = threading.Thread(target = loop, daemon = True)
            th.start()
        try:
            rc = p.wait(timeout = timeout_s)
            rec["timed_out"] = False
        except subprocess.TimeoutExpired:
            p.kill()
            rc = p.wait()
            rec["timed_out"] = True
        stop.set()
        if WIN:
            try:
                sampler.wait(timeout = 30)
            except subprocess.TimeoutExpired:
                sampler.kill()
            errs = []
            if sfile.is_file():
                for line in sfile.read_text(encoding = "utf-8", errors = "replace").splitlines():
                    parts = line.split()
                    if parts and parts[0] == "ERR":
                        errs.append(line[:200])
                        continue
                    try:
                        d, s, ad, as_, nproc = (int(x) for x in parts[:5])
                    except ValueError:
                        continue
                    n["samples"] += 1
                    peaks["proc_vram"] = max(peaks["proc_vram"], d)
                    peaks["proc_gtt"] = max(peaks["proc_gtt"], s)
                    peaks["proc_sum"] = max(peaks["proc_sum"], d + s)
                    if "error" not in idle:
                        peaks["sys_vram"] = max(peaks["sys_vram"], ad - idle["vram"])
                        peaks["sys_gtt"] = max(peaks["sys_gtt"], as_ - idle["gtt"])
                        peaks["sys_sum"] = max(peaks["sys_sum"], ad + as_ - idle["sum"])
            rec["sampler_errors"] = errs[:5]
        else:
            th.join(timeout = 5)
    rec["rc"] = rc
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["samples"] = n["samples"]
    rec["peak_mib"] = {k: round(v / 1048576, 1) for k, v in peaks.items()}
    return rec


def parse_log(text: str) -> dict:
    out: dict = {}
    for k, rx in RX.items():
        hits = rx.findall(text)
        if hits:
            out[k] = round(sum(float(v) / (1000.0 if u == "ms" else 1.0) for v, u in hits), 3)
    m = UMA.search(text)
    out["vk_device"] = m.group(1) if m else None
    out["uma"] = int(m.group(2)) if m else None
    lines = text.splitlines()
    out["mem_lines"] = [x[-220:] for x in lines if re.search(r"max.vram|budget|buffer cache|params buffer|"
                                                               r"compute buffer size|model buffer size", x, re.I)][:16]
    bad = [x for x in lines if re.search(r"\[(E|ERROR)\]|error:|GGML_ASSERT|abort|out of memory|ErrorOutOfDeviceMemory",
                                         x, re.I)]
    out["error_lines"] = [b[-240:] for b in bad[-8:]]
    return out


def shared_half(shared: Path, a) -> dict:
    done = shared / "shared.json"
    if done.is_file():
        return json.loads(done.read_text(encoding = "utf-8"))
    out: dict = {"tag": a.tag, "platform": sys.platform, "cap": a.cap, "reps": a.reps}
    base = f"https://github.com/{REPO}/releases/download/{a.tag}"
    asset = f"sd-{a.tag}-bin-win-vulkan-x64.zip" if WIN else f"sd-{a.tag}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
    out["asset"] = asset
    out["bundle_fetch"] = fetch(f"{base}/{asset}", shared / asset)
    out["sums_fetch"] = fetch(f"{base}/sd-prebuilt-sha256.json", shared / "sd-prebuilt-sha256.json")
    try:
        want = json.loads((shared / "sd-prebuilt-sha256.json").read_text(encoding = "utf-8")).get(asset)
    except Exception as e:  # noqa: BLE001
        want = None
        out["sums_error"] = str(e)
    got = sha256(shared / asset) if (shared / asset).is_file() else None
    out["bundle_sha256"] = {"want": want, "got": got, "match": bool(want and want == got)}
    bdir = shared / "bundle"
    if got:
        with zipfile.ZipFile(shared / asset) as z:
            z.extractall(bdir)
    clis = sorted(x for x in bdir.rglob(f"sd-cli{EXE}") if x.is_file())
    binary = clis[0] if clis else None
    out["binary"] = str(binary) if binary else None
    env = clean_env()
    if binary:
        if not WIN:
            binary.chmod(0o755)
            env["LD_LIBRARY_PATH"] = str(binary.parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env["PATH"] = str(binary.parent) + os.pathsep + env.get("PATH", "")
        p = subprocess.run([str(binary), "--list-devices"], capture_output = True, text = True, errors = "replace", env = env)
        out["list_devices"] = {"rc": p.returncode, "out": (p.stdout + p.stderr)[-1500:]}
        out["gpu_listed"] = p.returncode == 0 and "Vulkan0" in (p.stdout + p.stderr)
    models: dict = {}
    out["model_fetch"] = {}
    for key, (repo, name) in FILES.items():
        dest = shared / "models" / repo.replace("/", "__") / name
        out["model_fetch"][key] = fetch(f"{HF}/{repo}/resolve/main/{name}", dest)
        models[key] = str(dest)
    wjson(shared / "partial.json", out)
    out["runs"] = []
    if not (binary and out.get("gpu_listed") and all("error" not in v for v in out["model_fetch"].values())):
        wjson(done, out)
        return out
    runs = shared / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    argv = [str(binary), "--diffusion-model", models["dit"], "--vae", models["vae"], "--llm", models["llm"],
            "--cfg-scale", "1", "-p", PROMPT, "-W", "1024", "-H", "1024", "--steps", str(a.steps), "--seed", "42",
            "--rng", "cpu", "--offload-to-cpu", "--clip-on-cpu", "-v"]
    arms = {"cap_default": (a.cap, {}), "cap_reuse0": (a.cap, {"GGML_VK_REUSE_BUFFERS": "0"}),
            "unc_default": ("-1", {}), "unc_reuse0": ("-1", {"GGML_VK_REUSE_BUFFERS": "0"})}
    order = []
    for rep in range(a.reps):
        pair = ["cap_default", "cap_reuse0"]
        order += [(arm, rep) for arm in (pair if rep % 2 == 0 else pair[::-1])]
    order += [("unc_default", 0), ("unc_reuse0", 0)]
    env.pop("GGML_VK_REUSE_BUFFERS", None)
    for arm, rep in order:
        cap, extra = arms[arm]
        name = f"{arm}_r{rep}"
        png = runs / f"{name}.png"
        cmd = argv + ["--max-vram", cap, "-o", str(png)]
        say(f"run {name}")
        rec = sample_run(cmd, dict(env, **extra), runs / f"{name}.log", a.timeout, runs)
        rec.update(parse_log((runs / f"{name}.log").read_text(encoding = "utf-8", errors = "replace")))
        rec.update({"arm": arm, "rep": rep, "max_vram": cap, "env": extra,
                    "png_sha": sha256(png)[:16] if png.is_file() else None})
        if rec.get("sampling_s"):
            rec["s_per_step"] = round(rec["sampling_s"] / a.steps, 3)
        out["runs"].append(rec)
        say(f"  rc={rec['rc']} s/step={rec.get('s_per_step')} peak={rec['peak_mib']} uma={rec.get('uma')} "
            f"png={rec['png_sha']}")
        wjson(shared / "partial.json", out)
    wjson(done, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--shared", type = Path, default = None)
    ap.add_argument("--tag", default = "master-982-0518b34-ucfeb012")
    ap.add_argument("--cap", default = "1.5")
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--timeout", type = int, default = 1800)
    a = ap.parse_args()
    shared = a.shared or Path(os.environ.get("RUNNER_TEMP") or a.out.parent) / "vkc_shared"
    shared.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state}
    try:
        obs["shared"] = shared_half(shared, a)
    except Exception as e:  # noqa: BLE001
        import traceback

        obs["shared"] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
    keep = a.out.parent / "vk_runs"
    if (shared / "runs").is_dir() and not keep.is_dir():
        keep.mkdir(parents = True, exist_ok = True)
        for f in (shared / "runs").iterdir():
            if f.suffix in (".log", ".png", ".txt"):
                shutil.copy2(f, keep / f.name)
    wjson(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
