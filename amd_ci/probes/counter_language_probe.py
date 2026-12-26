#!/usr/bin/env python3
"""Probe: what this checkout of Studio reads of the GPU memory in use on an AMD integrated GPU under Windows, empty and beside a llama-server
that holds about 20 GiB, with the real Get-Counter and with one that knows no English name (stand-in for a Windows in another language). Observes only."""
from __future__ import annotations
import argparse, json, os, struct, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path

TAG = "b13656-mix-4a00bd3"
PKG = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-windows-x64-vulkan.zip"
MODEL = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
CHILD = r'''
import json, os, sys, time, types, subprocess
sys.path.insert(0, os.getcwd()); out, tag = sys.argv[1:3]
from core.inference import llama_cpp as L
from utils.hardware import hardware as H
from utils.hardware import gpu_query
B = L.LlamaCppBackend; R = {"file": H.__file__}; real = subprocess.run
def none(argv, *a, **k):
    if "Get-Counter" in str(argv[-1]): return types.SimpleNamespace(returncode=0, stdout="__NONE__\n", stderr="")
    return real(argv, *a, **k)
def read():
    r = {}; t = time.time(); v = H._rocm_windows_perf_counter_vram_by_adapter(); r["dedicated_s"] = round(time.time() - t, 3); r["dedicated"] = v
    r["shared"] = H._rocm_windows_perf_counter_vram_by_adapter("Shared Usage"); t = time.time(); r["util"] = H._rocm_windows_perf_counter_gpu_util_pct(); r["util_s"] = round(time.time() - t, 3)
    B._WINDOWS_HIP_SHARED_CAP_FREE = None; t = time.time()
    with gpu_query.fresh_reads(): r["cap_free_mib"] = B._windows_hip_apu_shared_cap_free_mib(); r["cap_s"] = round(time.time() - t, 3)
    return r
R["records"] = {hex(k): {n: v.get(n) for n in ("name", "dedicated_memory_bytes", "shared_memory_bytes")} for k, v in (H._windows_amd_adapter_records_by_luid(distinguish_failure=True) or {}).items()}
R["warm"] = read(); R["english"] = read(); H.subprocess = types.SimpleNamespace(**{n: getattr(subprocess, n) for n in dir(subprocess) if not n.startswith("__")}); H.subprocess.run = none; R["other_language"] = read()
json.dump(R, open(out, "w", encoding="utf-8"))
os._exit(0)
'''


def get(url, f):
    for _ in range(5):
        try:
            urllib.request.urlretrieve(url, str(f) + ".part"); os.replace(str(f) + ".part", f); return
        except OSError:
            time.sleep(10)
    raise SystemExit("download failed " + url)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); A, _ = ap.parse_known_args()
    o = {"state": A.state}; srv = None
    if A.state == "merge":
        o["_skipped"] = "same change as the head"; A.out.write_text(json.dumps(o), encoding="utf-8"); return 0
    try:
        tmp = Path(os.environ.get("RUNNER_TEMP") or ".").resolve() / "counter_language"; tmp.mkdir(parents=True, exist_ok=True); z, m = tmp / "v.zip", tmp / "Qwen3-0.6B-Q4_K_M.gguf"
        if not m.exists():
            get(MODEL, tmp / "m0"); b = bytearray((tmp / "m0").read_bytes()); k = b"qwen3.context_length"; i = b.index(k) + len(k); struct.pack_into("<I", b, i + 4, 1048576); m.write_bytes(b)
        if not z.exists():
            get(PKG, z); zipfile.ZipFile(z).extractall(tmp / "bin")
        exe = next((tmp / "bin").rglob("llama-server.exe")); py = tmp / "venv" / "Scripts" / "python.exe"; back = A.checkout.resolve() / "studio" / "backend"
        if not py.exists():
            subprocess.run([sys.executable, "-m", "venv", str(tmp / "venv")], check=True)
            r = subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(back / "requirements" / "studio.txt"), "python-multipart", "psutil", "httpx", "numpy<3"], capture_output=True, text=True); o["pip"] = [r.returncode, r.stderr[-300:]]
        c = tmp / "child.py"; c.write_text(CHILD, encoding="utf-8"); e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_", "UNSLOTH_", "PYTHONPATH"))}; e.update(UNSLOTH_STUDIO_HOME=str(tmp / f"home_{A.state}"), PYTHONUTF8="1", HF_HUB_OFFLINE="1")
        for tag in ("empty", "loaded"):
            if tag == "loaded":
                log = open(tmp / f"srv_{A.state}.log", "w"); srv = subprocess.Popen([str(exe), "-m", str(m), "--port", "18533", "-c", "196608", "-np", "1", "-ngl", "99", "--fit", "off"], stdout=log, stderr=subprocess.STDOUT); t = time.time()
                while time.time() - t < 180:
                    try:
                        urllib.request.urlopen("http://127.0.0.1:18533/health", timeout=3); o["server_s"] = round(time.time() - t, 1); break
                    except OSError:
                        time.sleep(1)
                o["server_alive"] = srv.poll() is None
            f = tmp / f"{A.state}_{tag}.json"; p = subprocess.run([str(py), "-X", "utf8", str(c), str(f), tag], cwd=back, env=e, capture_output=True, text=True, errors="replace", timeout=300)
            o[tag] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"exit": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}
    except BaseException:  # noqa: BLE001
        o["error"] = traceback.format_exc()[-1500:]
    finally:
        if srv and srv.poll() is None: srv.kill(); srv.wait(30)
    A.out.write_text(json.dumps(o, indent=1), encoding="utf-8"); print(json.dumps(o)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
