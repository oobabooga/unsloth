#!/usr/bin/env python3
"""Probe: Studio's own backend class of this checkout loads one model with an automatic context on an AMD integrated GPU (Vulkan) and answers.
The model is the public Qwen3-0.6B with a longer declared context, so that the automatic plan fills the GPU. Observes only."""
from __future__ import annotations
import argparse, json, os, re, struct, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path

TAG = "b13656-mix-4a00bd3"
WIN = sys.platform == "win32"
URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-%s-x64-%s.%s"
MODEL = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
CHILD = r'''
import json, os, sys, time, threading, traceback
sys.path.insert(0, os.getcwd()); gguf, exe, out, rounds = sys.argv[1:5]
from core.inference import llama_cpp as L
R = {"file": L.__file__, "rounds": [], "lines": []}; info, warn = L.logger.info, L.logger.warning
def keep(f): return lambda m, *a, **k: (R["lines"].append((str(m) % a if a else str(m))[:300]), f(m, *a, **k))[1]
L.logger.info, L.logger.warning = keep(info), keep(warn)
real = L.subprocess.Popen; ps = []
class P(real):
    def __init__(s, a, *x, **k):
        super().__init__(a, *x, **k)
        if isinstance(a, (list, tuple)) and "llama-server" in os.path.basename(str(a[0])) and "-m" in a: ps.append((time.time(), [str(y) for y in a], s))
L.subprocess.Popen = P
from utils.hardware import hardware as H
def held():
    u = list(H._windows_amd_adapter_records_by_luid(distinguish_failure=True) or {}); return {n: (H._rocm_windows_adapter_memory_bytes(u[0], (n,)) or 0) >> 20 for n in ("Dedicated Usage", "Shared Usage", "Total Committed")} if len(u) == 1 else None
def flag(v, n): return next((v[i + 1] for i in range(len(v) - 2, -1, -1) if v[i] == n), None)
import httpx
for i in range(int(rounds)):
    ps.clear(); r = {"held_before": held()}; b = L.LlamaCppBackend(); L.register_serving_backend(b); t = time.time()
    try:
        r["rows"] = [list(x) for x in b._get_gpu_memory(exe, for_llama_server=True)]
        r["ok"] = bool(b.load_model(L.GgufLoadIntent(gguf_path=gguf, model_identifier="unsloth/Qwen3-0.6B-GGUF", n_ctx=0, speculative_type="off", n_parallel=4, n_parallel_from_default=True))); r["load_s"] = round(time.time() - t, 1); r["ctx"] = b._effective_context_length; r["warning"] = b.last_load_warning
        h = {"Authorization": "Bearer %s" % b._api_key} if getattr(b, "_api_key", None) else {}
        d = httpx.post(b.base_url + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 64, "temperature": 0}, headers=h, timeout=120).json(); r["tok_s"] = round((d.get("timings") or {}).get("predicted_per_second") or 0, 1); r["text"] = json.dumps(d.get("choices") or d)[:200]; r["held"] = held()
    except Exception: r["ok"] = r.get("ok", False); r["error"] = traceback.format_exc()[-900:]; r["load_s"] = round(time.time() - t, 1)
    r["starts"] = [dict(at=round(s - t, 1), ctx=flag(a, "-c"), slots=flag(a, "--parallel"), ngl=flag(a, "-ngl"), fit=flag(a, "--fit"), target=flag(a, "--fit-target"), kv=flag(a, "--cache-type-k"), exit=p.poll()) for s, a, p in ps]
    try: b.unload_model()
    except Exception: pass
    L.unregister_serving_backend(b); R["rounds"].append(r); json.dump(R, open(out, "w", encoding="utf-8")); time.sleep(6)
os._exit(0)
'''


def get(url, f):
    for _ in range(5):
        try:
            urllib.request.urlretrieve(url, str(f) + ".part"); os.replace(str(f) + ".part", f); return
        except OSError:
            time.sleep(10)
    raise SystemExit("download failed " + url)


def linux_vulkan(tmp, o):
    """A folder with the RADV driver when the runner has none: downloaded packages, nothing installed."""
    import glob, shutil
    have = [x for d in ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d") for x in glob.glob(d + "/radeon*")]
    o["icd"] = have
    if have and shutil.which("ldconfig") and "libvulkan.so.1" in subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout:
        return {}
    d = tmp / "debs"; d.mkdir(exist_ok=True); r = subprocess.run("apt-get download $(apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks --no-replaces --no-enhances mesa-vulkan-drivers libvulkan1 | grep '^[a-z]' | grep -v -E '^(libc6|libgcc-s1|libstdc|gcc-|perl|debconf|dpkg|bash|coreutils)' | sort -u)", shell=True, cwd=d, capture_output=True, text=True); o["apt"] = [r.returncode, (r.stdout + r.stderr)[-600:]]
    for x in d.glob("*.deb"): subprocess.run(["dpkg", "-x", str(x), str(tmp / "root")])
    icd = next(iter(glob.glob(str(tmp / "root/usr/share/vulkan/icd.d/radeon*x86_64*")) + glob.glob(str(tmp / "root/usr/share/vulkan/icd.d/radeon*"))), None); o["icd_used"] = icd
    if not icd: return {}
    j = json.loads(Path(icd).read_text()); lib = tmp / "root/usr/lib/x86_64-linux-gnu"; j["ICD"]["library_path"] = str(lib / Path(j["ICD"]["library_path"]).name); Path(icd).write_text(json.dumps(j))
    return {"VK_ICD_FILENAMES": icd, "VK_DRIVER_FILES": icd, "LD_LIBRARY_PATH": str(lib)}


def sysfs():
    import glob
    return {x: Path(x).read_text().strip() if os.access(x, os.R_OK) else None for x in glob.glob("/sys/class/drm/card*/device/mem_info_*_total") + glob.glob("/sys/module/ttm/parameters/p*") + glob.glob("/sys/module/amdgpu/parameters/gttsize")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--rounds", default="1"); ap.add_argument("--pkgs", default="vulkan"); A, _ = ap.parse_known_args()
    o = {"state": A.state, "pk": {}}
    if A.state == "merge":
        o["_skipped"] = "same change as the head"; A.out.write_text(json.dumps(o), encoding="utf-8"); return 0
    try:
        import shutil, tarfile
        tmp = Path(os.environ.get("RUNNER_TEMP") or ".").resolve() / "single_model"; tmp.mkdir(parents=True, exist_ok=True); m = tmp / "Qwen3-0.6B-Q4_K_M.gguf"
        if not m.exists():
            get(MODEL, tmp / "m0"); b = bytearray((tmp / "m0").read_bytes()); k = b"qwen3.context_length"; i = b.index(k) + len(k); assert struct.unpack_from("<I", b, i)[0] == 4; o["declared"] = struct.unpack_from("<I", b, i + 4)[0]; struct.pack_into("<I", b, i + 4, 1048576); m.write_bytes(b)
        py = tmp / "venv" / ("Scripts/python.exe" if WIN else "bin/python"); back = A.checkout.resolve() / "studio" / "backend"
        if not py.exists():
            r = subprocess.run([sys.executable, "-m", "venv", str(tmp / "venv")], capture_output=True, text=True); o["venv"] = [r.returncode, r.stderr[-300:]]
            r = subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(back / "requirements" / "studio.txt"), "python-multipart", "psutil", "httpx", "numpy<3"], capture_output=True, text=True); o["pip"] = [r.returncode, r.stderr[-300:]]
        o["mem"] = open("/proc/meminfo").read()[:120] if not WIN else None; o["sysfs"] = sysfs() if not WIN else None
        for pkg in A.pkgs.split(","):
            R = o["pk"][pkg] = {}; d = tmp / ("bin_" + pkg)
            if not d.exists():
                z = tmp / ("p_" + pkg); get(URL % ("windows" if WIN else "linux", pkg, "zip" if WIN else "tar.gz"), z)
                zipfile.ZipFile(z).extractall(d) if WIN else tarfile.open(z).extractall(d)
            exe = next(x for x in d.rglob("llama-server" + (".exe" if WIN else "")) if x.is_file()); c = tmp / "child.py"; c.write_text(CHILD, encoding="utf-8"); f = tmp / f"{A.state}_{pkg}.json"
            e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_", "UNSLOTH_", "PYTHONPATH"))}; e.update(LLAMA_SERVER_PATH=str(exe), UNSLOTH_STUDIO_HOME=str(tmp / f"home_{A.state}_{pkg}"), PYTHONUTF8="1", HF_HUB_OFFLINE="1")
            if pkg == "vulkan" and not WIN: x = linux_vulkan(tmp, o); x = {**x, "LD_LIBRARY_PATH": x["LD_LIBRARY_PATH"] + ":" + e.get("LD_LIBRARY_PATH", "")} if x else x; e.update(x)
            r = subprocess.run([str(exe), "--list-devices"], env=e, capture_output=True, text=True, errors="replace", timeout=120); R["devices"] = (r.stdout + r.stderr)[-500:]
            p = subprocess.run([str(py), "-X", "utf8", str(c), str(m), str(exe), str(f), A.rounds], cwd=back, env=e, capture_output=True, text=True, errors="replace", timeout=1500)
            R["exit"], R["tail"] = p.returncode, (p.stdout + p.stderr)[-1500:]; R.update(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else None
            R["lines"] = [x for x in R.get("lines", []) if re.search(r"Windows|GGUF size|ROCm|Prompt cache|retry|crash|halv|context|unsized|limit", x)][:60]
            A.out.write_text(json.dumps(o, indent=1), encoding="utf-8")
    except BaseException:  # noqa: BLE001
        o["error"] = traceback.format_exc()[-1500:]
    A.out.write_text(json.dumps(o, indent=1), encoding="utf-8"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
