"""klein_mmap_win.py OUT : Windows, FLUX.3 klein Q4_K_M on the GPU with all weights offloaded, sd-cli with and without --mmap: once free, once with a memory limit between the two peaks just measured.
Standard library only; about 5 minutes, stops itself after LIMIT_MIN (10). Uses models already in the Hugging Face cache and downloads none (one sd.cpp build, about 180 MB, is fetched). Lines "Z ..."."""
import ctypes as C, ctypes.wintypes as WT, hashlib, importlib.util, json, os, re, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
O = Path(sys.argv[1]).resolve(); O.mkdir(parents=True, exist_ok=True); T0 = time.time(); END = T0 + 60 * float(os.environ.get("LIMIT_MIN", 10)); G = 2**30; ACC = os.environ.get("ACC", "cuda13")
REL = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-ub8ee94c/"; NAME = f"sd-master-982-0518b34-ub8ee94c-bin-win-{ACC}-x64.zip"
SHA = {"cuda13": "b864280338d67d6ad310a499cdf40a9b5929f554fa2336add324656b2381e291", "cuda12": "a830369edd124d95dfa92555e534495d96f4c57bcca4fac87a232dba29bfc9f3", "vulkan": "9759ab999d517f8ba1d6abc6c21f0d31f0a5b4e2b6b2bcfca960342b670ca258"}[ACC]
hub = [Path(p) for p in (os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and os.path.join(os.environ["HF_HOME"], "hub"), Path.home() / ".cache/huggingface/hub") if p]
def find(*c):
    for repo, f in c:
        for h in hub:
            for p in sorted(h.glob(f"models--{repo.replace('/', '--')}/snapshots/*/{f}")): return str(p)
    print("Z NOT RUN: not on this PC:", c, flush=True); sys.exit(0)
F = {"dit": find(("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/flux-3-image-klein-base-GGUF", "flux-3-image-klein-base-Q4_K_M.gguf")), "llm": find(("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf")), "vae": find(("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"))}
K = C.WinDLL("kernel32", use_last_error=True); SZ = C.c_size_t
class Basic(C.Structure): _fields_ = [("t1", C.c_int64), ("t2", C.c_int64), ("LimitFlags", WT.DWORD), ("MinWS", SZ), ("MaxWS", SZ), ("Active", WT.DWORD), ("Affinity", SZ), ("Priority", WT.DWORD), ("Sched", WT.DWORD)]
class IO(C.Structure): _fields_ = [(f"i{i}", C.c_uint64) for i in range(6)]
class Ext(C.Structure): _fields_ = [("Basic", Basic), ("Io", IO), ("ProcessMemoryLimit", SZ), ("JobMemoryLimit", SZ), ("PeakProcess", SZ), ("PeakJob", SZ)]
class PMC(C.Structure): _fields_ = [("cb", WT.DWORD), ("faults", WT.DWORD)] + [(n, SZ) for n in ("peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile", "private")]
class MS(C.Structure): _fields_ = [("n", WT.DWORD), ("load", WT.DWORD)] + [(n, C.c_uint64) for n in ("total", "avail", "tpf", "apf", "tv", "av", "ax")]
K.CreateJobObjectW.restype = WT.HANDLE; K.AssignProcessToJobObject.argtypes = [WT.HANDLE, WT.HANDLE]; K.SetInformationJobObject.argtypes = [WT.HANDLE, C.c_int, C.c_void_p, WT.DWORD]; K.QueryInformationJobObject.argtypes = [WT.HANDLE, C.c_int, C.c_void_p, WT.DWORD, C.c_void_p]; K.K32GetProcessMemoryInfo.argtypes = [WT.HANDLE, C.c_void_p, WT.DWORD]; K.CloseHandle.argtypes = [WT.HANDLE]
def ms(): m = MS(); m.n = C.sizeof(m); K.GlobalMemoryStatusEx(C.byref(m)); return m
z = O / NAME; urllib.request.urlretrieve(REL + NAME, z); h = hashlib.sha256(z.read_bytes()).hexdigest()
if h != SHA: sys.exit(f"Z VOID: the build has another checksum {h}")
zipfile.ZipFile(z).extractall(O / "sd"); EXE = next((O / "sd").rglob("sd-cli.exe")); env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"))}
sp = importlib.util.find_spec("torch")   # the CUDA run-time DLLs Studio also takes from torch
if sp and sp.origin: env["PATH"] = str(Path(sp.origin).parent / "lib") + os.pathsep + env.get("PATH", "")
dev = subprocess.run([str(EXE), "--list-devices"], capture_output=True, text=True, errors="replace", env=env, cwd=EXE.parent); dl = (dev.stdout + dev.stderr).strip(); print("Z DEVICES", dl.replace("\n", " / ")[-400:], flush=True)
if ("CUDA" if ACC != "vulkan" else "Vulkan") not in dl: sys.exit("Z VOID: this build finds no GPU (its CUDA DLLs come from the torch of the Python that runs this script)")
W = round(sum(os.path.getsize(p) for p in F.values()) / G, 2); print("Z HOST RAM", round(ms().total / G, 1), "free", round(ms().avail / G, 1), "| weights GiB", W, "|", Path(F["dit"]).name, flush=True); R = {}
def run(name, extra=(), limit=0.0):
    if time.time() > END - 20: print("Z SKIP", name, "time limit", flush=True); return
    o = O / f"{name}.png"; c = [str(EXE), "--mode", "img_gen", "--diffusion-model", F["dit"], "--llm", F["llm"], "--vae", F["vae"], "-p", "a red fox sitting in fresh snow at dawn, detailed fur, 35mm photo", "--cfg-scale", "1", "--steps", "8", "-W", "1024", "-H", "1024", "--seed", "42", "--rng", "cpu", "-o", str(o), "--offload-to-cpu", "--diffusion-fa", "-v", *extra]
    j = K.CreateJobObjectW(None, None); e = Ext(); e.Basic.LimitFlags = 0x2000
    if limit: e.Basic.LimitFlags |= 0x100; e.ProcessMemoryLimit = int(limit * G)
    ok = K.SetInformationJobObject(j, 9, C.byref(e), C.sizeof(e)); t = time.time(); lf = O / f"{name}.log"; pk = dict(ws=0, private=0)
    with open(lf, "wb") as f:
        q = subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, creationflags=0x4, cwd=EXE.parent, env=env); a = K.AssignProcessToJobObject(j, int(q._handle)); C.WinDLL("ntdll").NtResumeProcess(WT.HANDLE(int(q._handle))); m = PMC(); m.cb = C.sizeof(m)
        while q.poll() is None:
            if K.K32GetProcessMemoryInfo(int(q._handle), C.byref(m), m.cb): pk["ws"] = max(pk["ws"], m.ws); pk["private"] = max(pk["private"], m.private)
            time.sleep(.1)
            if time.time() > END: q.kill()
    K.QueryInformationJobObject(j, 9, C.byref(e), C.sizeof(e), None); K.CloseHandle(j); x = lf.read_text(errors="replace")
    R[name] = dict(name=name, rc=q.returncode, ok=q.returncode == 0 and o.exists(), s=round(time.time() - t, 1), sampling=[float(v) for v in re.findall(r"sampling completed, taking ([\d.]+)s", x)], limit=limit, limit_set=bool(ok and a), peak_commit=round(e.PeakProcess / G, 2), peak_ws=round(pk["ws"] / G, 2), mapped=len(re.findall("using mmap for", x)), sha=hashlib.sha256(o.read_bytes()).hexdigest()[:16] if o.exists() else None)
    print("Z RUN", json.dumps(R[name]), "" if q.returncode == 0 else "| " + x[-500:].replace("\n", " / "), flush=True)
run("warm"); run("plain"); run("mmap", ["--mmap"])
if all(R.get(k, {}).get("ok") for k in ("plain", "mmap")):
    p, m = R["plain"]["peak_commit"], R["mmap"]["peak_commit"]; lim = round((p + m) / 2, 1)
    if p - m < 1: print("Z NOTE --mmap saves less than 1 GiB of committed memory here", p, m, flush=True)
    else: run("plain_limit", limit=lim); run("mmap_limit", ["--mmap"], limit=lim)
(O / "out.json").write_text(json.dumps(R, indent=1)); v = R.get("plain_limit"), R.get("mmap_limit")
print("Z VERDICT", "limit run missing" if None in v else f"under {v[0]['limit']} GiB: plain {'renders' if v[0]['ok'] else 'fails'}, --mmap {'renders' if v[1]['ok'] else 'fails'}; same picture {len({r['sha'] for r in R.values() if r['sha']}) == 1}", "| %.1f min" % ((time.time() - T0) / 60), flush=True)
