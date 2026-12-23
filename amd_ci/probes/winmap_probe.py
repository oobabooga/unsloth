#!/usr/bin/env python3
"""Windows: does sd.cpp's --mmap let a GPU render live with less memory than its weights? Vulkan build of Studio's pin, Radeon 8060S.
Each sd-cli runs in a job object. commit = a limit on committed memory below the weights; ws = a hard limit on resident pages below the weights (mapped pages have to be dropped)."""
import argparse, ctypes as C, ctypes.wintypes as WT, hashlib, json, os, re, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args()
out = Path(a.out).resolve(); W = Path(os.environ["RUNNER_TEMP"]).resolve() / "winmap"; W.mkdir(parents=True, exist_ok=True); keep = W / "result.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": [], "error": "base state left no result"})); sys.exit(0)
K = C.WinDLL("kernel32", use_last_error=True); SZ = C.c_size_t
class Basic(C.Structure): _fields_ = [("t1", C.c_int64), ("t2", C.c_int64), ("LimitFlags", WT.DWORD), ("MinWS", SZ), ("MaxWS", SZ), ("ActiveProcessLimit", WT.DWORD), ("Affinity", SZ), ("Priority", WT.DWORD), ("Scheduling", WT.DWORD)]
class IO(C.Structure): _fields_ = [(f"i{i}", C.c_uint64) for i in range(6)]
class Ext(C.Structure): _fields_ = [("Basic", Basic), ("Io", IO), ("ProcessMemoryLimit", SZ), ("JobMemoryLimit", SZ), ("PeakProcess", SZ), ("PeakJob", SZ)]
class PMC(C.Structure): _fields_ = [("cb", WT.DWORD), ("faults", WT.DWORD)] + [(n, SZ) for n in ("peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile", "private")]
class MS(C.Structure): _fields_ = [("n", WT.DWORD), ("load", WT.DWORD)] + [(n, C.c_uint64) for n in ("total", "avail", "tpf", "apf", "tv", "av", "ax")]
K.CreateJobObjectW.restype = WT.HANDLE; K.AssignProcessToJobObject.argtypes = [WT.HANDLE, WT.HANDLE]; K.SetInformationJobObject.argtypes = [WT.HANDLE, C.c_int, C.c_void_p, WT.DWORD]; K.QueryInformationJobObject.argtypes = [WT.HANDLE, C.c_int, C.c_void_p, WT.DWORD, C.c_void_p]; K.K32GetProcessMemoryInfo.argtypes = [WT.HANDLE, C.c_void_p, WT.DWORD]; K.CloseHandle.argtypes = [WT.HANDLE]
def ms(): m = MS(); m.n = C.sizeof(m); K.GlobalMemoryStatusEx(C.byref(m)); return m
G = 2**30; r = {"runs": [], "ram": [round(ms().total / G, 1), round(ms().avail / G, 1), round(ms().tpf / G, 1)]}
def get(u, d):
    if not d.exists(): urllib.request.urlretrieve(u, str(d) + ".part"); os.replace(str(d) + ".part", d)
    return d
def run(name, n, extra=(), commit=0, ws=0):
    o = out.parent / f"{name}{n}.png"; c = [str(EXE), "--mode", "img_gen", "--diffusion-model", str(F["dit"]), "--llm", str(F["llm"]), "--vae", str(F["vae"]), "-p", "a red fox sitting in fresh snow at dawn, detailed fur, 35mm photo", "--cfg-scale", "1", "--steps", "4", "-W", "768", "-H", "768", "--seed", "42", "--rng", "cpu", "-o", str(o), "--offload-to-cpu", "--diffusion-fa", "-v", *extra]
    j = K.CreateJobObjectW(None, None); e = Ext(); e.Basic.LimitFlags = 0x2000   # kill on close
    if commit: e.Basic.LimitFlags |= 0x100; e.ProcessMemoryLimit = int(commit * G)
    if ws: e.Basic.LimitFlags |= 0x1; e.Basic.MinWS = 64 << 20; e.Basic.MaxWS = int(ws * G)
    ok = K.SetInformationJobObject(j, 9, C.byref(e), C.sizeof(e)); err = C.get_last_error(); t = time.time(); lf = out.parent / f"{name}{n}.log"
    with open(lf, "wb") as f:
        q = subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, creationflags=0x4, cwd=str(EXE.parent))   # suspended: the limit holds from the first page
        a_ok = K.AssignProcessToJobObject(j, int(q._handle)); C.WinDLL("ntdll").NtResumeProcess(WT.HANDLE(int(q._handle))); m = PMC(); m.cb = C.sizeof(m); pk = dict(ws=0, private=0); low = 1e9
        while q.poll() is None:
            if K.K32GetProcessMemoryInfo(int(q._handle), C.byref(m), m.cb): pk["ws"] = max(pk["ws"], m.ws); pk["private"] = max(pk["private"], m.private); pk["faults"] = m.faults
            low = min(low, ms().avail / G); time.sleep(.2)
            if time.time() - t > 900: q.kill()
    K.QueryInformationJobObject(j, 9, C.byref(e), C.sizeof(e), None); K.CloseHandle(j); x = lf.read_text(errors="replace")
    d = dict(name=name, n=n, rc=q.returncode, s=round(time.time() - t, 1), ok=q.returncode == 0 and o.exists(), limit=[commit, ws], limit_set=[bool(ok), err if not ok else 0, bool(a_ok)], peak_commit=round(e.PeakProcess / G, 2), peak_ws=round(pk["ws"] / G, 2), peak_private=round(pk["private"] / G, 2), faults=pk.get("faults"), low_avail=round(low, 1), sampling=re.findall(r"sampling completed, taking ([\d.]+)s", x), mapped=len(re.findall(r"using mmap for", x)), sha=hashlib.sha256(o.read_bytes()).hexdigest()[:16] if o.exists() else None, tail="" if q.returncode == 0 else x[-700:])
    r["runs"].append(d); print("Z WIN", json.dumps(d), flush=True); keep.write_text(json.dumps(r)); out.write_text(json.dumps(r))
try:
    z = get("https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-ub8ee94c/sd-master-982-0518b34-ub8ee94c-bin-win-vulkan-x64.zip", W / "sd.zip"); assert hashlib.sha256(z.read_bytes()).hexdigest() == "9759ab999d517f8ba1d6abc6c21f0d31f0a5b4e2b6b2bcfca960342b670ca258"; zipfile.ZipFile(z).extractall(W / "sd"); EXE = next((W / "sd").rglob("sd-cli.exe"))
    H = "https://huggingface.co/"; F = {k: get(H + v, W / v.split("/")[-1]) for k, v in json.loads((Path(__file__).resolve().parent / "winmap.json").read_text()).items()}; r["weights"] = {k: round(v.stat().st_size / G, 2) for k, v in F.items()}; tot = sum(r["weights"].values()); print("Z WIN", r["ram"], r["weights"], flush=True); lim = round(tot * .8, 1)
    run("warm", 0)
    for n in (0, 1): run("plain", n); run("mmap", n, ["--mmap"])
    run("plain_commit", 0, commit=lim); run("mmap_commit", 0, ["--mmap"], commit=lim); run("mmap_ws", 0, ["--mmap"], ws=1.5); run("plain_ws", 0, ws=1.5)
except Exception: r["error"] = traceback.format_exc()[-1500:]; print(r["error"], flush=True)  # noqa: BLE001
keep.write_text(json.dumps(r)); out.write_text(json.dumps(r))
