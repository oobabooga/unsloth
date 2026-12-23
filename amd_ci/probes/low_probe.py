#!/usr/bin/env python3
"""Studio's image engine (FLUX.3 klein, Vulkan) with less memory than its weights: main against main + the change (probes/low/pinab.py, real Studio backend).
Every process of the limited run may own at most LIM GiB: Windows by a job object (committed memory), Linux by RLIMIT_DATA. Studio's own reading of free RAM is set to the same number."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args(); LIM = 7.5
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "low"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"; H = Path(__file__).resolve().parent / "low"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": [], "error": "base state left no result"})); sys.exit(0)
def limited(cmd, env):
    if os.name != "nt":
        import resource
        return subprocess.run(cmd, env=env, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_DATA, (int(LIM * 2**30),) * 2)).returncode
    import ctypes as C, ctypes.wintypes as WT
    K = C.WinDLL("kernel32", use_last_error=True); SZ = C.c_size_t
    class Basic(C.Structure): _fields_ = [("t1", C.c_int64), ("t2", C.c_int64), ("LimitFlags", WT.DWORD), ("MinWS", SZ), ("MaxWS", SZ), ("Active", WT.DWORD), ("Affinity", SZ), ("Priority", WT.DWORD), ("Sched", WT.DWORD)]
    class IO(C.Structure): _fields_ = [(f"i{i}", C.c_uint64) for i in range(6)]
    class Ext(C.Structure): _fields_ = [("Basic", Basic), ("Io", IO), ("ProcessMemoryLimit", SZ), ("JobMemoryLimit", SZ), ("PeakProcess", SZ), ("PeakJob", SZ)]
    K.CreateJobObjectW.restype = WT.HANDLE; K.AssignProcessToJobObject.argtypes = [WT.HANDLE, WT.HANDLE]; K.SetInformationJobObject.argtypes = [WT.HANDLE, C.c_int, C.c_void_p, WT.DWORD]
    j = K.CreateJobObjectW(None, None); e = Ext(); e.Basic.LimitFlags = 0x100; e.ProcessMemoryLimit = int(LIM * 2**30)
    assert K.SetInformationJobObject(j, 9, C.byref(e), C.sizeof(e)), C.get_last_error()
    q = subprocess.Popen(cmd, env=env, creationflags=0x4); assert K.AssignProcessToJobObject(j, int(q._handle)), C.get_last_error(); C.WinDLL("ntdll").NtResumeProcess(WT.HANDLE(int(q._handle))); return q.wait()
r = {"rc": [], "runs": [], "psnr": {}}
for name, order, low in (("free", "ABBA", False), ("limited", "AB", True)):
    art = out.parent / "low" / name; env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
    env.update(ACC="vulkan", CELLS="klein3", SET="klein3.px=1024;klein3.steps=8;klein3.ngens=2", ORDER=order, BUDGET_MIN="60", BASE_SHA="727024e98f39a114e23fe983c874d38b431ff12e", W=str(share / "work"), ART=str(art), PYTHONUTF8="1")
    if low: env["UNSLOTH_DIFFUSION_HOST_RAM_LIMIT_MIB"] = str(int(LIM * 1024))
    cmd = [sys.executable, "-u", str(H / "pinab.py"), "run"]; r["rc"].append(limited(cmd, env) if low else subprocess.run(cmd, env=env).returncode); f = art / "results.jsonl"
    r["runs"] += [dict(json.loads(x), cell=name) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []; r["psnr"][name] = (art / "psnr.json").read_text() if (art / "psnr.json").exists() else None
    keep.write_text(json.dumps(r)); out.write_text(json.dumps(r))
