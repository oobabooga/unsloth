#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_v.py --work DIR: which part of the new scalar attention shader (row 603) crashes the compiler of AMD's Windows driver? No models. Each variant and shape in its own process.
Control: 'today' has to compile, 'v7' has to crash (run 51444083720), or the answer is VOID."""
import argparse, glob, json, os, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=1); a = ap.parse_args(); W = a.work.replace("\\", "/"); O = W + "/out"; os.makedirs(O, exist_ok=True); os.makedirs(W + "/dl", exist_ok=True); R = {}; T0 = time.time()
def log(*x): print("%6.0f" % (time.time() - T0), *x, flush=True)
V_ = "1.4.363.1"; I = W + "/dl/sdk.exe"
for i in range(6):
    try:
        with urllib.request.urlopen(urllib.request.Request("https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (V_, V_), headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(I, "wb") as o:
            for b in iter(lambda: r.read(16 << 20), b""): o.write(b)
        break
    except Exception as e: log("retry", repr(e)[:200]); time.sleep(10)
VK = W.replace("/", "\\") + "\\vksdk"; subprocess.run([I, "--root", VK, "--accept-licenses", "--default-answer", "--confirm-command", "install"], capture_output=True)
pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"); ip = subprocess.run([pf + r"\Microsoft Visual Studio\Installer\vswhere.exe", "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
vc = (ip or pf + r"\Microsoft Visual Studio\2022\BuildTools") + r"\VC\Auxiliary\Build\vcvars64.bat"
for l in subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout.splitlines():
    if "=" in l: k_, v_ = l.split("=", 1); os.environ[k_] = v_
E = W + "/pipe.exe"; p = subprocess.run(["cl", "/nologo", "/EHsc", "/std:c++20", "/O2", "/I" + VK + "\\Include", H + "/pipe.cpp", "/Fe:" + E, "/Fo:" + W + "/pipe.obj", "/link", VK + "\\Lib\\vulkan-1.lib"], capture_output=True, text=True); log("cl", p.returncode, p.stdout[-1500:] if p.returncode else "")
if p.returncode: sys.exit(3)
SH = {"512 wide, batch": (64, "256 16 32 512 512 0 8 4 64 0", 3), "256 wide, batch": (64, "256 16 32 256 256 0 8 4 64 0", 3), "512 wide, 4 to 63 rows": (64, "256 8 32 512 512 0 8 4 64 0", 2), "512 wide, one row": (32, "64 1 64 512 512 0 8 1 32 0", 2), "128 wide, batch": (32, "64 16 32 128 128 0 8 2 32 0", 35)}
for f in sorted(glob.glob(H + "/spv/*.spv")):
    n = os.path.basename(f)[:-4]; R[n] = {}
    for s, (sg, pre, fl) in SH.items():
        a0 = time.time(); fl2 = fl if n == "today" else fl + 16384
        try: p = subprocess.run([E, f, str(sg)] + pre.split() + [str(fl2)] + "0 1 1 2 2 0 1 16".split(), capture_output=True, text=True, timeout=180); R[n][s] = p.stdout.strip().split(", AMD")[0] if p.returncode == 0 else "CRASH 0x%X" % (p.returncode & 0xFFFFFFFF) if p.returncode not in (2, 3) else p.stdout.strip()[:120]
        except subprocess.TimeoutExpired: R[n][s] = "more than 180 s"
    log("%-24s" % n, " | ".join("%s: %s" % x for x in R[n].items())); json.dump(R, open(O + "/summary.json", "w"), indent=1)
b = "512 wide, batch"; print("CONTROL", "ok" if R["today"][b].startswith("OK") and R["v7"][b].startswith("CRASH") else "VOID: today %s, v7 %s" % (R["today"][b], R["v7"][b])); print("RUN_A DONE")
