"""Windows host monitor for the Qwen BF16 spread repro: every --every s, one JSON line with system memory
(GlobalMemoryStatusEx), the standby / modified page lists and GPU adapter dedicated / shared usage (typeperf, one
sample), and amd-smi metric (clocks / power / temperature / usage) when it answers. Stdlib only. Observes only."""
import argparse, ctypes, json, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=float, default=10.0)
ap.add_argument("--hours", type=float, default=6.0)
a = ap.parse_args()


class MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem():
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    g = 1 << 30
    return {"load_pct": m.dwMemoryLoad, "total_gib": round(m.ullTotalPhys / g, 2), "avail_gib": round(m.ullAvailPhys / g, 2),
            "commit_avail_gib": round(m.ullAvailPageFile / g, 2)}


COUNTERS = [r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Adapter Memory(*)\Shared Usage",
            r"\Memory\Standby Cache Normal Priority Bytes", r"\Memory\Standby Cache Reserve Bytes",
            r"\Memory\Modified Page List Bytes", r"\Memory\Available MBytes", r"\Memory\Pages/sec",
            r"\GPU Engine(*engtype_3D)\Utilization Percentage", r"\GPU Engine(*engtype_Compute*)\Utilization Percentage"]


def counters():
    try:
        p = subprocess.run(["typeperf", *COUNTERS, "-sc", "1"], capture_output=True, text=True, timeout=60)
        lines = [l for l in p.stdout.splitlines() if l.startswith('"')]
        if len(lines) >= 2:
            hdr = [h.strip('"') for h in lines[0].split('","')]
            val = [v.strip('"') for v in lines[1].split('","')]
            out = {}
            for h, v in zip(hdr[1:], val[1:]):
                try:
                    fv = float(v)
                except ValueError:
                    continue
                if fv == 0 and "Engine" in h:
                    continue
                out[h.split("\\", 3)[-1][:140]] = round(fv, 2)
            return out
        return {"err": (p.stderr or p.stdout)[-300:]}
    except Exception as e:  # noqa
        return {"err": repr(e)[:300]}


def smi():
    try:
        p = subprocess.run(["amd-smi", "metric", "--json"], capture_output=True, text=True, timeout=60)
        return json.loads(p.stdout) if p.stdout.strip().startswith(("[", "{")) else {"rc": p.returncode, "out": (p.stdout + p.stderr)[-400:]}
    except Exception as e:  # noqa
        return {"err": repr(e)[:300]}


end = time.time() + a.hours * 3600
os.makedirs(os.path.dirname(a.out), exist_ok=True)
n = 0
while time.time() < end:
    rec = {"t": time.time(), "mem": mem(), "ctr": counters()}
    if n % 3 == 0:
        rec["smi"] = smi()
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    n += 1
    time.sleep(a.every)
