"""Windows host monitor for the H3 video bimodality experiment.

Every ~20 s appends one JSON line: memory lists (free / standby / modified, commit), CPU total, GPU adapter
memory (dedicated / shared), per-process GPU memory and GPU engine utilisation summed per pid, and processes
above 5% CPU. Every ~120 s also an amd-smi metric snapshot (clocks / power) if amd-smi answers.
argv: <out.jsonl> [stop_file]. Exits when stop_file exists or after 5 h.
"""

import json
import os
import re
import subprocess
import sys
import time

OUT = sys.argv[1]
STOP = sys.argv[2] if len(sys.argv) > 2 else OUT + ".stop"
COUNTERS = [
    r"\Memory\Available MBytes",
    r"\Memory\Free & Zero Page List Bytes",
    r"\Memory\Standby Cache Normal Priority Bytes",
    r"\Memory\Standby Cache Reserve Bytes",
    r"\Memory\Standby Cache Core Bytes",
    r"\Memory\Modified Page List Bytes",
    r"\Memory\Committed Bytes",
    r"\Memory\Commit Limit",
    r"\Memory\Pages Input/sec",
    r"\Memory\Page Reads/sec",
    r"\Memory\Pages Output/sec",
    r"\Processor(_Total)\% Processor Time",
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\GPU Process Memory(*)\Dedicated Usage",
    r"\GPU Process Memory(*)\Shared Usage",
    r"\GPU Engine(*)\Utilization Percentage",
    r"\GPU Local Adapter Memory(*)\Local Usage",
    r"\GPU Non Local Adapter Memory(*)\Non Local Usage",
    r"\Process(*)\% Processor Time",
    r"\Process(*)\Working Set",
]
PS = ("$c = @(" + ",".join("'" + c.replace("'", "''") + "'" for c in COUNTERS) + "); "
      "(Get-Counter -Counter $c -ErrorAction SilentlyContinue).CounterSamples | "
      "Where-Object { $_.CookedValue -ne 0 } | ForEach-Object { \"$($_.Path)`t$($_.CookedValue)\" }")


def sample() -> dict:
    rec: dict = {"t": round(time.time(), 1)}
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command", PS], capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = 60)
    except Exception as exc:  # noqa: BLE001
        rec["err"] = repr(exc)[:300]
        return rec
    mem, gpu_eng, gpu_pmem, procs, ws, other = {}, {}, {}, {}, {}, {}
    for line in p.stdout.splitlines():
        if "\t" not in line:
            continue
        path, val = line.rsplit("\t", 1)
        try:
            v = float(val)
        except ValueError:
            continue
        lp = path.lower()
        if "\\memory\\" in lp:
            mem[path.split("\\")[-1]] = v
        elif "gpu engine(" in lp:
            m = re.search(r"pid_(\d+).*engtype_([a-z0-9 ]+)\)", lp)
            if m:
                k = f"{m.group(1)}:{m.group(2)}"
                gpu_eng[k] = round(gpu_eng.get(k, 0.0) + v, 1)
        elif "gpu process memory(" in lp:
            m = re.search(r"pid_(\d+)", lp)
            kind = "ded" if lp.endswith("dedicated usage") else "sh"
            if m:
                gpu_pmem[f"{m.group(1)}:{kind}"] = round(v / 2**20)
        elif "\\process(" in lp and lp.endswith("% processor time"):
            name = re.search(r"\\process\(([^)]*)\)", lp).group(1)
            if v > 5 and name not in ("_total", "idle"):
                procs[name] = round(v)
        elif "\\process(" in lp and lp.endswith("working set"):
            name = re.search(r"\\process\(([^)]*)\)", lp).group(1)
            if v > 2 * 2**30 and name != "_total":
                ws[name] = round(v / 2**20)
        else:
            other[path.split("\\\\")[-1][-90:]] = round(v / 2**20) if v > 2**20 else round(v, 1)
    rec.update(mem = mem, gpu_eng = gpu_eng, gpu_pmem_mib = gpu_pmem, cpu_procs = procs, ws_mib = ws,
               other = other)
    return rec


def amdsmi() -> dict:
    for args in (["amd-smi", "metric", "--json"], ["amd-smi", "metric"]):
        try:
            p = subprocess.run(args, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                               timeout = 40)
            return {"t": round(time.time(), 1), "amdsmi_args": args, "rc": p.returncode,
                    "amdsmi": (p.stdout or "")[:6000], "amdsmi_err": (p.stderr or "")[-400:]}
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)[:200]
    return {"t": round(time.time(), 1), "amdsmi_err": last}


def main() -> int:
    t0, last_smi = time.time(), 0.0
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok = True)
    while time.time() - t0 < 5 * 3600 and not os.path.exists(STOP):
        recs = [sample()]
        if time.time() - last_smi > 120:
            recs.append(amdsmi())
            last_smi = time.time()
        with open(OUT, "a", encoding = "utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        time.sleep(15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
