"""Background host/GPU sampler for the Windows gfx1151 H3 video variance study.

Every PERIOD seconds: Windows PDH counters (GPU adapter / per-process GPU memory split into dedicated and shared,
GPU engine utilisation, memory lists, CPU utility / performance / frequency, thermal zones) through Get-Counter,
plus one amd-smi metric read (clocks / power / temperature) when amd-smi answers within its timeout.
Writes JSON lines to OUT. Exits after MAX_S seconds or when STOP_FILE appears.
"""

import json
import os
import subprocess
import sys
import time

OUT = sys.argv[1]
MAX_S = float(sys.argv[2]) if len(sys.argv) > 2 else 6 * 3600
PERIOD = float(os.environ.get("H3V_SAMPLE_S", "10"))
STOP_FILE = OUT + ".stop"

COUNTERS = [
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\GPU Process Memory(*)\Dedicated Usage",
    r"\GPU Process Memory(*)\Shared Usage",
    r"\GPU Process Memory(*)\Local Usage",
    r"\GPU Process Memory(*)\Non Local Usage",
    r"\GPU Engine(*engtype_3D)\Utilization Percentage",
    r"\GPU Engine(*engtype_Compute*)\Utilization Percentage",
    r"\Memory\Available MBytes",
    r"\Memory\Free & Zero Page List Bytes",
    r"\Memory\Standby Cache Normal Priority Bytes",
    r"\Memory\Standby Cache Reserve Bytes",
    r"\Memory\Standby Cache Core Bytes",
    r"\Memory\Modified Page List Bytes",
    r"\Memory\Committed Bytes",
    r"\Memory\Pages/sec",
    r"\Processor Information(_Total)\% Processor Utility",
    r"\Processor Information(_Total)\% Processor Performance",
    r"\Processor Information(_Total)\Processor Frequency",
    r"\Thermal Zone Information(*)\Temperature",
    r"\Thermal Zone Information(*)\% Passive Limit",
]

PS = (
    "$ErrorActionPreference='SilentlyContinue';"
    "$c=@(" + ",".join("'" + c + "'" for c in COUNTERS) + ");"
    "(Get-Counter -Counter $c -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples |"
    " ForEach-Object { $_.Path + '|' + $_.CookedValue }"
)


def pdh():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", PS],
            capture_output = True, text = True, timeout = 60,
        )
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    out = {}
    for line in r.stdout.splitlines():
        if "|" not in line:
            continue
        k, v = line.rsplit("|", 1)
        try:
            v = float(v)
        except ValueError:
            continue
        if v == 0 and ("gpu engine" in k.lower()):
            continue  # thousands of idle engine instances
        out[k.strip().lower()] = v
    return out


_SMI = {"ok": None}


def smi():
    if _SMI["ok"] is False:
        return None
    try:
        r = subprocess.run(
            ["amd-smi", "metric", "-g", "0", "--json"],
            capture_output = True, text = True, timeout = 25,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        txt = (r.stdout or "").strip()
        if r.returncode != 0 or not txt:
            _SMI["fails"] = _SMI.get("fails", 0) + 1
            if _SMI["fails"] >= 3:
                _SMI["ok"] = False
            return {"rc": r.returncode, "err": (r.stderr or "")[-300:]}
        _SMI["ok"] = True
        try:
            return json.loads(txt)
        except ValueError:
            return {"raw": txt[-4000:]}
    except Exception as e:  # noqa: BLE001
        _SMI["fails"] = _SMI.get("fails", 0) + 1
        if _SMI["fails"] >= 3:
            _SMI["ok"] = False
        return {"error": repr(e)}


def procs():
    # every process with its cumulative CPU seconds and working set: deltas between samples give the CPU hogs
    ps = (
        "Get-Process | ForEach-Object { [string]$_.Id + '|' + $_.ProcessName + '|' + [string][math]::Round($_.CPU, 1)"
        " + '|' + [string][math]::Round($_.WorkingSet64 / 1MB) + '|' + [string]$_.StartTime.ToString('HH:mm:ss') }"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                           capture_output = True, text = True, timeout = 60)
        return [ln for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as e:  # noqa: BLE001
        return [repr(e)]


def main():
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok = True)
    t0 = time.time()
    i = 0
    with open(OUT, "a", encoding = "utf-8") as fh:
        while time.time() - t0 < MAX_S and not os.path.exists(STOP_FILE):
            ts = time.time()
            rec = {"t": ts, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)), "pdh": pdh()}
            if i % 3 == 0:
                rec["smi"] = smi()
            if i % 3 == 0:
                rec["procs"] = procs()
            if i % 30 == 0:
                try:
                    rec["powercfg"] = subprocess.run(["powercfg", "/getactivescheme"], capture_output = True,
                                                     text = True, timeout = 20).stdout.strip()
                except Exception as e:  # noqa: BLE001
                    rec["powercfg"] = repr(e)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            i += 1
            time.sleep(max(0.0, PERIOD - (time.time() - ts)))


if __name__ == "__main__":
    main()
