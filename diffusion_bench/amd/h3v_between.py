"""Between-cell actions for the H3 video bimodality experiment (Windows gfx1151).

argv: <cell tag>. Runs BEFORE the cell named. The action is keyed on the tag's kNpM suffix:
  p0  start the host monitor (cold: right after install / download)
  p1  nothing (after a Studio process only)
  p2  file-cache flood: write + read back FLOOD_GIB of a scratch file (kept until p3), like a reference-stack
      run reading its own ~50 GB of checkpoints through the cache
  p3  delete the flood file, then a GPU hold: another process allocates and touches 48 GiB on the GPU, exits
  p4  file-cache flood again, then purge the standby list (needs SeProfileSingleProcessPrivilege; if refused,
      p4 repeats p2); the flood file stays until p5
  p5  delete the flood file (after a Studio process: recovery check)
  end stop the monitor
Every call prints memory status before / after (GlobalMemoryStatusEx).
"""

import ctypes
import json
import os
import re
import subprocess
import sys
import time
from ctypes import wintypes

WORK = os.environ.get("AMD_CI_WORK") or os.path.abspath("h3v_work")
OUTD = os.path.join(WORK, "out", "h3v")
os.makedirs(OUTD, exist_ok = True)
MON = os.path.join(OUTD, "monitor.jsonl")
FLOOD = os.path.join(WORK, "h3v_flood.bin")
FLOOD_GIB = int(os.environ.get("H3V_FLOOD_GIB", "64"))
EVENTS = os.path.join(OUTD, "events.jsonl")


class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memstat() -> dict:
    try:
        m = MEMSTAT()
        m.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        g = 2**30
        return {"total_gib": round(m.ullTotalPhys / g, 2), "avail_gib": round(m.ullAvailPhys / g, 2),
                "commit_total_gib": round(m.ullTotalPageFile / g, 2),
                "commit_avail_gib": round(m.ullAvailPageFile / g, 2), "load": m.dwMemoryLoad}
    except Exception as exc:  # noqa: BLE001
        return {"err": repr(exc)[:200]}


def event(**kw) -> None:
    kw = {"t": round(time.time(), 1), **kw, "mem": memstat()}
    print(json.dumps(kw), flush = True)
    with open(EVENTS, "a", encoding = "utf-8") as f:
        f.write(json.dumps(kw) + "\n")


def start_monitor() -> None:
    mon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h3v_monitor.py")
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    log = open(os.path.join(OUTD, "monitor.log"), "a", encoding = "utf-8")
    p = subprocess.Popen([sys.executable, mon, MON, MON + ".stop"], stdout = log, stderr = subprocess.STDOUT,
                         stdin = subprocess.DEVNULL, creationflags = flags, close_fds = True)
    event(action = "monitor_started", pid = p.pid)


def flood() -> None:
    t0 = time.time()
    buf = os.urandom(64 * 2**20)
    with open(FLOOD, "wb") as f:
        for _ in range(FLOOD_GIB * 16):
            f.write(buf)
    tw = time.time() - t0
    event(action = "flood_written", gib = FLOOD_GIB, s = round(tw, 1))
    t1, n = time.time(), 0
    with open(FLOOD, "rb", buffering = 0) as f:
        while True:
            b = f.read(64 * 2**20)
            if not b:
                break
            n += len(b)
    event(action = "flood_read", gib = round(n / 2**30, 1), s = round(time.time() - t1, 1))


def gpu_hold() -> None:
    code = ("import torch, time; t = torch.empty(48 * 2**30, dtype = torch.uint8, device = 'cuda'); "
            "t.fill_(1); torch.cuda.synchronize(); print('held', torch.cuda.memory_allocated() / 2**30, "
            "torch.cuda.mem_get_info()); time.sleep(20); del t")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 900)
    event(action = "gpu_hold", rc = p.returncode, s = round(time.time() - t0, 1),
          out = (p.stdout + p.stderr)[-600:])


def purge_standby() -> None:
    try:
        advapi, ntdll, k32 = ctypes.windll.advapi32, ctypes.windll.ntdll, ctypes.windll.kernel32

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class TP(ctypes.Structure):
            _fields_ = [("Count", wintypes.DWORD), ("Luid", LUID), ("Attr", wintypes.DWORD)]

        tok = wintypes.HANDLE()
        ok1 = advapi.OpenProcessToken(k32.GetCurrentProcess(), 0x0020 | 0x0008, ctypes.byref(tok))
        luid = LUID()
        ok2 = advapi.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", ctypes.byref(luid))
        tp = TP(1, luid, 0x2)
        ok3 = advapi.AdjustTokenPrivileges(tok, False, ctypes.byref(tp), 0, None, None)
        gle = k32.GetLastError()  # 1300 = ERROR_NOT_ALL_ASSIGNED: privilege not held
        cmd = ctypes.c_int(4)  # MemoryPurgeStandbyList
        st = ntdll.NtSetSystemInformation(80, ctypes.byref(cmd), ctypes.sizeof(cmd))
        event(action = "purge_standby", open = ok1, lookup = ok2, adjust = ok3, gle = gle,
              ntstatus = hex(st & 0xFFFFFFFF))
    except Exception as exc:  # noqa: BLE001
        event(action = "purge_standby", err = repr(exc)[:300])


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "end"
    m = re.search(r"k\d+p(\d+)$", tag)
    pos = int(m.group(1)) if m else -1
    event(action = "before_cell", tag = tag, pos = pos)
    if tag == "end":
        open(MON + ".stop", "w").close()
        if os.path.exists(FLOOD):
            os.remove(FLOOD)
        return 0
    if pos == 0:
        start_monitor()
    elif pos == 2:
        flood()
    elif pos == 3:
        if os.path.exists(FLOOD):
            os.remove(FLOOD)
            event(action = "flood_deleted")
        gpu_hold()
    elif pos == 4:
        flood()
        purge_standby()
    elif pos == 5:
        if os.path.exists(FLOOD):
            os.remove(FLOOD)
            event(action = "flood_deleted")
    time.sleep(5)
    event(action = "ready", tag = tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
