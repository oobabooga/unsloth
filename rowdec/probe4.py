"""Windows on Ryzen AI Max: how much GPU memory can one process / the whole PC use, and how does it fail beyond that?
Arms (own process each): solo = 1 GiB blocks, written and read back, until an error; held = the same while a second
process holds 12 GiB. The last line per arm says the last good amount, the error and whether the GPU still answers."""
import ctypes, json, os, subprocess, sys, time

GIB = 1 << 30


def avail():
    class M(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tot", "av", "tp", "ap", "tv", "avv", "ae")]
    m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.tot / GIB, 2), round(m.av / GIB, 2), round(m.ap / GIB, 2)


def info(torch):
    f, t = torch.cuda.mem_get_info(); p = torch.cuda.get_device_properties(0)
    return {"free": round(f / GIB, 2), "total": round(t / GIB, 2), "props_total": round(p.total_memory / GIB, 2), "integrated": bool(getattr(p, "is_integrated", getattr(p, "integrated", 0))), "ram_total_avail_commit": avail()}


def fill(top):
    import torch
    print("P4 start", json.dumps(info(torch)), torch.__version__, flush=True)
    keep = []; where = ""
    try:
        for i in range(top):
            where = "alloc"; x = torch.empty(GIB // 4, dtype=torch.float32, device="cuda")
            where = "write"; x.fill_(i + 1); torch.cuda.synchronize()
            where = "read"; assert float(x[-1]) == i + 1
            keep.append(x)
            where = "reread"; assert float(keep[0][0]) == 1 and float(keep[len(keep) // 2][7]) == len(keep) // 2 + 1
            if i % 8 == 7 or i > 50:
                print("P4 ok", i + 1, json.dumps(info(torch)), flush=True)
        print("P4 END reached", top, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("P4 END last_good", len(keep), "failed_in", where, type(e).__name__, str(e)[:160].replace("\n", " "), flush=True)
    try:
        n = len(keep); del x; keep[n // 2:] = []; torch.cuda.empty_cache(); y = torch.ones(1024, device="cuda") * 2
        print("P4 after_error gpu_ok", float(y.sum()) == 2048, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("P4 after_error gpu_dead", type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)


def hold(gib):
    import torch
    k = [torch.ones(GIB // 4, device="cuda") for _ in range(gib)]; torch.cuda.synchronize()
    print("HELD", flush=True); sys.stdin.readline(); print("HOLDER still ok", float(k[0][0] + k[-1][-1]) == 2.0, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "fill":
        fill(int(sys.argv[2])); os._exit(0)
    if len(sys.argv) > 2 and sys.argv[1] == "hold":
        hold(int(sys.argv[2])); os._exit(0)
    out = os.path.join(sys.argv[1], "out")
    q = [r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage", r"\Memory\Available MBytes"]
    subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Format-List Name,AdapterRAM,DriverVersion; Get-CimInstance Win32_ComputerSystem | Format-List TotalPhysicalMemory; Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | Format-List DriverDesc,'HardwareInformation.qwMemorySize'; Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers' | Format-List"])
    for arm, held in (("solo", 0), ("held", 12), ("solo2", 0)):
        print("P4 ARM", arm, flush=True); h = None
        tp = subprocess.Popen(["typeperf", *q, "-si", "1", "-sc", "280"], stdout=open(os.path.join(out, f"typeperf_{arm}.log"), "w"), stderr=subprocess.STDOUT)
        try:
            if held:
                h = subprocess.Popen([sys.executable, "-u", __file__, "hold", str(held)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                print("holder:", h.stdout.readline().strip(), flush=True)
            r = subprocess.run([sys.executable, "-u", __file__, "fill", "100"], timeout=280)
            print("P4 EXIT", arm, r.returncode, hex(r.returncode & 0xFFFFFFFF), flush=True)
        except subprocess.TimeoutExpired:
            print("P4 EXIT", arm, "timeout", flush=True)
        if h:
            try:
                print("P4", h.communicate("\n", timeout=30)[0].strip(), "exit", h.returncode, flush=True)
            except Exception as e:  # noqa: BLE001
                print("P4 holder", repr(e)[:100], flush=True); h.kill()
        tp.kill(); time.sleep(5)
