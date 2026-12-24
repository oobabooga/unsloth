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


class GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


def guid(t):
    import uuid
    return GUID.from_buffer_copy(uuid.UUID(t).bytes_le)


class DESC(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar * 128), ("vendor", ctypes.c_uint32), ("dev", ctypes.c_uint32), ("sub", ctypes.c_uint32), ("rev", ctypes.c_uint32), ("vram", ctypes.c_size_t), ("sysm", ctypes.c_size_t), ("shared", ctypes.c_size_t), ("luid", ctypes.c_uint64), ("flags", ctypes.c_uint32)]


def dxgi():
    """What Windows itself reports per AMD adapter: sizes, and budget / usage of this process (local, non-local), GiB."""
    call = lambda p, i, *a: ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *[t for t, _ in a])(ctypes.cast(ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))[i])(p, *[v for _, v in a])
    out = []
    try:
        f = ctypes.c_void_p(); ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(guid("770aae78-f26f-4dba-a829-253c83d1b387")), ctypes.byref(f))
        for i in range(8):
            ad = ctypes.c_void_p()
            if call(f, 12, (ctypes.c_uint32, i), (ctypes.c_void_p, ctypes.addressof(ad))) != 0:
                break
            d = DESC(); call(ad, 10, (ctypes.c_void_p, ctypes.addressof(d)))
            if d.vendor != 0x1002:
                continue
            a3 = ctypes.c_void_p(); g = guid("645967a4-1392-4310-a798-8053ce3e93fd"); hr = call(ad, 0, (ctypes.c_void_p, ctypes.addressof(g)), (ctypes.c_void_p, ctypes.addressof(a3)))
            row = {"name": d.name, "dedicated": round(d.vram / GIB, 2), "dedicated_system": round(d.sysm / GIB, 2), "shared": round(d.shared / GIB, 2), "luid": hex(d.luid)}
            for grp, nm in ((0, "local"), (1, "nonlocal")):
                m = (ctypes.c_uint64 * 4)()
                if hr == 0 and call(a3, 14, (ctypes.c_uint32, 0), (ctypes.c_uint32, grp), (ctypes.c_void_p, ctypes.addressof(m))) == 0:
                    row[nm + "_budget_usage"] = [round(m[0] / GIB, 2), round(m[1] / GIB, 2)]
            out.append(row)
    except Exception as e:  # noqa: BLE001
        out.append(repr(e)[:200])
    return out


def info(torch):
    f, t = torch.cuda.mem_get_info(); p = torch.cuda.get_device_properties(0)
    return {"free": round(f / GIB, 2), "total": round(t / GIB, 2), "props_total": round(p.total_memory / GIB, 2), "integrated": bool(getattr(p, "is_integrated", getattr(p, "integrated", 0))), "ram_total_avail_commit": avail(), "dxgi": [{k: v for k, v in x.items() if "budget" in k} if isinstance(x, dict) else x for x in dxgi()]}


def fill(top, touch=True):
    import torch
    print("P5 dxgi_before_hip", json.dumps(dxgi()), flush=True)
    print("P5 start", json.dumps(info(torch)), torch.__version__, flush=True)
    keep = []; where = ""
    try:
        for i in range(top):
            where = "alloc"; x = torch.empty(GIB // 4, dtype=torch.float32, device="cuda")
            if not touch:
                keep.append(x)
                if i % 8 == 7 or i > 62:
                    print("P5 allocated only", i + 1, json.dumps(info(torch)), flush=True)
                continue
            where = "write"; x.fill_(i + 1); torch.cuda.synchronize()
            where = "read"; assert float(x[-1]) == i + 1
            keep.append(x)
            where = "reread"; assert float(keep[0][0]) == 1 and float(keep[len(keep) // 2][7]) == len(keep) // 2 + 1
            if i % 8 == 7 or i > 50:
                print("P5 ok", i + 1, json.dumps(info(torch)), flush=True)
        print("P5 END reached", top, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("P5 END last_good", len(keep), "failed_in", where, type(e).__name__, str(e)[:160].replace("\n", " "), flush=True)
    print("P5 at_failure", json.dumps({"ram_total_avail_commit": avail(), "dxgi": dxgi()}), flush=True)
    try:
        n = len(keep); del x; keep[n // 2:] = []; torch.cuda.empty_cache(); y = torch.ones(1024, device="cuda") * 2
        print("P5 after_error gpu_ok", float(y.sum()) == 2048, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("P5 after_error gpu_dead", type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)


def hold(gib):
    import torch
    k = [torch.ones(GIB // 4, device="cuda") for _ in range(gib)]; torch.cuda.synchronize()
    print("HELD", flush=True); sys.stdin.readline(); print("HOLDER still ok", float(k[0][0] + k[-1][-1]) == 2.0, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "fill":
        fill(int(sys.argv[2]), sys.argv[-1] != "notouch"); os._exit(0)
    if len(sys.argv) > 2 and sys.argv[1] == "hold":
        hold(int(sys.argv[2])); os._exit(0)
    out = os.path.join(sys.argv[1], "out")
    q = [r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage", r"\Memory\Available MBytes"]
    subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Format-List Name,AdapterRAM,DriverVersion; Get-CimInstance Win32_ComputerSystem | Format-List TotalPhysicalMemory; Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | Format-List DriverDesc,'HardwareInformation.qwMemorySize'; Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers' | Format-List"])
    for arm, held in (("solo", 0), ("held", 12), ("notouch", 0)):
        print("P5 ARM", arm, flush=True); h = None
        tp = subprocess.Popen(["typeperf", *q, "-si", "1", "-sc", "280"], stdout=open(os.path.join(out, f"typeperf_{arm}.log"), "w"), stderr=subprocess.STDOUT)
        try:
            if held:
                h = subprocess.Popen([sys.executable, "-u", __file__, "hold", str(held)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                print("holder:", h.stdout.readline().strip(), flush=True)
            r = subprocess.run([sys.executable, "-u", __file__, "fill", "100", arm], timeout=280)
            print("P5 EXIT", arm, r.returncode, hex(r.returncode & 0xFFFFFFFF), flush=True)
        except subprocess.TimeoutExpired:
            print("P5 EXIT", arm, "timeout", flush=True)
        if h:
            try:
                print("P4", h.communicate("\n", timeout=30)[0].strip(), "exit", h.returncode, flush=True)
            except Exception as e:  # noqa: BLE001
                print("P5 holder", repr(e)[:100], flush=True); h.kill()
        tp.kill(); time.sleep(5)
