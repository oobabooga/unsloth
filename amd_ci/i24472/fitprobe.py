"""Issue 24472 diagnostic on a Windows gfx1151 runner.

Subcommands:
  mem OUTDIR                      memory layout (GlobalMemoryStatusEx, registry qwMemorySize, DXGI, Vulkan heaps via vulkan-1.dll)
  fit BINDIR GGUF OUTDIR LABEL    llama-fit-params + llama-server load, default env and LLAMA_FIT_UMA_INPUT=0
  build SRC_TGZ PATCH WORK        build r14 + patch with Vulkan if the toolchain is present (prints BUILD_SKIPPED otherwise)
"""
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from ctypes import wintypes

MiB = 1024 * 1024


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- memory layout
def mem_status():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    r = {"ullTotalPhys_MiB": m.ullTotalPhys // MiB, "ullAvailPhys_MiB": m.ullAvailPhys // MiB,
         "ullTotalPageFile_MiB": m.ullTotalPageFile // MiB}
    kb = ctypes.c_uint64(0)
    if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
        r["GetPhysicallyInstalledSystemMemory_MiB"] = kb.value // 1024
    return r


def registry():
    import winreg
    out = []
    base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
    except OSError as e:
        return [{"error": str(e)}]
    i = 0
    while True:
        try:
            sub = winreg.EnumKey(k, i)
        except OSError:
            break
        i += 1
        if not sub.startswith("0"):
            continue
        d = {"key": sub}
        try:
            sk = winreg.OpenKey(k, sub)
        except OSError as e:
            d["error"] = str(e)
            out.append(d)
            continue
        for name in ("DriverDesc", "HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize",
                     "HardwareInformation.AdapterString", "DriverVersion"):
            try:
                v, t = winreg.QueryValueEx(sk, name)
                if isinstance(v, bytes):
                    if len(v) in (4, 8):
                        v = int.from_bytes(v, "little")
                    else:
                        v = v.decode("utf-16-le", "replace").rstrip("\x00")
                if isinstance(v, int) and "Size" in name:
                    d[name + "_MiB"] = v // MiB
                d[name] = v
            except OSError:
                pass
        out.append(d)
    return out


class GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]

    def __init__(self, s):
        import uuid
        u = uuid.UUID(s)
        super().__init__()
        self.Data1, self.Data2, self.Data3 = u.fields[0], u.fields[1], u.fields[2]
        b = u.bytes[8:]
        for j in range(8):
            self.Data4[j] = b[j]


def _vcall(obj, idx, restype, argtypes, *args):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    f = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[idx])
    return f(obj, *args)


def dxgi():
    class LUID(ctypes.Structure):
        _fields_ = [("Low", wintypes.DWORD), ("High", wintypes.LONG)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                    ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", ctypes.c_uint)]

    class QVMI(ctypes.Structure):
        _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                    ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]

    out = []
    fac = ctypes.c_void_p()
    hr = ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(GUID("770aae78-f26f-4dba-a829-253c83d1b387")),
                                               ctypes.byref(fac))
    if hr != 0:
        return [{"error": "CreateDXGIFactory1 hr=%#x" % (hr & 0xFFFFFFFF)}]
    i = 0
    while True:
        ad = ctypes.c_void_p()
        hr = _vcall(fac, 12, ctypes.c_long, [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)], i, ctypes.byref(ad))
        if hr != 0:
            break
        i += 1
        d = DESC1()
        _vcall(ad, 10, ctypes.c_long, [ctypes.POINTER(DESC1)], ctypes.byref(d))
        r = {"Description": d.Description, "VendorId": hex(d.VendorId), "DeviceId": hex(d.DeviceId),
             "DedicatedVideoMemory_MiB": d.DedicatedVideoMemory // MiB,
             "DedicatedSystemMemory_MiB": d.DedicatedSystemMemory // MiB,
             "SharedSystemMemory_MiB": d.SharedSystemMemory // MiB, "Flags": d.Flags}
        a3 = ctypes.c_void_p()
        hr = _vcall(ad, 0, ctypes.c_long, [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
                    ctypes.byref(GUID("645967a4-1392-4310-a798-8053ce3e93fd")), ctypes.byref(a3))
        if hr == 0:
            for grp, nm in ((0, "local"), (1, "nonlocal")):
                q = QVMI()
                if _vcall(a3, 14, ctypes.c_long, [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(QVMI)], 0, grp,
                          ctypes.byref(q)) == 0:
                    r["QueryVideoMemoryInfo_" + nm] = {"Budget_MiB": q.Budget // MiB,
                                                       "CurrentUsage_MiB": q.CurrentUsage // MiB}
        out.append(r)
    return out


def vulkan_heaps():
    vk = ctypes.WinDLL("vulkan-1.dll")

    class AppInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("pApplicationName", ctypes.c_char_p),
                    ("applicationVersion", ctypes.c_uint32), ("pEngineName", ctypes.c_char_p),
                    ("engineVersion", ctypes.c_uint32), ("apiVersion", ctypes.c_uint32)]

    class InstInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                    ("pApplicationInfo", ctypes.POINTER(AppInfo)), ("enabledLayerCount", ctypes.c_uint32),
                    ("ppEnabledLayerNames", ctypes.c_void_p), ("enabledExtensionCount", ctypes.c_uint32),
                    ("ppEnabledExtensionNames", ctypes.c_void_p)]

    class MemType(ctypes.Structure):
        _fields_ = [("propertyFlags", ctypes.c_uint32), ("heapIndex", ctypes.c_uint32)]

    class MemHeap(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint64), ("flags", ctypes.c_uint32)]

    class MemProps(ctypes.Structure):
        _fields_ = [("memoryTypeCount", ctypes.c_uint32), ("memoryTypes", MemType * 32),
                    ("memoryHeapCount", ctypes.c_uint32), ("memoryHeaps", MemHeap * 16)]

    class Budget(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("heapBudget", ctypes.c_uint64 * 16),
                    ("heapUsage", ctypes.c_uint64 * 16)]

    class MemProps2(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("memoryProperties", MemProps)]

    app = AppInfo(0, None, b"fitprobe", 1, b"fitprobe", 1, (1 << 22) | (1 << 12))
    ci = InstInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
    inst = ctypes.c_void_p()
    rc = vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst))
    if rc != 0:
        return [{"error": "vkCreateInstance %d" % rc}]
    n = ctypes.c_uint32(0)
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None)
    devs = (ctypes.c_void_p * n.value)()
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), devs)
    out = []
    flagnames = {1: "DEVICE_LOCAL", 2: "HOST_VISIBLE", 4: "HOST_COHERENT", 8: "HOST_CACHED", 16: "LAZILY_ALLOCATED",
                 32: "PROTECTED", 64: "DEVICE_COHERENT_AMD", 128: "DEVICE_UNCACHED_AMD"}
    for pd in devs:
        props = ctypes.create_string_buffer(8192)
        vk.vkGetPhysicalDeviceProperties(ctypes.c_void_p(pd), props)
        raw = props.raw
        dtype = int.from_bytes(raw[16:20], "little")
        name = raw[20:276].split(b"\0")[0].decode("utf-8", "replace")
        b = Budget(1000237000, None)
        mp = MemProps2(1000059006, ctypes.cast(ctypes.pointer(b), ctypes.c_void_p))
        vk.vkGetPhysicalDeviceMemoryProperties2(ctypes.c_void_p(pd), ctypes.byref(mp))
        m = mp.memoryProperties
        heaps = []
        for h in range(m.memoryHeapCount):
            hp = m.memoryHeaps[h]
            types = [" | ".join(v for k, v in flagnames.items() if m.memoryTypes[t].propertyFlags & k) or "0"
                     for t in range(m.memoryTypeCount) if m.memoryTypes[t].heapIndex == h]
            heaps.append({"heap": h, "size_MiB": hp.size // MiB,
                          "flags": "DEVICE_LOCAL" if hp.flags & 1 else ("MULTI_INSTANCE" if hp.flags & 2 else "0"),
                          "budget_MiB": b.heapBudget[h] // MiB, "usage_MiB": b.heapUsage[h] // MiB,
                          "memory_types": types})
        out.append({"name": name, "deviceType": {1: "INTEGRATED_GPU", 2: "DISCRETE_GPU", 3: "VIRTUAL", 4: "CPU"}
                    .get(dtype, dtype), "heaps": heaps})
    vk.vkDestroyInstance(inst, None)
    return out


def cmd_mem(outdir):
    os.makedirs(outdir, exist_ok=True)
    res = {}
    for k, f in (("GlobalMemoryStatusEx", mem_status), ("registry", registry), ("dxgi", dxgi),
                 ("vulkan", vulkan_heaps)):
        try:
            res[k] = f()
        except Exception as e:  # noqa: BLE001 report every part
            res[k] = {"error": repr(e)}
    vi = shutil.which("vulkaninfo") or next((os.path.join(r"C:\Windows\System32", f) for f in
                                             os.listdir(r"C:\Windows\System32") if f.lower().startswith("vulkaninfo")),
                                            None)
    res["vulkaninfo_path"] = vi
    if vi:
        try:
            p = subprocess.run([vi, "--summary"], capture_output=True, text=True, timeout=60, errors="replace")
            open(os.path.join(outdir, "vulkaninfo_summary.txt"), "w", encoding="utf-8").write(p.stdout + p.stderr)
            p = subprocess.run([vi], capture_output=True, text=True, timeout=60, errors="replace")
            full = p.stdout + p.stderr
            open(os.path.join(outdir, "vulkaninfo_full.txt"), "w", encoding="utf-8").write(full)
            i = full.find("VkPhysicalDeviceMemoryProperties")
            log(full[i:i + 4000] if i >= 0 else "(no memory properties in vulkaninfo)")
        except Exception as e:  # noqa: BLE001
            res["vulkaninfo_error"] = repr(e)
    json.dump(res, open(os.path.join(outdir, "memlayout.json"), "w", encoding="utf-8"), indent=2)
    log(json.dumps(res, indent=2))


# ---------------------------------------------------------------- fit runs
KEY = re.compile(r"unified memory|projected to use|fit|load_tensors|offload|ggml_vulkan|Vulkan0|layers|expert|"
                 r"memory|MiB|error|failed", re.I)


def run_logged(cmd, env, logpath, timeout, stop_re=None):
    log("RUN", " ".join(cmd), "| env:", {k: v for k, v in env.items() if k.startswith("LLAMA_")})
    full = dict(os.environ)
    full.update(env)
    t0 = time.time()
    with open(logpath, "w", encoding="utf-8", errors="replace") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=full, text=True,
                             errors="replace", bufsize=1)
        stopped = False
        try:
            for line in p.stdout:
                fh.write(line)
                if stop_re and re.search(stop_re, line):
                    stopped = True
                    break
                if time.time() - t0 > timeout:
                    fh.write("\n=== TIMEOUT ===\n")
                    break
        finally:
            if p.poll() is None:
                p.kill()
            try:
                p.wait(30)
            except Exception:  # noqa: BLE001
                pass
    log("  rc=%s stopped_on_ready=%s %.0fs" % (p.returncode, stopped, time.time() - t0))
    return p.returncode


def summarize(logpath):
    out = []
    pat = re.compile(r"unified memory|projected to use|common_fit|fit_params|load_tensors|offloaded|"
                     r"llama_params_fit|ggml_vulkan: \d|Vulkan0|model buffer|KV buffer|compute buffer|"
                     r"n_gpu_layers|-ngl|-ot|override|error|failed|Device \d", re.I)
    for line in open(logpath, encoding="utf-8", errors="replace"):
        if pat.search(line) and len(line) < 600:
            out.append(line.rstrip())
    return out


def cmd_fit(bindir, gguf, outdir, label):
    os.makedirs(outdir, exist_ok=True)
    exe = lambda n: os.path.join(bindir, n + ".exe")  # noqa: E731
    res = {}
    lp = os.path.join(outdir, label + "_list_devices.log")
    run_logged([exe("llama-server"), "--list-devices"], {}, lp, 120)
    log(open(lp, encoding="utf-8", errors="replace").read()[-3000:])
    arms = [("default", {}), ("uma_input0", {"LLAMA_FIT_UMA_INPUT": "0"})]
    if label == "head":
        arms.append(("dedicated0", {"LLAMA_FIT_UMA_DEDICATED": "0"}))
    common = ["--device", "Vulkan0", "-m", gguf, "-c", "32768", "-v"]
    for arm, env in arms:
        if os.path.exists(exe("llama-fit-params")):
            lp = os.path.join(outdir, "%s_%s_fitparams.log" % (label, arm))
            rc = run_logged([exe("llama-fit-params")] + common, env, lp, 600)
            res["%s_%s_fitparams" % (label, arm)] = {"rc": rc, "lines": summarize(lp)}
        lp = os.path.join(outdir, "%s_%s_server.log" % (label, arm))
        rc = run_logged([exe("llama-server")] + common + ["--fit", "on", "--port", "18093", "--host", "127.0.0.1"],
                        env, lp, 900, stop_re=r"server is listening|main: model loaded|all slots are idle")
        res["%s_%s_server" % (label, arm)] = {"rc": rc, "lines": summarize(lp)}
        time.sleep(5)
    for k, v in res.items():
        log("\n======== %s (rc=%s) ========" % (k, v["rc"]))
        for line in v["lines"]:
            log(line)
    json.dump(res, open(os.path.join(outdir, label + "_fit_summary.json"), "w", encoding="utf-8"), indent=2)


# ---------------------------------------------------------------- head build
def sh(cmd, **kw):
    log("RUN", cmd if isinstance(cmd, str) else " ".join(cmd))
    t0 = time.time()
    rc = subprocess.call(cmd, **kw)
    log("  rc=%s %.0fs" % (rc, time.time() - t0))
    return rc


def cmd_build(src_tgz, patch, work):
    os.makedirs(work, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    tools = {"cmake": shutil.which("cmake"), "glslc": shutil.which("glslc"), "VULKAN_SDK": os.environ.get("VULKAN_SDK"),
             "cl": shutil.which("cl"), "ninja": shutil.which("ninja"), "vswhere": os.path.exists(vswhere)}
    vcvars = None
    if tools["vswhere"]:
        p = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True)
        tools["vs_install"] = p.stdout.strip()
        c = os.path.join(tools["vs_install"], r"VC\Auxiliary\Build\vcvars64.bat") if tools["vs_install"] else ""
        vcvars = c if c and os.path.exists(c) else None
    log("TOOLCHAIN_PRESENT", json.dumps(tools), "vcvars:", vcvars)
    # cmake + ninja: pip, into a venv under the work dir
    bt = os.path.join(work, "bt")
    sh([sys.executable, "-m", "venv", bt])
    sh([os.path.join(bt, "Scripts", "python.exe"), "-m", "pip", "install", "-q", "cmake", "ninja"])
    btbin = os.path.join(bt, "Scripts")
    # Vulkan SDK: LunarG silent install into the work dir (same version llama.cpp's release CI uses)
    sdk = tools["VULKAN_SDK"]
    if not (sdk and os.path.exists(os.path.join(sdk, "Bin", "glslc.exe"))):
        ver = "1.4.357.0"
        inst = os.path.join(work, "VulkanSDK-Installer.exe")
        sh(["curl.exe", "-sSL", "--retry", "3", "-o", inst,
            "https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (ver, ver)])
        sdk = os.path.join(work, "VulkanSDK", ver)
        try:
            sh([inst, "--root", sdk, "--accept-licenses", "--default-answer", "--confirm-command", "install"],
               timeout=1200)
        except subprocess.TimeoutExpired:
            log("VulkanSDK installer timed out")
        if not os.path.exists(os.path.join(sdk, "Bin", "glslc.exe")):
            log("BUILD_FAILED: Vulkan SDK install did not produce glslc.exe under", sdk)
            for root, _d, files in os.walk(work):
                for f in files:
                    if f.lower() == "glslc.exe":
                        log("  found glslc at", root)
            return 1
    log("VULKAN_SDK", sdk)
    # MSVC: installed VS if it has the VC tools, else a portable MSVC + Windows SDK in the work dir
    if not vcvars:
        rc = sh([sys.executable, os.path.join(here, "portable-msvc.py"), "--accept-license", "--host", "x64",
                 "--target", "x64"], cwd=work)
        vcvars = os.path.join(work, "msvc", "setup_x64.bat")
        if rc != 0 or not os.path.exists(vcvars):
            log("BUILD_FAILED: portable MSVC failed")
            return 1
    log("VCVARS", vcvars)
    sh(["tar", "-xzf", src_tgz, "-C", work])
    src = os.path.join(work, "llama.cpp-b13171-mix-8dc11a8")
    if sh(["git", "apply", "-v", patch], cwd=src) != 0:
        log("BUILD_FAILED: patch did not apply")
        return 1
    b = os.path.join(src, "build")
    env = dict(os.environ)
    env["VULKAN_SDK"] = sdk
    env["PATH"] = os.pathsep.join([btbin, os.path.join(sdk, "Bin"), env.get("PATH", "")])
    script = os.path.join(work, "build.bat")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write('@echo on\r\ncall "%s" || exit /b 1\r\n' % vcvars)
        fh.write('cmake -S "%s" -B "%s" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF '
                 '-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=OFF || exit /b 2\r\n'
                 % (src, b))
        fh.write('cmake --build "%s" --config Release -j 16 --target llama-server llama-fit-params || exit /b 3\r\n' % b)
    rc = sh(["cmd.exe", "/c", script], env=env, cwd=work)
    log("BUILD_RC", rc)
    bindir = os.path.join(b, "bin")
    if rc == 0 and os.path.exists(os.path.join(bindir, "llama-server.exe")):
        open(os.path.join(work, "HEAD_BINDIR"), "w", encoding="utf-8").write(bindir)
        return 0
    return 1



# ---------------------------------------------------------------- fake-host A/B (run 4)
# Windows reads host RAM through GlobalMemoryStatusEx. The CI boxes have a 512 MB VGM carve-out and 128 GB visible
# RAM, so the reporter's layout (96 GB BIOS carve-out, Windows sees ~32 GB) cannot be set without a BIOS change.
# Both arms get the SAME source hook: every GlobalMemoryStatusEx call in the build reads the real values, then
# replaces total / avail / page-file numbers with LLAMA_TEST_HOST_* (MiB) when set. The Vulkan device, its heaps,
# its budget and every allocation stay real. The hook prints one LLAMA_TEST_FAKE_HOST line when it engages.
HOOK_H = r"""#pragma once
#include <cstdio>
#include <cstdlib>
static inline BOOL llama_fake_gmse(LPMEMORYSTATUSEX m) {
    BOOL r = GlobalMemoryStatusEx(m);
    if (!r) {
        return r;
    }
    auto get = [](const char * n, DWORDLONG & dst) {
        const char * v = std::getenv(n);
        if (v && *v) {
            dst = (DWORDLONG) std::strtoull(v, nullptr, 10) << 20;
            return true;
        }
        return false;
    };
    bool any = false;
    any |= get("LLAMA_TEST_HOST_TOTAL_MIB", m->ullTotalPhys);
    any |= get("LLAMA_TEST_HOST_AVAIL_MIB", m->ullAvailPhys);
    any |= get("LLAMA_TEST_HOST_PAGEFILE_TOTAL_MIB", m->ullTotalPageFile);
    any |= get("LLAMA_TEST_HOST_PAGEFILE_AVAIL_MIB", m->ullAvailPageFile);
    if (any) {
        static int n = 0;
        if (n++ < 3) {
            fprintf(stderr, "LLAMA_TEST_FAKE_HOST engaged: total=%llu avail=%llu pf_total=%llu pf_avail=%llu MiB\n",
                    (unsigned long long) (m->ullTotalPhys >> 20), (unsigned long long) (m->ullAvailPhys >> 20),
                    (unsigned long long) (m->ullTotalPageFile >> 20), (unsigned long long) (m->ullAvailPageFile >> 20));
        }
    }
    return r;
}
"""
HOOK_FILES = ["common/common.cpp", "common/fit.cpp", "ggml/src/ggml-cpu/ggml-cpu.cpp", "src/llama-mmap.cpp",
              "src/llama-moe-cache.cpp", "tools/server/server-common.cpp"]


def apply_hook(src):
    hp = os.path.abspath(os.path.join(src, "common", "llama_test_fake_host.h"))
    open(hp, "w", encoding="utf-8", newline="\n").write(HOOK_H)
    inc = '#include "%s"\n' % hp.replace("\\", "/")
    n_calls = 0
    for rel in HOOK_FILES:
        f = os.path.join(src, *rel.split("/"))
        lines = open(f, encoding="utf-8").read().split("\n")
        out, n_inc = [], 0
        for ln in lines:
            if "GlobalMemoryStatusEx(" in ln:
                n_calls += ln.count("GlobalMemoryStatusEx(")
                ln = ln.replace("GlobalMemoryStatusEx(", "llama_fake_gmse(")
            out.append(ln)
            if re.match(r"\s*#\s*include\s*<windows\.h>", ln):
                out.append(inc.rstrip("\n"))
                n_inc += 1
        if n_inc == 0:
            log("HOOK_FAILED: no <windows.h> include in", rel)
            return -1
        open(f, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    log("HOOK applied: %d call sites in %d files" % (n_calls, len(HOOK_FILES)))
    return n_calls


def toolchain(work):
    here = os.path.dirname(os.path.abspath(__file__))
    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    vcvars = None
    if os.path.exists(vswhere):
        p = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True)
        c = os.path.join(p.stdout.strip(), r"VC\Auxiliary\Build\vcvars64.bat") if p.stdout.strip() else ""
        vcvars = c if c and os.path.exists(c) else None
    bt = os.path.join(work, "bt")
    sh([sys.executable, "-m", "venv", bt])
    sh([os.path.join(bt, "Scripts", "python.exe"), "-m", "pip", "install", "-q", "cmake", "ninja"])
    sdk = os.environ.get("VULKAN_SDK")
    if not (sdk and os.path.exists(os.path.join(sdk, "Bin", "glslc.exe"))):
        ver = "1.4.357.0"
        inst = os.path.join(work, "VulkanSDK-Installer.exe")
        sh(["curl.exe", "-sSL", "--retry", "3", "-o", inst,
            "https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (ver, ver)])
        sdk = os.path.join(work, "VulkanSDK", ver)
        sh([inst, "--root", sdk, "--accept-licenses", "--default-answer", "--confirm-command", "install"], timeout=1200)
        if not os.path.exists(os.path.join(sdk, "Bin", "glslc.exe")):
            log("BUILD_FAILED: no glslc")
            return None
    if not vcvars:
        rc = sh([sys.executable, os.path.join(here, "portable-msvc.py"), "--accept-license", "--host", "x64",
                 "--target", "x64"], cwd=work)
        vcvars = os.path.join(work, "msvc", "setup_x64.bat")
        if rc != 0 or not os.path.exists(vcvars):
            return None
    return vcvars, sdk, os.path.join(bt, "Scripts")


def cmd_build2(src_tgz, patch, work):
    os.makedirs(work, exist_ok=True)
    tc = toolchain(work)
    if not tc:
        return 1
    vcvars, sdk, btbin = tc
    env = dict(os.environ)
    env["VULKAN_SDK"] = sdk
    env["PATH"] = os.pathsep.join([btbin, os.path.join(sdk, "Bin"), env.get("PATH", "")])
    for arm in ("base", "head"):
        d = os.path.join(work, arm)
        os.makedirs(d, exist_ok=True)
        sh(["tar", "-xzf", src_tgz, "-C", d])
        src = os.path.join(d, "llama.cpp-b13171-mix-8dc11a8")
        if arm == "head" and sh(["git", "apply", "-v", patch], cwd=src) != 0:
            log("BUILD_FAILED: patch did not apply")
            return 1
        if apply_hook(src) <= 0:
            return 1
        b = os.path.join(src, "build")
        script = os.path.join(d, "build.bat")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write('@echo on\r\ncall "%s" || exit /b 1\r\n' % vcvars)
            fh.write('cmake -S "%s" -B "%s" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON '
                     '-DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF '
                     '-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON || exit /b 2\r\n' % (src, b))
            fh.write('cmake --build "%s" --config Release -j 16 --target llama-server llama-fit-params || exit /b 3\r\n'
                     % b)
        rc = sh(["cmd.exe", "/c", script], env=env, cwd=d)
        bindir = os.path.join(b, "bin")
        log("BUILD_RC", arm, rc)
        if rc != 0 or not os.path.exists(os.path.join(bindir, "llama-server.exe")):
            return 1
        open(os.path.join(work, arm.upper() + "_BINDIR"), "w", encoding="utf-8").write(bindir)
    return 0


def http_json(url, payload=None, timeout=600):
    import urllib.request
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


PROMPT = ("Write a detailed, step by step explanation of how a hash map handles collisions, with examples in "
          "Python, and compare open addressing with separate chaining.")


def placement(logpath):
    txt = open(logpath, encoding="utf-8", errors="replace").read()
    bufs = {}
    for m in re.finditer(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", txt):
        bufs[m.group(1)] = bufs.get(m.group(1), 0.0) + float(m.group(2))
    proj = re.findall(r"projected to use (\d+) MiB of device memory vs\. (\d+) MiB of free device memory", txt)
    return {"model_buffers_mib": bufs, "projected": proj[:3],
            "fake_host_engaged": "LLAMA_TEST_FAKE_HOST engaged" in txt,
            "dedicated_lines": [l for l in txt.splitlines() if "dedicated" in l.lower()][:6],
            "offloaded": re.findall(r"offloaded (\d+)/(\d+) layers", txt)[:2],
            "n_ctx": re.findall(r"n_ctx(?:_seq)?\s*=\s*(\d+)", txt)[:2],
            "oom": bool(re.search(r"out of memory|ErrorOutOfDeviceMemory|failed to allocate|alloc.*failed", txt, re.I))}


def server_arm(bindir, gguf, outdir, name, env, reps):
    exe = os.path.join(bindir, "llama-server.exe")
    lp = os.path.join(outdir, name + "_server.log")
    full = dict(os.environ)
    full.update(env)
    cmd = [exe, "--device", "Vulkan0", "-m", gguf, "-c", "32768", "--fit", "on", "-np", "1", "-v",
           "--port", "18094", "--host", "127.0.0.1"]
    log("ARM", name, "env:", env, "cmd:", " ".join(cmd))
    fh = open(lp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=full)
    res = {"name": name, "env": env, "tps": [], "ready": False}
    t0 = time.time()
    try:
        while time.time() - t0 < 1200:
            if p.poll() is not None:
                break
            try:
                if http_json("http://127.0.0.1:18094/health", timeout=5).get("status") == "ok":
                    res["ready"] = True
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(3)
        res["load_s"] = round(time.time() - t0, 1)
        if res["ready"]:
            for i in range(reps + 1):
                r = http_json("http://127.0.0.1:18094/completion",
                              {"prompt": PROMPT, "n_predict": 256, "temperature": 0, "ignore_eos": True,
                               "cache_prompt": False, "seed": 1}, timeout=900)
                t = r.get("timings", {})
                log("  %s rep %d: decode %.2f tok/s over %s tokens, prefill %.1f tok/s" % (
                    name, i, t.get("predicted_per_second", 0), t.get("predicted_n"), t.get("prompt_per_second", 0)))
                if i > 0:  # first request is warmup
                    res["tps"].append(round(t.get("predicted_per_second", 0), 2))
                    res.setdefault("prefill_tps", []).append(round(t.get("prompt_per_second", 0), 1))
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
        log("  ERROR", repr(e))
    finally:
        res["rc_before_kill"] = p.poll()
        if p.poll() is None:
            p.kill()
        try:
            p.wait(60)
        except Exception:  # noqa: BLE001
            pass
        fh.close()
    res.update(placement(lp))
    if res["tps"]:
        s = sorted(res["tps"])
        res["tps_median"] = s[len(s) // 2]
    log("RESULT", json.dumps(res))
    time.sleep(8)
    return res


def cmd_ab(base_bin, head_bin, gguf, outdir):
    os.makedirs(outdir, exist_ok=True)
    # Attempt 5: the reporter's Studio log reads 22156 MiB available of 32804 MiB; with this model's 11259 MiB
    # host-resident input layer that gives the reported ~10.5 GB "free device memory". Commit headroom is not in
    # the report: a system-managed page file is assumed (32 GB more commit), so only the iGPU cap is in play.
    fake = {"LLAMA_TEST_HOST_TOTAL_MIB": "32804", "LLAMA_TEST_HOST_AVAIL_MIB": "22156",
            "LLAMA_TEST_HOST_PAGEFILE_TOTAL_MIB": "65572", "LLAMA_TEST_HOST_PAGEFILE_AVAIL_MIB": "54924"}
    out = {"fake_host": fake, "gmse_real": mem_status(), "arms": []}
    # real host (128 GB visible, 512 MB carve-out): the fix must not change anything
    for arm, b in (("base", base_bin), ("head", head_bin)):
        lp = os.path.join(outdir, arm + "_real_fitparams.log")
        run_logged([os.path.join(b, "llama-fit-params.exe"), "--device", "Vulkan0", "-m", gguf, "-c", "32768", "-v"],
                   {}, lp, 600)
        out[arm + "_real_fitparams"] = placement(lp)
        out[arm + "_real_fitparams_tail"] = summarize(lp)[-12:]
    # reporter's host view, interleaved base / head / base / head, then the kill switch
    order = [("base_fake", base_bin, dict(fake)), ("head_fake", head_bin, dict(fake)),
             ("base_fake_2", base_bin, dict(fake)), ("head_fake_2", head_bin, dict(fake)),
             ("head_fake_killswitch", head_bin, dict(fake, LLAMA_FIT_UMA_DEDICATED="0"))]
    for name, b, env in order:
        out["arms"].append(server_arm(b, gguf, outdir, name, env, 3))
        json.dump(out, open(os.path.join(outdir, "ab_summary.json"), "w", encoding="utf-8"), indent=2)
    log("\n================ SUMMARY")
    for a in out["arms"]:
        log("%-22s ready=%s fake=%s tps=%s median=%s bufs=%s proj=%s oom=%s" % (
            a["name"], a["ready"], a["fake_host_engaged"], a["tps"], a.get("tps_median"), a["model_buffers_mib"],
            a["projected"][:1], a["oom"]))
    return 0

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "mem":
        cmd_mem(sys.argv[2])
    elif c == "fit":
        cmd_fit(*sys.argv[2:6])
    elif c == "build":
        sys.exit(cmd_build(*sys.argv[2:5]))
    elif c == "build2":
        sys.exit(cmd_build2(*sys.argv[2:5]))
    elif c == "ab":
        sys.exit(cmd_ab(*sys.argv[2:6]))
