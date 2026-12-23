#!/usr/bin/env python3
"""Can the driver map a host page beside a GPU page in one address range, and does a kernel read and write both?
Needs only the driver (CUDA) or the ROCm runtime (HIP). No model, no compiler. python vmm_probe.py [cuda|hip]"""
import ctypes as C, sys, time, platform, os
W = sys.platform == "win32"
print("probe v1", platform.platform(), "python", sys.version.split()[0], flush=True)
class Loc(C.Structure): _fields_ = [("type", C.c_int), ("id", C.c_int)]
class Flags(C.Structure): _fields_ = [("comp", C.c_ubyte), ("rdma", C.c_ubyte), ("usage", C.c_ushort), ("res", C.c_ubyte * 4)]
class Prop(C.Structure): _fields_ = [("type", C.c_int), ("handles", C.c_int), ("loc", Loc), ("meta", C.c_void_p), ("flags", Flags)]
class Acc(C.Structure): _fields_ = [("loc", Loc), ("flags", C.c_int)]
u64, sz, P = C.c_uint64, C.c_size_t, C.c_void_p

PTX = b""".version 6.0
.target sm_50
.address_size 64
.visible .entry k(.param .u64 a, .param .u64 b) {
 .reg .u32 %r<8>; .reg .u64 %d<8>;
 ld.param.u64 %d1, [a]; ld.param.u64 %d2, [b];
 mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
 mad.lo.u32 %r4, %r1, %r2, %r3;
 mul.wide.u32 %d3, %r4, 4;
 add.u64 %d4, %d1, %d3; add.u64 %d5, %d2, %d3;
 ld.global.u32 %r5, [%d4]; add.u32 %r5, %r5, 1; st.global.u32 [%d5], %r5;
 ret;
}
\0"""
HSRC = b"""extern "C" __attribute__((global)) void k(const unsigned* a, unsigned* b) {
 unsigned i = blockIdx.x * blockDim.x + threadIdx.x; b[i] = a[i] + 1u; }"""

CO1151 = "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"
def main(api):
    cuda = api == "cuda"
    if cuda:
        L = C.CDLL("nvcuda.dll" if W else "libcuda.so.1"); p = "cu"
        n2 = {"MemAlloc": "cuMemAlloc_v2", "MemHostAlloc": "cuMemHostAlloc", "Free": "cuMemFree_v2"}
    else:
        names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] if W else ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"]
        L = None
        for n in names:
            try: L = C.CDLL(n); print("runtime", n); break
            except OSError as e: err = e
        if L is None: print("no HIP runtime", err); return 2
        p = "hip"
    def f(name): return getattr(L, name)
    def es(r):
        if cuda:
            s = C.c_char_p(); f("cuGetErrorName")(r, C.byref(s)); return "%d %s" % (r, (s.value or b"?").decode())
        g = f("hipGetErrorName"); g.restype = C.c_char_p; return "%d %s" % (r, (g(r) or b"?").decode())
    def ck(name, r):
        if r: raise RuntimeError("%s: %s" % (name, es(r)))
    dev = C.c_int(0)
    ck("init", f(p + "Init")(0))
    v = C.c_int(); f("cuDriverGetVersion" if cuda else "hipRuntimeGetVersion")(C.byref(v)); print("version", v.value)
    ck("get", f(p + "DeviceGet")(C.byref(dev), 0))
    nm = C.create_string_buffer(256); f(p + "DeviceGetName")(nm, 256, dev); print("device", nm.value.decode())
    if cuda:
        ctx = P(); ck("ctx", f("cuCtxCreate_v2")(C.byref(ctx), 0, dev))
        for a, t in ((102, "VMM"), (141, "HOST_NUMA_VMM"), (130, "NUMA_CONFIG"), (134, "HOST_NUMA_ID"), (142, "HOST_ALLOC_DMA_BUF"), (88, "PAGEABLE_MEMORY_ACCESS"), (147, "HOST_VMM?"), (148, "148?")):
            x = C.c_int(-9); r = f("cuDeviceGetAttribute")(C.byref(x), a, dev); print("attr %3d %-22s %s" % (a, t, x.value if r == 0 else es(r)))
    else:
        ck("set", f("hipSetDevice")(0))
    mod, fn = P(), P()
    if cuda:
        ck("module", f("cuModuleLoadData")(C.byref(mod), PTX)); ck("func", f("cuModuleGetFunction")(C.byref(fn), mod, b"k"))
    else:
        rn = ["hiprtc0702.dll", "hiprtc0701.dll", "hiprtc0700.dll", "hiprtc0604.dll", "hiprtc.dll"] if W else ["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6", "/opt/rocm/lib/libhiprtc.so"]
        R = L
        for n in rn:
            try: R = C.CDLL(n); break
            except OSError: pass
        if hasattr(R, "hiprtcCreateProgram"):
            pr = P(); ck("rtc", R.hiprtcCreateProgram(C.byref(pr), HSRC, b"k.hip", 0, None, None))
            ck("compile", R.hiprtcCompileProgram(pr, 0, None)); n = sz(); R.hiprtcGetCodeSize(pr, C.byref(n)); code = C.create_string_buffer(n.value); R.hiprtcGetCode(pr, code)
        else: print("no hiprtc here: the kernel compiled for gfx1151 is used"); import base64, zlib; code = zlib.decompress(base64.b64decode(CO1151))
        ck("module", f("hipModuleLoadData")(C.byref(mod), code)); ck("func", f("hipModuleGetFunction")(C.byref(fn), mod, b"k"))
    sync = f("cuCtxSynchronize") if cuda else f("hipDeviceSynchronize")
    def run(a, b, words):
        aa, bb = u64(a), u64(b); arr = (P * 2)(C.cast(C.byref(aa), P), C.cast(C.byref(bb), P))
        if cuda: ck("launch", f("cuLaunchKernel")(fn, words // 256, 1, 1, 256, 1, 1, 0, None, arr, None))
        else: ck("launch", f("hipModuleLaunchKernel")(fn, words // 256, 1, 1, 256, 1, 1, 0, None, arr, None))
        ck("sync", sync())
    def devalloc(n):
        d = u64(); ck("alloc", f("cuMemAlloc_v2" if cuda else "hipMalloc")(C.byref(d), sz(n))); return d.value
    def upload(d, buf, n): ck("h2d", (f("cuMemcpyHtoD_v2")(u64(d), buf, sz(n)) if cuda else f("hipMemcpyHtoD")(P(d), buf, sz(n))))
    def download(buf, d, n): ck("d2h", (f("cuMemcpyDtoH_v2")(buf, u64(d), sz(n)) if cuda else f("hipMemcpyDtoH")(buf, P(d), sz(n))))
    MiB = 1 << 20; N = 64 * MiB
    out = devalloc(2 * N)
    def bw(a, n=N):
        ts = []
        for _ in range(6):
            t = time.perf_counter(); run(a, out, n // 4); ts.append(time.perf_counter() - t)
        return n / min(ts) / 1e9
    d = devalloc(N); print("kernel read GPU memory       %7.1f GB/s" % bw(d))
    h = P(); r = (f("cuMemHostAlloc")(C.byref(h), sz(N), 2) if cuda else f("hipHostMalloc")(C.byref(h), sz(N), 0))
    if r == 0:
        C.memset(h, 5, N); hd = u64()
        r = f("cuMemHostGetDevicePointer_v2" if cuda else "hipHostGetDevicePointer")(C.byref(hd), h, 0)
        if r == 0: print("kernel read pinned host copy %7.1f GB/s (own address, no shared range)" % bw(hd.value))
        else: print("pinned host pointer:", es(r))
    # the question: one range, page 0 on the GPU, page 1 in host memory
    def prop(t, i): x = Prop(); x.type = 1; x.loc.type = t; x.loc.id = i; return x
    pd = prop(1, 0); gd = sz(); r = f(p + "MemGetAllocationGranularity")(C.byref(gd), C.byref(pd), 1); print("granularity GPU", gd.value if r == 0 else es(r))
    yes = False
    for t, i, label in ((3, 0, "HOST_NUMA node 0"), (2, 0, "HOST"), (4, 0, "HOST_NUMA_CURRENT")):
        try:
            ph = prop(t, i); gh = sz(); r = f(p + "MemGetAllocationGranularity")(C.byref(gh), C.byref(ph), 1)
            if r: print("%-18s granularity: %s" % (label, es(r)))
            g = max(gd.value, gh.value if r == 0 else 0) or 2 * MiB; n = (N + g - 1) // g * g
            hh = u64(); r = f(p + "MemCreate")(C.byref(hh), sz(n), C.byref(ph), u64(0))
            if r: print("%-18s create: %s" % (label, es(r))); continue
            dh = u64(); ck("create GPU", f(p + "MemCreate")(C.byref(dh), sz(n), C.byref(pd), u64(0)))
            va = u64(); ck("reserve", f(p + "MemAddressReserve")(C.byref(va), sz(2 * n), sz(g), u64(0), u64(0)))
            ck("map GPU", f(p + "MemMap")(u64(va.value), sz(n), sz(0), dh, u64(0)))
            r = f(p + "MemMap")(u64(va.value + n), sz(n), sz(0), hh, u64(0))
            if r: print("%-18s map: %s" % (label, es(r))); continue
            a = Acc(); a.loc.type = 1; a.loc.id = 0; a.flags = 3
            ck("access GPU part", f(p + "MemSetAccess")(u64(va.value), sz(n), C.byref(a), sz(1)))
            r = f(p + "MemSetAccess")(u64(va.value + n), sz(n), C.byref(a), sz(1))
            if r: print("%-18s access: %s" % (label, es(r))); continue
            # one kernel across the border: 1 MiB on either side
            m = MiB // 4 * 2; src = (C.c_uint32 * m)(*range(m)); s = devalloc(2 * MiB); upload(s, src, 2 * MiB); mid = va.value + n - MiB
            run(s, mid, m); run(mid, out, m); got = (C.c_uint32 * m)(); download(got, out, 2 * MiB)
            ok = all(got[k] == k + 2 for k in range(m))
            print("%-18s MAPPED: one kernel wrote and one read across the border: %s; read GPU page %.1f GB/s, host page %.1f GB/s" % (label, "CORRECT" if ok else "WRONG", bw(va.value, n), bw(va.value + n, n)))
            # swap: unmap the host page, map a second GPU page at the same address (what the window does when it moves)
            d2 = u64(); ck("create 2", f(p + "MemCreate")(C.byref(d2), sz(n), C.byref(pd), u64(0)))
            t0 = time.perf_counter(); ck("unmap", f(p + "MemUnmap")(u64(va.value + n), sz(n))); ck("remap", f(p + "MemMap")(u64(va.value + n), sz(n), sz(0), d2, u64(0)))
            ck("access 2", f(p + "MemSetAccess")(u64(va.value + n), sz(n), C.byref(a), sz(1))); t1 = time.perf_counter()
            run(s, mid, m); run(mid, out, m); download(got, out, 2 * MiB)
            print("%-18s page swap: %s, %.0f us" % (label, "CORRECT" if all(got[k] == k + 2 for k in range(m)) else "WRONG", (t1 - t0) * 1e6))
            yes = yes or ok
        except RuntimeError as e: print("%-18s %s" % (label, e))
        except AttributeError as e: print("%-18s missing function %s" % (label, e))
    if not cuda and not W: yes = hsa(run, bw, devalloc, upload, download, ck) or yes
    # how much host memory can be pinned at all (4 GiB steps; stops at half of the RAM)
    tot = 0; lim = int(os.environ.get("PIN_GIB", "0"))
    while tot < lim:
        hp = P(); r = f("cuMemHostAlloc")(C.byref(hp), sz(1 << 30), 2) if cuda else f("hipHostMalloc")(C.byref(hp), sz(1 << 30), 0)
        if r: print("pinning stops at %d GiB: %s" % (tot, es(r))); break
        tot += 1
    else:
        if lim: print("pinned %d GiB without an error" % tot)
    print("ANSWER", api, "YES" if yes else "NO")
    return 0

def hsa(run, bw, devalloc, upload, download, ck):
    """The layer under HIP: does ROCr map a system-memory handle?"""
    try: H = C.CDLL("libhsa-runtime64.so.1")
    except OSError:
        try: H = C.CDLL("/opt/rocm/lib/libhsa-runtime64.so.1")
        except OSError as e: print("ROCr", e); return False
    H.hsa_init(); ag = []; CB = C.CFUNCTYPE(C.c_int, u64, P)
    def cb(a, _): 
        t = C.c_int(); H.hsa_agent_get_info(u64(a), 17, C.byref(t)); ag.append((a, t.value)); return 0
    c1 = CB(cb); H.hsa_iterate_agents(c1, None)
    pools = {}
    for a, t in ag:
        lst = []
        def cp(pool, _):
            s, fl, al, size = C.c_int(), C.c_uint32(), C.c_bool(), sz()
            H.hsa_amd_memory_pool_get_info(u64(pool), 0, C.byref(s)); H.hsa_amd_memory_pool_get_info(u64(pool), 1, C.byref(fl))
            H.hsa_amd_memory_pool_get_info(u64(pool), 2, C.byref(size)); H.hsa_amd_memory_pool_get_info(u64(pool), 5, C.byref(al))
            if s.value == 0 and al.value: lst.append((pool, fl.value, size.value))
            return 0
        c2 = CB(cp); H.hsa_amd_agent_iterate_memory_pools(u64(a), c2, None); pools[a] = lst
    gpu = [a for a, t in ag if t == 1][0]; cpu = [a for a, t in ag if t == 0][0]
    class D(C.Structure): _fields_ = [("perm", C.c_int), ("agent", u64)]
    ok_any = False; n = 64 << 20
    for pool, fl, size in pools[cpu]:
        h = u64(); r = H.hsa_amd_vmem_handle_create(u64(pool), sz(n), 1, u64(0), C.byref(h))
        tag = "ROCr host pool flags 0x%x" % fl
        if r: print(tag, "handle_create 0x%x" % r); continue
        dh = u64(); r = H.hsa_amd_vmem_handle_create(u64(pools[gpu][0][0]), sz(n), 1, u64(0), C.byref(dh))
        va = P(); r1 = H.hsa_amd_vmem_address_reserve(C.byref(va), sz(2 * n), u64(0), u64(0))
        r2 = H.hsa_amd_vmem_map(P(va.value), sz(n), sz(0), dh, u64(0)); r3 = H.hsa_amd_vmem_map(P(va.value + n), sz(n), sz(0), h, u64(0))
        d = D(3, gpu); r4 = H.hsa_amd_vmem_set_access(P(va.value), sz(n), C.byref(d), sz(1)); r5 = H.hsa_amd_vmem_set_access(P(va.value + n), sz(n), C.byref(d), sz(1))
        print(tag, "create/reserve/map/map/access/access", *("0x%x" % x for x in (r, r1, r2, r3, r4, r5)))
        if any((r, r1, r2, r3, r4, r5)): continue
        try:
            m = (1 << 20) // 2; src = (C.c_uint32 * m)(*range(m)); s = devalloc(2 << 20); upload(s, src, 2 << 20); mid = va.value + n - (1 << 20)
            o = devalloc(2 << 20); run(s, mid, m); run(mid, o, m); got = (C.c_uint32 * m)(); download(got, o, 2 << 20)
            ok = all(got[k] == k + 2 for k in range(m))
            print(tag, "across the border:", "CORRECT" if ok else "WRONG", "read GPU %.1f GB/s host %.1f GB/s" % (bw(va.value), bw(va.value + n))); ok_any |= ok
        except RuntimeError as e: print(tag, e)
    return ok_any
sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "cuda"))
