"""hiprtc + ctypes host side for hip_sage.hip.cpp: q / k / v bf16 [1, S, H, 128] views (last stride 1) -> bf16 [1, S, H, 128]."""
import ctypes as C, os, sys, time, glob
HERE = os.path.dirname(os.path.abspath(__file__))
NS = "sd_hip::sage::"
NAMES = [NS + x for x in (
    "channel_stats<128, sd_hip::sage::Kernel::FP16>", "reduce_stats<128, sd_hip::sage::Kernel::FP16>",
    "quantize_rows<128, false>", "quantize_rows<128, true>", "attention<128, sd_hip::sage::Kernel::FP8>",
    "quantize_fp8_values<8, 1024, 16>", "quantize_fp8_values<4, 1024, 16>",
    "rotary_quantize<false>", "rotary_quantize<true>", "rotary_key_stats")]
class Input(C.Structure): _fields_ = [("data", C.c_void_p), ("token", C.c_size_t), ("head", C.c_size_t), ("batch", C.c_size_t), ("f16", C.c_bool)]
class Problem(C.Structure): _fields_ = [("q", Input), ("k", Input), ("v", Input), ("out", C.c_void_p)] + [(n, C.c_int) for n in ("dim", "lq", "lk", "hq", "hk", "batch")] + [("scale", C.c_float), ("v_scale", C.c_float)]
class Work(C.Structure): _fields_ = [(n, C.c_void_p) for n in ("q", "k", "v", "q_scale", "k_scale", "k_mean", "v_scale", "v_mean")] + [("size", C.c_size_t)]
class Rot(C.Structure): _fields_ = [("x", Input), ("weight", C.c_void_p), ("cs", C.c_void_p), ("sn", C.c_void_p), ("eps", C.c_float), ("half_dim", C.c_int)]
def lib(name):
    try:
        import torch  # the ROCm wheel loads its own copies: take the loaded one
        for line in open("/proc/self/maps"):
            if f"/{name}.so" in line: return C.CDLL(line.split()[-1])
        for base in sys.path + [os.path.dirname(torch.__file__) + "/lib"]:
            for p in glob.glob(os.path.join(base, "_rocm_sdk_core/lib", name + ".so*")) + glob.glob(os.path.join(base, name + ".so*")): return C.CDLL(p)
    except Exception: pass
    return C.CDLL(name + ".so")
def compile(arch, src = None, opts = ()):
    rtc = lib("libhiprtc"); src = src or open(os.path.join(HERE, "hip_sage.hip.cpp"), "rb").read()
    p = C.c_void_p(); t0 = time.time()
    assert rtc.hiprtcCreateProgram(C.byref(p), src, b"hip_sage", 0, None, None) == 0
    for n in NAMES: assert rtc.hiprtcAddNameExpression(p, n.encode()) == 0, n
    o = [f"--offload-arch={arch}".encode(), b"-O3", b"-std=c++17", b"-ffast-math", b"-fno-finite-math-only", b"-mno-wavefrontsize64", *opts]
    rc = rtc.hiprtcCompileProgram(p, len(o), (C.c_char_p * len(o))(*o))
    n = C.c_size_t(); rtc.hiprtcGetProgramLogSize(p, C.byref(n)); log = C.create_string_buffer(n.value + 1); rtc.hiprtcGetProgramLog(p, log)
    if rc: raise RuntimeError(f"hiprtc rc={rc}\n" + log.value.decode()[:6000])
    low = {}
    for x in NAMES:
        s = C.c_char_p(); assert rtc.hiprtcGetLoweredName(p, x.encode(), C.byref(s)) == 0, x; low[x[len(NS):]] = s.value
    n = C.c_size_t(); rtc.hiprtcGetCodeSize(p, C.byref(n)); code = C.create_string_buffer(n.value); rtc.hiprtcGetCode(p, code)
    return code, low, round(time.time() - t0, 2)
class Sage:
    def __init__(self, arch):
        self.code, self.low, self.compile_s = compile(arch)
        self.hip = lib("libamdhip64"); m = C.c_void_p()
        assert self.hip.hipModuleLoadData(C.byref(m), self.code) == 0
        self.f = {}
        for k, s in self.low.items():
            f = C.c_void_p(); assert self.hip.hipModuleGetFunction(C.byref(f), m, s) == 0, k; self.f[k] = f
    def go(self, name, grid, block, *args):
        ptr = (C.c_void_p * len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args])
        rc = self.hip.hipModuleLaunchKernel(self.f[name], *(C.c_uint(x) for x in (*grid, block, 1, 1)), C.c_uint(0), self.stream, ptr, None)
        assert rc == 0, (name, rc)
    def work(self, lq, lk, h, dev):
        import torch
        nq, nk = (lq + 15) // 16 * 16 * h, (lk + 63) // 64 * 64 * h; nc = 128 * h; off = []; size = 0
        for b in (nq * 128, nk * 128, nk * 128, nq * 4, nk * 4, nc * 4, nc * 4):
            off.append(size); size += (b + 255) & ~255
        buf = torch.empty(size, dtype = torch.uint8, device = dev); p = buf.data_ptr()
        return buf, Work(*[p + o for o in off], None, size)
    def __call__(self, q, k, v, rot = None):
        import torch
        I, S = C.c_int, 128
        _, lq, h, d = q.shape; lk = k.shape[1]; assert d == 128 and q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.stride(3) == k.stride(3) == v.stride(3) == 1
        self.stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        out = torch.empty((1, lq, h, d), dtype = torch.bfloat16, device = q.device)
        inp = lambda t: Input(t.data_ptr(), t.stride(1), t.stride(2), 0, False)
        P = Problem(inp(q), inp(k), inp(v), out.data_ptr(), d, lq, lk, h, h, 1, 1 / d ** 0.5, 1.0)
        buf, W = self.work(lq, lk, h, q.device); nq, nk = (lq + 15) // 16 * 16, (lk + 63) // 64 * 64; chunks = (lk + 511) // 512
        FP16 = "sd_hip::sage::Kernel::FP16"
        if rot is None:
            self.go("quantize_rows<128, false>", ((nq + 15) // 16, h, 1), 256, P, W, I(nq), I(0))
            nbytes = nk * 128 * 2; group = h if h * nbytes <= 28 << 20 else max(2, (17 << 20) // nbytes); first = 0
            part = Work.from_buffer_copy(W)
            while first < h:
                c = min(group, h - first)
                self.go(f"channel_stats<128, {FP16}>", (chunks * 4, c, 1), 256, P, part, I(first))
                self.go(f"reduce_stats<128, {FP16}>", (c, 1, 1), 128, P, part, I(chunks))
                self.go("quantize_rows<128, true>", (nk // 16, c, 1), 256, P, part, I(nk), I(first))
                part.k += c * nk * 128; part.k_scale += c * nk * 4; part.k_mean += c * 128 * 4; first += c
        else:
            wq, wk, cs, sn, eps = rot
            R = lambda t, w: Rot(inp(t), w.data_ptr(), cs.data_ptr(), sn.data_ptr(), eps, cs.shape[1] // 2)
            rq, rk = R(q, wq), R(k, wk)
            self.go("rotary_quantize<false>", (h, nq // 8, 1), 256, rq, W, I(h), I(lq), I(nq))
            self.go("rotary_key_stats", (chunks, h, 1), 256, rk, W, I(h), I(lk))
            self.go(f"reduce_stats<128, {FP16}>", (h, 1, 1), 128, P, W, I(chunks))
            self.go("rotary_quantize<true>", (h, nk // 8, 1), 256, rk, W, I(h), I(lk), I(nk))
        ch = 8 if nk <= 16384 else 4
        self.go(f"quantize_fp8_values<{ch}, 1024, 16>", (S // ch, h, 1), 1024, P, W, I(nk))
        self.go("attention<128, sd_hip::sage::Kernel::FP8>", ((nq + 63) // 64, h, 1), 128, P, W, I(nq), I(nk))
        return out
if __name__ == "__main__":
    c, low, s = compile(sys.argv[1]); print("ok", len(c), "bytes", s, "s"); open("hip_sage.co", "wb").write(c)
    for k, x in low.items(): print(k, x.decode())
