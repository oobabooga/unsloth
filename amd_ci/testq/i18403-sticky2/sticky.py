"""What does a matmul say when the GPU has just had a memory fault? Good matmuls, then one kernel that reads an address that is
not mapped, while the program keeps sending matmuls. PyTorch checks the GPU between calls; the fault can also land between its
check and the library's own lookup, as in a training where kernels run seconds behind the program."""
import ctypes, json, os, subprocess, sys, threading, time

class DLDevice(ctypes.Structure): _fields_ = [("t", ctypes.c_int), ("i", ctypes.c_int)]
class DLType(ctypes.Structure): _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]
class DLTensor(ctypes.Structure): _fields_ = [("data", ctypes.c_void_p), ("dev", DLDevice), ("ndim", ctypes.c_int), ("dt", DLType), ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)), ("off", ctypes.c_uint64)]
class DLManaged(ctypes.Structure): _fields_ = [("t", DLTensor), ("ctx", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]
KEEP = []

def at_address(torch, address, n, template):
    kind = torch.utils.dlpack.to_dlpack(template)
    get = ctypes.pythonapi.PyCapsule_GetPointer; get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    dev = ctypes.cast(get(kind, b"dltensor"), ctypes.POINTER(DLManaged)).contents.t.dev
    shape, strides = (ctypes.c_int64 * 1)(n), (ctypes.c_int64 * 1)(1)
    m = DLManaged(DLTensor(address, DLDevice(dev.t, dev.i), 1, DLType(2, 32, 1), shape, strides, 0), None, None)
    new = ctypes.pythonapi.PyCapsule_New; new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    KEEP.extend([shape, strides, m, kind])
    return torch.from_dlpack(new(ctypes.addressof(m), b"dltensor", None))

def child(fault, wait):
    import torch
    p = torch.cuda.get_device_properties(0)
    print("CARD", getattr(p, "gcnArchName", p.name), torch.__version__, "hip", torch.version.hip, "blas", torch.backends.cuda.preferred_blas_library(), flush = True)
    a, b = (torch.randn(*s, device = "cuda").half() for s in ((31, 4096), (4096, 16)))
    big = torch.randn(4096, 4096, device = "cuda"); c, x = torch.empty(31, 16, device = "cuda", dtype = torch.half), torch.zeros(4, device = "cuda")
    y = torch.empty(1 << 20, device = "cuda")
    for _ in range(140): torch.mm(a, b, out = c)
    torch.cuda.synchronize(); print("GOOD 140", flush = True)
    for _ in range(wait): big = torch.mm(big, big).mul_(1e-3)      # the GPU is busy, so the bad kernel starts while matmuls are being sent
    if fault: torch.add(at_address(torch, 0x100000000000, 1 << 20, x), 1, out = y)
    n = 0
    try:
        while n < 60000: torch.mm(a, b, out = c); n += 1
        torch.cuda.synchronize(); print("ENDED no error after", n, flush = True)
    except Exception as e: print("ENDED", n, "matmuls sent |", type(e).__name__, str(e)[:110].replace("\n", " "), flush = True)
    os._exit(0)

if __name__ == "__main__":
    if len(sys.argv) > 1: child(sys.argv[1] == "fault", int(sys.argv[2]))
    out, count = [], {}
    N = int(os.environ.get("TRIES", 12)); T0 = time.time()
    for mode in ("fault", "none"):
        for lib in ("1", "0"):
            for k in range(N if mode == "fault" else 2):
                if time.time() - T0 > 900: break
                try: r = subprocess.run([sys.executable, __file__, mode, str(k % 6)], env = {**os.environ, "TORCH_BLAS_PREFER_HIPBLASLT": lib}, capture_output = True, text = True, timeout = 90)
                except subprocess.TimeoutExpired: print("TIMEOUT", mode, lib, k, flush = True); continue
                t = r.stdout + r.stderr; hit = "Could not initialize Tensile host" in t and "unordered_map::at" in t
                key = mode + (" hipBLASLt" if lib == "1" else " rocBLAS"); q = count.setdefault(key, [0, 0]); q[0] += hit; q[1] += 1; out.append({"case": key, "wait": k % 6, "rc": r.returncode, "text": hit, "tail": t[-900:]})
                if q[1] == 1 or hit and q[0] == 1: print("=====", key, "rc", r.returncode, "report A's text:", hit); print(t[-900:], flush = True)
    d = os.environ.get("TESTQ_OUT"); json.dump({"count": count, "runs": out}, open(os.path.join(d or "out", "sticky.json"), "w"), indent = 1)
    print("STICKY report A's text, runs with it of all runs:", count, flush = True)
