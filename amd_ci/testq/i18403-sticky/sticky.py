"""What do matmuls say after a GPU memory fault? Good matmuls, one kernel that reads an address that is not mapped, matmuls again."""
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

def child(fault):
    import torch
    p = torch.cuda.get_device_properties(0)
    print("CARD", getattr(p, "gcnArchName", p.name), torch.__version__, "hip", torch.version.hip, "blas", torch.backends.cuda.preferred_blas_library(), flush = True)
    a, b = (torch.randn(*s, device = "cuda").half() for s in ((377, 4096), (4096, 1024)))
    c, x = torch.empty(377, 1024, device = "cuda", dtype = torch.half), torch.zeros(4, device = "cuda")
    y = torch.empty(1 << 20, device = "cuda")
    for _ in range(140): torch.mm(a, b, out = c)
    torch.cuda.synchronize(); print("GOOD 140", c.isfinite().all().item(), flush = True)
    if fault:
        bad = at_address(torch, 0x100000000000, 1 << 20, x)
        try: torch.add(bad, 1, out = y); time.sleep(3)
        except Exception as e: print("FAULT KERNEL", type(e).__name__, str(e)[:120].replace("\n", " "), flush = True)
    def one(where):
        try: torch.mm(a, b, out = c); print("AFTER", where, "no error raised", flush = True)
        except Exception as e: print("AFTER", where, type(e).__name__, str(e)[:160].replace("\n", " "), flush = True)
    one("main thread"); t = threading.Thread(target = one, args = ("other thread",)); t.start(); t.join()
    os._exit(0)

if __name__ == "__main__":
    if len(sys.argv) > 1: child(sys.argv[1] == "fault")
    out = {}
    for name, env in (("default", {}), ("hipBLASLt", {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}), ("rocBLAS", {"TORCH_BLAS_PREFER_HIPBLASLT": "0"}), ("rocBLAS alone", {"TORCH_BLAS_PREFER_HIPBLASLT": "0", "ROCBLAS_USE_HIPBLASLT": "0"})):
        for mode in ("fault", "none"):
            r = subprocess.run([sys.executable, __file__, mode], env = {**os.environ, **env}, capture_output = True, text = True, timeout = 280)
            t = r.stdout + r.stderr; out[f"{name} / {mode}"] = {"rc": r.returncode, "tensile_text": "Could not initialize Tensile host" in t, "map_text": "unordered_map::at" in t, "tail": t[-1800:]}
            print("=====", name, mode, "rc", r.returncode, "tensile host text", "Could not initialize Tensile host" in t, flush = True); print(t[-1800:], flush = True)
    d = os.environ.get("TESTQ_OUT"); d and json.dump(out, open(os.path.join(d, "sticky.json"), "w"), indent = 1)
    f = [v for k, v in out.items() if k.endswith("fault")]; n = [v for k, v in out.items() if k.endswith("none")]
    print("STICKY text after a fault:", sum(v["map_text"] for v in f), "of", len(f), "| without a fault:", sum(v["map_text"] for v in n), "of", len(n), flush = True)
