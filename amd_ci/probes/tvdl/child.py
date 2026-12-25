"""child.py BACKEND MODE DELAY_MS OUT: one new process, the Radeon build threads beside one library load."""
import ctypes, faulthandler, json, os, sys, threading, time
backend, mode, delay, out = sys.argv[1], sys.argv[2], float(sys.argv[3]) / 1e3, sys.argv[4]
faulthandler.dump_traceback_later(22, exit = True, file = open(out + ".stacks", "w"))
sys.path.insert(0, backend)
import torch
r = {"mode": mode, "delay_ms": delay * 1e3, "dl": []}
save = lambda: open(out, "w").write(json.dumps(r))
import psutil
rss = lambda: psutil.Process().memory_info().rss >> 20
torch.cuda.is_available(); torch.cuda.mem_get_info(0)
def timed(name):
    m, t = rss(), time.perf_counter(); __import__(name); r[name] = [round(time.perf_counter() - t, 3), rss() - m]
if mode == "cost":
    import torch._dynamo
    n = set(sys.modules); timed("bitsandbytes"); r["bnb_modules"] = len(set(sys.modules) - n); timed("torchvision"); r["ok"] = True; save(); os._exit(0)
import core.inference.diffusion_native_w8a8_rdna as rdna
real_load = getattr(rdna, "load_card_libraries", None)
if mode in ("tv", "both"): import bitsandbytes
if mode == "both": import torchvision
if mode != "fix" and real_load: rdna.load_card_libraries = lambda: None
T = {}
real_init = ctypes.CDLL.__init__
WANT = {"bnb": ("bitsandbytes",), "tv": ("torchvision",)}.get(mode, ())
def init(self, name, *a, **k):
    n = str(name).replace("\\", "/"); lib = any(x in n for x in ("bitsandbytes", "torchvision"))
    if any(x in n for x in WANT) and not n.endswith(("image.so", "image_stable.so", "image.pyd")):
        r["met"] = there.wait(20); near.set(); time.sleep(delay); save()
    t = time.time(); real_init(self, name, *a, **k)
    if lib: r["dl"].append([n.split("/")[-1], round(t, 3), round(time.time() - t, 3)])
ctypes.CDLL.__init__ = init
there, near = threading.Event(), threading.Event()
import core.inference.diffusion_convrot as cr
table = cr.build_convrot_hadamard
def hadamard(*x, **k):
    if WANT and not near.is_set(): there.set(); near.wait(20)
    t = time.time(); v = table(*x, **k); r.setdefault("first_table", [round(t - T["b0"], 4), round(time.time() - t, 4)]); return v
cr.build_convrot_hadamard = hadamard
def build():
    T["b0"] = time.time(); r["build"] = rdna._build_probe_kernels(torch.device("cuda", 0)); T["b1"] = time.time()
b = threading.Thread(target = build)
b.start()
t = time.time()
if mode == "bnb": import bitsandbytes
if mode == "tv": import torchvision
if mode in ("both", "load", "fix"):
    from diffusers import Flux2KleinPipeline, ZImagePipeline
r["import_s"] = round(time.time() - t, 3)
b.join()
r["dl"] = [[n, round(t - T["b0"], 3), d] for n, t, d in r["dl"]]; r["build_s"] = round(T["b1"] - T["b0"], 3); r["tv_loaded"] = "torchvision" in sys.modules; r["ok"] = True
save()
if os.environ.get("TVDL_DRAIN") == "1":
    from utils.gpu_exit_drain import drain_gpu_before_exit
    drain_gpu_before_exit(0)
os._exit(0)
