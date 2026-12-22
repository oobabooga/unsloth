"""Host with free RAM: what does numpy without huge page requests cost? Also: which libraries ask for huge pages (smaps flag hg)."""
import io, json, os, re, statistics as st, sys, time
import numpy as np
from PIL import Image
try: import torch
except ImportError: torch = None
try: import av
except ImportError: av = None
rd = lambda p: open(p).read().strip()
S = (getattr(np, "_core", None) or np.core).multiarray._set_madvise_hugepage
mi = {l.split(":")[0]: int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if "kB" in l}
print("HOST", os.uname().release, "cpu", os.cpu_count(), "RAM", round(mi["MemTotal"], 1), "free", round(mi["MemFree"], 1), "avail", round(mi["MemAvailable"], 1), "enabled", rd("/sys/kernel/mm/transparent_hugepage/enabled"), "defrag", rd("/sys/kernel/mm/transparent_hugepage/defrag"), "numpy", np.__version__, "torch", torch and torch.__version__, "PIL", Image.__version__ if hasattr(Image, "__version__") else "", "av", av and av.__version__, flush=True)
if torch: torch.set_num_threads(2)
g = np.random.default_rng(0); y, x = np.mgrid[0:2048, 0:2048]
pic = np.stack([(x // 8 + g.integers(0, 6, x.shape)) % 256, (y // 8) % 256, ((x + y) // 16) % 256], -1).astype(np.uint8); im = Image.fromarray(pic); clip = np.tile(pic[:544, :960], (124, 1, 1, 1))
def hg():
    n = 0; size = 0
    for l in open("/proc/self/smaps"):
        if l.startswith("Size:"): size = int(l.split()[1])
        elif l.startswith("VmFlags:") and " hg" in l: n += size
    return n >> 10
def pyav():
    f = av.VideoFrame.from_ndarray(pic, format="rgb24"); return f, f.reformat(format="yuv420p"), f.to_ndarray(format="rgb24")
def safet():
    from safetensors.torch import load_file, save_file
    p = "/tmp/pst.safetensors"; save_file({"a": torch.zeros(50 << 20, dtype=torch.uint8)}, p); t = load_file(p)["a"]; t.sum(); os.remove(p); return t
libs = {"numpy 50 MB": lambda: np.ones(50 << 20, np.uint8), "Pillow resize 4096": lambda: im.resize((4096, 4096)), "Pillow new+tobytes": lambda: (lambda i: (i, i.tobytes()))(Image.new("RGB", (4096, 4096)))}
if torch: libs |= {"torch.ones 50 MB": lambda: torch.ones(50 << 20, dtype=torch.uint8), "torch float()/255": lambda: torch.from_numpy(pic).float() / 255, "torch interpolate": lambda: torch.nn.functional.interpolate(torch.from_numpy(pic).permute(2, 0, 1)[None].float(), size=(2016, 2016), mode="area")}
if torch: libs["safetensors load"] = safet
if av: libs["PyAV frame 2048 (numpy output part)"] = pyav
if "--no-libs" not in sys.argv:
    for on in (True, False):
        S(on)
        for n, f in libs.items():
            a = hg()
            try: k = f(); print("HG", "numpy_request", on, n, "asks for huge pages on", hg() - a, "MB", flush=True); del k
            except Exception as e: print("HG", n, repr(e)[:100])
def prep(): a = np.asarray(im).astype(np.float32) / 255.0; Image.fromarray(np.clip(255.0 * a, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)
def png(): Image.fromarray(np.array(pic)).save(io.BytesIO(), "PNG")
def png1(): Image.fromarray(np.array(pic)).save(io.BytesIO(), "PNG", compress_level=1)
def dec(): np.array(Image.open(io.BytesIO(PNG)).convert("RGB")).astype(np.float32)
b = io.BytesIO(); im.save(b, "PNG", compress_level=1); PNG = b.getvalue()
def picture(): prep(); png()
def chat(): a = np.asarray(im.resize((1536, 1536))).astype(np.float32); a = (a / 255.0 - .5) / .5; a.transpose(2, 0, 1).copy()
def clip_enc():  # the CPU side of saving a clip: float frames to uint8, then per frame work
    f = clip[:31].astype(np.float32); f /= 255.0; (f * 255.0).round().astype(np.uint8)
cases = {"clip copy 194 MB": lambda: clip.copy(), "uint8 to float 50 MB": lambda: pic.astype(np.float32), "reference preparation": prep, "png encode": png, "png encode level 1": png1, "png decode + float": dec, "whole picture (prep + png)": picture, "chat vision input": chat, "clip float to uint8": clip_enc}
R = {}
S(True); [f() for f in cases.values()]
for rep in range(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4):
    for on in (True, False, False, True):
        S(on)
        for n, f in cases.items(): t = time.perf_counter(); c = time.process_time(); f(); R.setdefault((n, on), []).append((time.perf_counter() - t, time.process_time() - c))
for n in cases:
    a, b_ = ([q[0] * 1e3 for q in R[n, o]] for o in (True, False)); ma, mb = st.median(a), st.median(b_)
    print(f"FREE {n:28s} on {ma:8.1f} ms  off {mb:8.1f} ms  {(mb / ma - 1) * 100:+6.1f}%  ({mb - ma:+.1f} ms)  A/A on: {st.median(a[::2]):.1f} / {st.median(a[1::2]):.1f}", flush=True)
