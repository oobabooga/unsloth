"""One process: seconds and processor seconds of the document embedder (sentence-transformers on the CPU) by batch size, in the app's own call."""
import importlib, inspect, os, platform, random, statistics as S, sys, tempfile, time
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(dir=os.environ.get("P0_TMP") or None); os.environ.update(RAG_EMBED_BACKEND="sentence-transformers", RAG_EMBED_DEVICE="cpu", TOKENIZERS_PARALLELISM="false")
backend, label = sys.argv[1:3]; sys.path.insert(0, backend)
from utils import cpu_threads
cpu_threads.configure_cpu_threads()
if sys.platform == "win32":  # as in the app: stand-ins for packages Studio leaves out on Windows
    import importlib.util as U
    sp = U.spec_from_file_location("_stand_ins", os.path.join(backend, "..", "..", "unsloth", "_windows_without_scipy.py")); mod = U.module_from_spec(sp); sp.loader.exec_module(mod); mod.install()
import psutil
from core.rag import embeddings as E
MODEL = os.environ["MODEL"]; e0 = E.encode; E_encode = lambda x, **k: e0(x, model_name=MODEL, **k)
paras = []
for m in "argparse ast asyncio collections configparser contextlib csv datetime decimal difflib email functools gettext glob html inspect ipaddress json logging mailbox optparse os pathlib pickle platform random re sched shutil socket sqlite3 ssl statistics string struct subprocess tarfile tempfile textwrap threading timeit traceback types typing unittest uuid warnings weakref zipfile".split():
    mod = importlib.import_module(m)
    for o in [mod, *[v for k, v in sorted(vars(mod).items()) if not k.startswith("_") and callable(v) and getattr(v, "__module__", "") == m][:12]]:
        paras += [q for q in (" ".join(p.split()) for p in (inspect.getdoc(o) or "").split("\n\n")) if 120 < len(q) < 600]
paras = sorted(set(paras)); rng = random.Random(5)
def words(chars):
    out, n = [], 0
    while n < chars: p = f"({rng.randrange(1000, 9999)}) " + rng.choice(paras); out.append(p); n += len(p) + 1
    return "\n".join(out)[:chars]
E_encode(["warm up"]); import torch
threads = E._on_torch_thread(torch.get_num_threads) if hasattr(E, "_on_torch_thread") else torch.get_num_threads()
print("RUN", label, platform.system(), "torch", torch.__version__, "mkl", torch.backends.mkl.is_available(), "cores", os.cpu_count(), "physical", psutil.cpu_count(logical=False), "usable", len(psutil.Process().cpu_affinity()) if hasattr(psutil.Process(), "cpu_affinity") else None, "threads", threads, "backend", type(E._backend).__name__, "machine busy %", psutil.cpu_percent(1.0), flush=True)
def blas(n):
    """Threads of the math library torch links to, set while running; None = not found."""
    import ctypes
    try:
        if sys.platform == "win32":
            get = ctypes.WinDLL("kernel32").GetModuleHandleW; get.argtypes = [ctypes.c_wchar_p]; get.restype = ctypes.c_void_p; h = get("rocm-openblas.dll")
            lib = ctypes.CDLL("rocm-openblas.dll", handle=h) if h else None
        else: lib = ctypes.CDLL("librocm-openblas.so.0", mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
        if lib is None: return None
        before = lib.openblas_get_num_threads()
        if n: lib.openblas_set_num_threads(n)
        return before, lib.openblas_get_num_threads()
    except Exception as e: return repr(e)[:200]
rt = int(os.environ.get("BLAS_RT") or 0); print("BLAS", label, "threads before, after:", E._on_torch_thread(blas, rt), flush=True)
import numpy as np
fixed = E_encode([" ".join(paras[k:k + 5])[:1200] for k in range(0, 80, 5)], normalize=True); keep = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_" + MODEL.replace("/", "_") + ".npy")
if os.path.exists(keep): b = np.load(keep); print("SAME", label, "largest difference", float(np.abs(b - fixed).max()), "lowest cosine", float((b * fixed).sum(1).min()), flush=True)
else: np.save(keep, fixed)
if os.environ.get("SHOW"): print("INFO " + " | ".join(x.strip() for x in torch.__config__.parallel_info().splitlines() if x.strip())[:900], flush=True)
small = "small" in MODEL or "MiniLM" in MODEL
for n in ((1, 4, 16, 64) if small else (1, 4, 16)):
    t = []
    for _ in range((12 if n < 16 else 5) if small else (6 if n < 16 else 3)):
        x = [words(1200) for _ in range(n)]; c, s = time.process_time(), time.perf_counter(); E_encode(x, normalize=True); t.append((time.perf_counter() - s, time.process_time() - c))
    w, c = S.median(v[0] for v in t), S.median(v[1] for v in t)
    print(f"THR {label} threads {threads} batch {n}: {w:.3f} s ({min(v[0] for v in t):.3f}-{max(v[0] for v in t):.3f}), cpu s per 1000 chunks {c / n * 1000:.0f}", flush=True)
os._exit(0)
