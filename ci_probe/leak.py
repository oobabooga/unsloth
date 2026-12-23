"""Studio's archive check on a new thread per call, as tool calls run it."""
import glob, os, sys, threading, time
sys.path.insert(0, "studio/backend")
os.environ.update(RAG_EMBED_BACKEND="st", RAG_EMBED_DEVICE="cpu")
import psutil
from core.rag import conversation_archive as ca, embeddings
import torch
p = psutil.Process()
def stat(): m = p.memory_info(); return p.num_threads(), m.private >> 20
res = []
def go(): t = threading.Thread(target=lambda: res.append(ca.reachable())); t.start(); t.join()
print("os", sys.getwindowsversion(), "torch", torch.__version__, "omp threads", torch.get_num_threads(), "archive enabled", ca.enabled())
print("runtimes", [m.path for m in p.memory_maps() if "omp" in m.path.lower()])
go(); print("RESULT after 1 call: threads, private MB =", *stat(), "ok", res, flush=True)
t0 = time.time()
for i in range(2, 201):
    go()
    if i % 40 == 0: print(f"RESULT after {i} calls: threads, private MB =", *stat(), flush=True)
print("RESULT all ok", all(res), "ms/call", round((time.time() - t0) * 1000 / 199, 1), flush=True)
os._exit(0)
