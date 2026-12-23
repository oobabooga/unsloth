"""The text embedder on this CPU as the tree runs it: texts per second with and without tool starts, and how long a start takes."""
import os, sys, subprocess, threading, time, statistics as st
sys.path.insert(0, os.environ["STUDIO_BACKEND"]); os.chdir(os.environ["STUDIO_BACKEND"])
import numpy as np, torch, core.rag.embeddings as E, utils.process_lifetime as L
print("TREE", E.__file__, flush=True); print("CPUS", os.cpu_count(), len(os.sched_getaffinity(0)), "torch threads", torch.get_num_threads(), "load", os.getloadavg()[0], flush=True)
GATE = hasattr(L, "forks_wait"); CTX = os.environ.get("STARTS", "gate" if GATE else "hang"); E.encode(["x"]); m = E._get(None)
lists = [x for x in m.modules() if type(x).__name__ == "ModuleList"]; print("MODEL", E._name, "layers", max(map(len, lists)), "gate", GATE, flush=True)
def start():
    t = time.perf_counter(); p = subprocess.Popen(["true"], preexec_fn=lambda: None, start_new_session=True); d = (time.perf_counter() - t) * 1000; p.wait(); return d
def show(name, x): x = sorted(x); print(f"RES {name}: median {st.median(x):.0f} ms, max {x[-1]:.0f} (n {len(x)})", flush=True)
show("start, nothing embedded", [start() for _ in range(100)])
def arm(name, words, starts, secs, n=32):
    text = " ".join(f"worker {i} finished step {i * 7} without errors" for i in range(words)); stop = threading.Event(); done = [0]; el = [0.0]
    def work():
        t = time.time()
        while not stop.is_set(): E.encode([f"{done[0]} {j} {text}" for j in range(n)]); done[0] += n
        el[0] = time.time() - t
    th = threading.Thread(target=work, daemon=True); th.start(); t = time.time(); x = []
    while time.time() - t < secs:
        if starts: x.append(start())
        time.sleep(0.5)
    stop.set(); th.join(); print(f"RES {name}, {'starts' if starts else 'no starts'}: {done[0] / el[0]:.2f} texts/s ({done[0]} texts) load {os.getloadavg()[0]:.0f}", flush=True)
    if x: show(f"{name}: a start", x)
S = float(os.environ.get("SECS", "40"))
for rep in range(2):
    arm("long texts", 60, False, S); arm("short texts", 3, False, S / 2)
if GATE or CTX == "mkl":   # without the gate an OpenBLAS build would hang here
    for rep in range(2): arm("long texts", 60, True, S); arm("short texts", 3, True, S / 2)
if getattr(torch.version, "hip", None):   # a lead, not part of the change: the same layers in oneDNN, as on Windows
    T = [f"{j} " + " ".join(f"worker {i} finished step {i * 7} without errors" for i in range(60)) for j in range(32)]; a = E.encode(T); E.runtime_capped_openblas_loaded = lambda: True
    print("RES oneDNN layers", E._route_linears_through_onednn(m), "largest difference", float(np.abs(np.asarray(a) - np.asarray(E.encode(T))).max()), flush=True); arm("long texts in oneDNN", 60, False, S)
print("DONE", flush=True); os._exit(0)
