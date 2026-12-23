"""One fresh process: the first load of the embedder while the sandbox check forks. Mode: both | embed | probe."""
import faulthandler, os, sys, threading, time
import ctypes, subprocess; ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0)   # let py-spy look in
faulthandler.enable(); mode = sys.argv[1]; sys.path.insert(0, os.environ["STUDIO_BACKEND"]); os.chdir(os.environ["STUDIO_BACKEND"])
from core.inference import os_sandbox as O, sandbox_probe as P
import core.rag.embeddings as E
print("TREE", E.__file__, flush=True); stop = threading.Event(); N = [0]; first = []
def probes():
    while not stop.is_set():
        r = O.refresh_tool_isolation("terminal", force=True); N[0] += 1
        if not first: first.append(r)
if mode == "hangtest": print("BEAT hangtest", flush=True); time.sleep(10000)
def forks():
    """The same start as the sandbox check's (preexec_fn, own session), as often as it goes."""
    while not stop.is_set(): subprocess.run(["true"], preexec_fn=P._probe_preexec, start_new_session=True, capture_output=True); N[0] += 1
def beat():
    while not stop.is_set(): print("BEAT", N[0], flush=True); time.sleep(1)
LOOP = mode.startswith("loop"); mode = mode[4:] if LOOP else mode
if mode != "embed": threading.Thread(target=forks if mode == "fork" else probes, daemon=True).start()
threading.Thread(target=beat, daemon=True).start(); t = time.time()
if LOOP:   # the warm-up between turns: batches of 16 earlier messages, one after the other
    text = " ".join(f"worker {i} finished step {i * 7} without errors" for i in range(60)); K = 0; E.encode([text]); N[0] = 0; t = time.time()
    while time.time() - t < 25: E.encode([f"{K} {j} {text}" for j in range(16)]); K += 1
    print("ENCODED batches", K, flush=True)
elif mode != "probe": v = E.encode(["the disk Q1153 is failing"] * 4); print("ENCODED", len(v), type(E._get_backend()).__name__, round(time.time() - t, 1), flush=True)
else: time.sleep(8)
stop.set(); print("DONE probes", N[0], "isolated", first[:1], round(time.time() - t, 1), flush=True); os._exit(0)
