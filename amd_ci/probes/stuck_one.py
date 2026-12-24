"""Fresh process: starts with preexec_fn all through the first load of the embedder. A start stuck for 5 s: native stacks of the child and of this process."""
import ctypes, os, subprocess, sys, threading, time
ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0); HERE = os.path.dirname(os.path.abspath(sys.argv[0])); sys.path.insert(0, os.environ["STUDIO_BACKEND"]); os.chdir(os.environ["STUDIO_BACKEND"]); PY = HERE + "/pyspy/bin/py-spy" if len(sys.argv) > 1 else os.environ["WORKSPACE"] + "/temp/pyspy/bin/py-spy"; tag = os.environ.get("TAG", "amd")
from core.inference import sandbox_probe as P; import core.rag.embeddings as E
N = [0]; at = [time.time()]; stop = threading.Event(); phase = ["load"]
def forks():
    while not stop.is_set(): at[0] = time.time(); subprocess.run(["true"], preexec_fn=P._probe_preexec, start_new_session=True, capture_output=True); N[0] += 1
def watch():
    while not stop.is_set():
        time.sleep(1)
        if time.time() - at[0] > float(os.environ.get("LIMIT", "20")):
            kids = [int(x) for t in os.listdir("/proc/self/task") for x in open(f"/proc/self/task/{t}/children").read().split()]; print("STUCK after", N[0], "in", phase[0], "children", [(k, open(f"/proc/{k}/comm").read().strip(), open(f"/proc/{k}/wchan").read()) for k in kids], flush=True)
            with open(os.environ["STACKS"], "w") as o:
                for k in kids + [os.getpid()]: o.write(f"##### {k}\n"); o.flush(); subprocess.run([PY, "dump", "--native", "--pid", str(k)], stdout=o, stderr=o, timeout=60)
            os._exit(3)
threading.Thread(target=forks, daemon=True).start(); threading.Thread(target=watch, daemon=True).start(); t = time.time()
LONG = " ".join(f"worker {i} finished step {i * 7} without errors" for i in range(60))
if sys.argv[1] == "stuckload": E._get(None); a = N[0]
else: E.encode([LONG]); phase[0] = "encode"; a = N[0]; E.encode([LONG] * 32)
stop.set(); print("OK", tag, "starts while loading", a, "all", N[0], round(time.time() - t, 1), flush=True); os._exit(0)
