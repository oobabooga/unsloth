"""Runs cells.py in a real ipykernel, with a real interrupt (SIGINT from the client) where a cell prints INTERRUPT NOW."""
import os, sys, time, re, queue
from jupyter_client.manager import start_new_kernel
H = os.path.dirname(os.path.abspath(__file__))
import json, tempfile
# Colab's /etc/ipython names a kernel class that only its own Python has.
START = "import IPython.core.application as a; a.SYSTEM_CONFIG_DIRS[:] = []; a.ENV_CONFIG_DIRS[:] = []; from ipykernel import kernelapp; kernelapp.launch_new_instance()"
J = tempfile.mkdtemp(); os.makedirs(J + "/kernels/own")  # not Colab's own "python3" kernel: that one starts another Python
json.dump(dict(argv = [sys.executable, "-c", START, "-f", "{connection_file}", "--IPKernelApp.kernel_class=ipykernel.ipkernel.IPythonKernel"], display_name = "own", language = "python"), open(J + "/kernels/own/kernel.json", "w"))
os.environ.update(JUPYTER_PATH = J, JUPYTER_RUNTIME_DIR = J, IPYTHONDIR = J + "/ipython"); os.environ.pop("MPLBACKEND", None)
if not os.environ.get("DRY"): import unsloth, unsloth_zoo
paths = list(dict.fromkeys(os.path.dirname(os.path.dirname(os.path.abspath(m.__file__))) for m in (unsloth, unsloth_zoo))) if not os.environ.get("DRY") else []
env = dict(os.environ, PYTHONPATH = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])); src = open(H + "/" + (sys.argv[1] if len(sys.argv) > 1 else "cells.py")).read()
cells = re.split(r"^#CELL ", src, flags = re.M)[1:]; km, kc = start_new_kernel(kernel_name = "own", env = env, startup_timeout = 120); want_error = ("stop", "out of memory", "evaluation", "generate", "error"); bad = 0
for c in cells:
    name, code = c.split("\n", 1); mid = kc.execute(code); err = None; t = time.time(); print("== CELL", name, flush = True); buf = ""
    while True:
        try: m = kc.get_iopub_msg(timeout = 900)
        except queue.Empty: print("TIMEOUT"); km.shutdown_kernel(now = True); sys.exit(2)
        if m["parent_header"].get("msg_id") != mid: continue
        k, x = m["msg_type"], m["content"]
        if k == "stream":
            for l in x["text"].splitlines():
                if re.match(r"MEM|HOLD|NEXT|TREE|INTERRUPT|FREED", l) or os.environ.get("ALL"): print("  ", l, flush = True)
            buf += x["text"]
            if "INTERRUPT NOW" in x["text"]: time.sleep(1); km.interrupt_kernel()
        elif k == "error": err = x; print("   ERROR SHOWN", x["ename"], "|", x["evalue"][:80], "| traceback lines", len("\n".join(x["traceback"]).splitlines()), flush = True)
        elif k == "status" and x["execution_state"] == "idle": break
    if (err is not None) != name.startswith(want_error): bad += 1; print("   UNEXPECTED", err and re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(err["traceback"]))[-1800:], buf[-1500:], flush = True)
    print("   took", round(time.time() - t, 1), "s", flush = True)
km.shutdown_kernel(now = True); print("DONE unexpected cells", bad); sys.exit(int(bad > 0))
