"""python count.py run.py ARGS: Studio's own run.py; a thread prints how often the INT8 products that add a LoRA ran, whenever the number moved."""
import os, runpy, sys, threading, time

PAUSE = float(os.environ.get("R25V_PAUSE", "60"))


def watch():
    last = None
    while True:
        time.sleep(PAUSE); m = sys.modules.get("core.inference.diffusion_rdna_lora"); s = getattr(m, "_STATE", None)
        if s:
            now = (s["calls"][0], str(s["on"]), str(s["why"]), str(s["broken"]))
            if now != last: print("R25V count: lora products", now[0], "on", now[1], "why", now[2], "broken", now[3], flush = True)
            last = now


threading.Thread(target = watch, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path.insert(0, "."); runpy.run_path(sys.argv[0], run_name = "__main__")
