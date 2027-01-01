"""Studio's own server (run.py) plus one thread that writes what PyTorch holds, five times a second."""
import json, os, runpy, sys, threading, time
def watch():
    out = open(os.environ["R49K_TORCH"], "a", encoding = "utf-8", buffering = 1); last = None
    while True:
        t = sys.modules.get("torch"); row = None
        try:
            if t is not None and t.cuda.is_initialized():
                row = [t.cuda.memory_allocated() >> 20, t.cuda.memory_reserved() >> 20]; h = getattr(t.cuda, "host_memory_stats", None)
                if h: s = h(); row += [s.get("allocated_bytes.current", 0) >> 20, s.get("reserved_bytes.current", 0) >> 20]
        except Exception as e: row = [repr(e)[:120]]
        if row is not None and row != last: out.write(json.dumps([round(time.time(), 2), *row]) + "\n"); last = row
        time.sleep(0.2)
threading.Thread(target = watch, daemon = True).start()
if __name__ == "__main__": sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
