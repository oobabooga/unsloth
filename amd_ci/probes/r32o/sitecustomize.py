"""In the Studio server only: a line per 0.25 s with the process's reserved and allocated GPU memory."""
import os
import sys
import threading
import time


def log(path):
    with open(path, "a", encoding="utf-8") as f:
        while True:
            time.sleep(0.25)
            torch = sys.modules.get("torch")
            try:
                if torch is None or not torch.cuda.is_initialized():
                    continue
                f.write(f"{time.time():.2f} {torch.cuda.memory_reserved() >> 20} {torch.cuda.memory_allocated() >> 20} "
                        f"{torch.cuda.max_memory_reserved() >> 20} {torch.cuda.max_memory_allocated() >> 20}\n")
                f.flush()
            except Exception:
                pass


if os.environ.get("CLIP_MEMLOG") and "run.py" in " ".join(sys.orig_argv):
    threading.Thread(target=log, args=(os.environ["CLIP_MEMLOG"],), daemon=True).start()
