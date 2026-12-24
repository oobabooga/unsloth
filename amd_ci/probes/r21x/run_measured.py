"""python run_measured.py run.py ARGS: Studio's own run.py, plus the GPU memory of every denoiser forward and a memory line when it moves, written to R21X_MEM."""
import json, os, runpy, sys, threading, time
F = os.environ["R21X_MEM"]
def put(**k):
    with open(F, "a", encoding = "utf-8") as f: f.write(json.dumps({"t": round(time.time(), 2), **k}) + "\n")
def watch():
    M = "diffusers.models.transformers.transformer_minimax_h3"; cls = None
    while cls is None:
        time.sleep(0.05); cls = getattr(sys.modules.get(M), "MiniMaxH3Transformer3DModel", None)
    import torch
    c = torch.cuda; lock = threading.Lock(); top = [0, 0]; old = cls.__call__
    def drain():
        with lock:
            top[0] = max(top[0], c.max_memory_allocated()); top[1] = max(top[1], c.max_memory_reserved()); v = (c.memory_allocated(), *top); c.reset_peak_memory_stats(); return v
    def call(self, *a, **k):   # __call__, not forward: Studio checks the source of forward
        tags = k.get("token_tags"); n = [int((tags == i).sum()) for i in (0, 1, 2)] if tags is not None else []
        drain(); top[:] = [0, 0]; before = c.memory_allocated(); t = time.time()
        try: return old(self, *a, **k)
        except BaseException as e: put(kind = "forward_error", rows = sum(n), error = repr(e)[:300], peak = drain()[1], before = before); raise
        finally:
            c.synchronize(); d = drain(); held = sum(x.numel() * x.element_size() for x in self.parameters() if x.device.type == "cuda")
            put(kind = "forward", rows = sum(n), video_text_audio = n, before = before, peak = d[1], reserved = d[2], after = d[0], s = round(time.time() - t, 2), denoiser_on_card = held); top[:] = [0, 0]
    cls.__call__ = call; put(kind = "hooked"); last = 0
    while True:
        time.sleep(0.5)
        if not c.is_initialized(): continue
        m = c.max_memory_allocated()
        if abs(m - last) > 64 << 20: last = m; free, total = c.mem_get_info(); put(kind = "sample", now = c.memory_allocated(), peak = m, reserved = c.memory_reserved(), free = free, total = total)
        drain()
if __name__ == "__main__":
    threading.Thread(target = watch, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
