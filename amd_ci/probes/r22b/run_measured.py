"""python run_measured.py run.py ARGS: Studio's own run.py, plus memory and output of every denoiser forward and the raw frames of every clip, written to R22B_DIR.
R22B_RESET=1: the peak is reset per forward (only where Studio itself does not plan with peaks: nothing offloaded)."""
import json, os, runpy, sys, threading, time
D = os.environ["R22B_DIR"]; RESET = os.environ.get("R22B_RESET") == "1"
def put(**k):
    with open(D + "/mem.jsonl", "a", encoding = "utf-8") as f: f.write(json.dumps({"t": round(time.time(), 2), **k}) + "\n")
def name():
    try: return open(D + "/clip.txt").read().strip()
    except OSError: return "none"
def frames():
    m = None
    while m is None or not hasattr(m, "x264_frame"): time.sleep(0.1); m = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_encode")), None)
    old = m.x264_frame
    def x264_frame(av, rgb, **k):
        with open(f"{D}/{name()}.rgb", "ab") as f: f.write(rgb.tobytes())
        return old(av, rgb, **k)
    m.x264_frame = x264_frame; put(kind = "frames_hooked")
def watch():
    cls = None
    while cls is None: time.sleep(0.05); cls = getattr(sys.modules.get("diffusers.models.transformers.transformer_ltx2"), "LTX2VideoTransformer3DModel", None)
    import torch
    c = torch.cuda; old = cls.__call__; n = {}
    def call(self, *a, **k):   # __call__, not forward: Studio checks the source of forward
        c.synchronize()
        if RESET: c.reset_peak_memory_stats()
        ts = k.get("timestep"); before = c.memory_allocated(); t = time.time(); clip = name(); i = n[clip] = n.get(clip, -1) + 1
        rec = dict(kind = "forward", clip = clip, i = i, timestep = list(ts.shape), tokens = k["hidden_states"].shape[1], dtype = str(k["hidden_states"].dtype), rows_on = "get_mod_params" in self.transformer_blocks[0].__dict__, before = before)
        try: r = old(self, *a, **k)
        except BaseException as e: put(**rec, error = repr(e)[:300], peak = c.max_memory_allocated()); raise
        c.synchronize(); put(**rec, peak = c.max_memory_allocated(), after = c.memory_allocated(), s = round(time.time() - t, 3))
        torch.save([x.detach().float().cpu() for x in (r if isinstance(r, tuple) else (r.sample, r.audio_sample))], f"{D}/{clip}.fw{i}.pt"); return r
    cls.__call__ = call; put(kind = "hooked")
if __name__ == "__main__":
    for f in (watch, frames): threading.Thread(target = f, daemon = True).start()
    sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
