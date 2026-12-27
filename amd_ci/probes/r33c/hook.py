"""hook.py run.py ARGS: Studio's own run.py. R33C_MODE=save: calls 1, 8 and 9 of the denoiser of the first clip from a picture are run again without the change, the inputs are kept.
R33C_MODE=replay: at the first call of the 16-bit denoiser the kept inputs are run with and without the change, then the server ends."""
import collections, os, runpy, sys, threading, time
D, MODE = os.environ.get("R33C_DIR", ""), os.environ.get("R33C_MODE", "")


def walk(o, f):
    import torch
    if isinstance(o, torch.Tensor): return f(o)
    if isinstance(o, dict): return {k: walk(v, f) for k, v in o.items()}
    if isinstance(o, (list, tuple)) and type(o) in (list, tuple): return type(o)(walk(v, f) for v in o)
    return o


def pair(out):
    v = (out[0], out[1]) if isinstance(out, (tuple, list)) else (out.sample, out.audio_sample); return [t.detach().float().cpu() for t in v]


def diff(tag, a, b, frame):
    r = lambda x, y: round(float((x - y).norm() / y.norm()), 6); print("DIFF", tag, "picture", r(a[0], b[0]), "first latent frame", r(a[0][:, :frame], b[0][:, :frame]), "rest", r(a[0][:, frame:], b[0][:, frame:]), "sound", r(a[1], b[1]), flush = True)


def wrap():
    import torch
    while True:
        m = sys.modules.get("diffusers.models.transformers.transformer_ltx2")
        if hasattr(m, "LTX2VideoTransformer3DModel"): break
        time.sleep(0.002)
    C = m.LTX2VideoTransformer3DModel; stock = torch.nn.Module.__call__; N = [0]
    def without(self, a, k):
        q = [self.time_embed, self.av_cross_attn_video_scale_shift]; h = [x._forward_pre_hooks for x in q]
        for x in q: x._forward_pre_hooks = collections.OrderedDict()
        try: return pair(stock(self, *a, **k))
        finally:
            for x, y in zip(q, h): x._forward_pre_hooks = y
    def call(self, *a, **k):
        if not self.time_embed._forward_pre_hooks: return stock(self, *a, **k)  # no clip from a picture, or the switch is off
        N[0] += 1; n = N[0]
        if MODE == "replay":
            dev, dt = next(self.parameters()).device, self.dtype
            for i in (1, 8, 9):
                s = torch.load(f"{D}/call{i}.pt", weights_only = False); a, k = walk((s["a"], s["k"]), lambda t: t.to(dev)); new, old = pair(stock(self, *a, **k)), without(self, a, k); f = s["frame"]; print("DTYPE", dt, flush = True)
                diff(f"call {i} 16 bit: change against main", new, old, f); diff(f"call {i} INT8 against 16 bit, both with the change", s["new"], new, f); diff(f"call {i} INT8 against 16 bit, both main", s["old"], old, f)
            print("REPLAY done", flush = True); os._exit(0)
        out = stock(self, *a, **k)
        if n in (1, 8, 9):
            new, again, old = pair(out), pair(stock(self, *a, **k)), without(self, a, k); T = {x: tuple(v.shape) for x, v in k.items() if isinstance(v, torch.Tensor)}; f = new[0].shape[1] // int(k.get("num_frames") or 16)
            print("CALL", n, T, "num_frames", k.get("num_frames"), "tokens in a frame", f, "timestep", sorted(set(k["timestep"].flatten().tolist()))[:4] if isinstance(k.get("timestep"), torch.Tensor) else None, flush = True)
            diff(f"call {n} INT8: change against main", new, old, f); diff(f"call {n} INT8: the same call twice", again, new, f); torch.save({"a": walk(a, lambda t: t.cpu()), "k": walk(k, lambda t: t.cpu()), "new": new, "old": old, "frame": f}, f"{D}/call{n}.pt")
        return out
    C.__call__ = call; print("DIFF armed", MODE, flush = True)


if __name__ == "__main__":
    if MODE: threading.Thread(target = wrap, daemon = True).start()
    sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
