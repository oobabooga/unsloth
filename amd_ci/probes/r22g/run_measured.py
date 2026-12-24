"""python run_measured.py run.py ARGS: Studio's own run.py, plus memory and output of every denoiser forward and the raw frames of every clip, written to R22G_DIR.
R22G_RESET=1: the peak is reset per forward (only where Studio itself does not plan with peaks: nothing offloaded).
The encoded start picture of the first arm is put into every later one (R22G_REF): on some cards main itself encodes it a little differently each time.
R22G_REPLAY=1: the first arm keeps the inputs of every forward of its clip "start"; every later server runs them once more, so main and the change see exactly the same numbers."""
import json, os, runpy, sys, threading, time
D = os.environ["R22G_DIR"]; RESET = os.environ.get("R22G_RESET") == "1"; REF = os.environ["R22G_REF"]; REPLAY = os.environ.get("R22G_REPLAY") == "1"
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
def digest(x):
    import hashlib, torch
    return hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
def pictures():
    cls = None
    while cls is None: time.sleep(0.05); cls = getattr(sys.modules.get("diffusers.models.autoencoders.autoencoder_kl_wan"), "AutoencoderKLWan", None)
    import torch
    old = cls.encode; n = {}
    def encode(self, x, *a, **k):
        out = old(self, x, *a, **k); clip = name(); i = n[clip] = n.get(clip, -1) + 1; m = (out[0] if isinstance(out, tuple) else out.latent_dist).mean; f = f"{REF}/picture_{i}_{'x'.join(map(str, m.shape))}.pt"; own = digest(m); d = 0.0
        if os.path.exists(f): ref = torch.load(f).to(m); d = float((ref - m).abs().max()); m.copy_(ref)
        else: torch.save(m.detach().cpu(), f)
        put(kind = "picture", clip = clip, i = i, pixels = digest(x), own = own, own_against_first = d, shape = list(m.shape)); return out
    cls.encode = encode; olddec = cls.decode
    def decode(self, z, *a, **k):
        c = torch.cuda; c.synchronize(); before = c.memory_allocated(); RESET and c.reset_peak_memory_stats(); t = time.time(); out = olddec(self, z, *a, **k); c.synchronize()
        put(kind = "decode", clip = name(), shape = list(z.shape), dtype = str(z.dtype), tiled = getattr(self, "use_tiling", None), tile = [getattr(self, q, None) for q in ("tile_sample_min_height", "tile_sample_min_width")], weights_mib = sum(p.numel() * p.element_size() for p in self.parameters()) >> 20, above_mib = (c.max_memory_allocated() - before) >> 20, s = round(time.time() - t, 1)); return out
    cls.decode = decode; put(kind = "pictures_hooked")
def watch():
    cls = None
    while cls is None: time.sleep(0.05); cls = getattr(sys.modules.get("diffusers.models.transformers.transformer_wan"), "WanTransformer3DModel", None)
    import torch
    def rows():
        m = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_wan_time_rows")), None); w = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_wan_fused")), None)
        return [(m.counts() if m else {}).get("frame", 0), (w.counts() if w else {})]
    c = torch.cuda; old = cls.__call__; n = {}; done = []
    outs = lambda r: [x.detach().float().cpu() for x in (r if isinstance(r, tuple) else (r.sample,))]
    def replay(self):
        done.append(1); i = 0
        while os.path.exists(f"{REF}/in{i}.pt"):
            k = {q: v.cuda() if isinstance(v, torch.Tensor) else v for q, v in torch.load(f"{REF}/in{i}.pt", weights_only = False).items()}
            with torch.inference_mode(): got = outs(old(self, **k))
            want = torch.load(f"{REF}/out{i}.pt"); put(kind = "replay", i = i, rows_on = rows(), equal = all(torch.equal(u, v) for u, v in zip(got, want)), max_diff = [float((u - v).abs().max()) for u, v in zip(got, want)], mean_diff = [float((u - v).abs().mean()) for u, v in zip(got, want)], size = [float(v.abs().mean()) for v in want]); i += 1
    def call(self, *a, **k):   # __call__, not forward: Studio checks the source of forward
        first = name() == "start" and os.environ.get("R22G_FIRST") == "1"
        if REPLAY and not first and not done and name() == "start": replay(self)
        c.synchronize()
        if RESET: c.reset_peak_memory_stats()
        if REPLAY and first and not a: torch.save({q: v.detach().cpu() if isinstance(v, torch.Tensor) else v for q, v in k.items()}, f"{REF}/in{n.get('start', -1) + 1}.pt")
        ts = k.get("timestep"); before = c.memory_allocated(); t = time.time(); clip = name(); i = n[clip] = n.get(clip, -1) + 1
        rec = dict(kind = "forward", clip = clip, i = i, timestep = list(ts.shape), latent = list(k["hidden_states"].shape), dtype = str(k["hidden_states"].dtype), before = before, latents = digest(k["hidden_states"]))
        n0 = rows()[0]
        try: r = old(self, *a, **k)
        except BaseException as e: put(**rec, error = repr(e)[:300], peak = c.max_memory_allocated()); raise
        c.synchronize(); put(**rec, peak = c.max_memory_allocated(), after = c.memory_allocated(), rows_on = rows()[0] > n0, fused = rows()[1], s = round(time.time() - t, 3))
        o = outs(r); torch.save(o, f"{D}/{clip}.fw{i}.pt")
        if REPLAY and first: torch.save(o, f"{REF}/out{i}.pt")
        return r
    cls.__call__ = call; put(kind = "hooked")
if __name__ == "__main__":
    for f in (watch, frames, pictures): threading.Thread(target = f, daemon = True).start()
    sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
