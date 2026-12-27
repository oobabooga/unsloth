"""keep.py run.py ARGS: Studio's own run.py; the noise, the prompt rows and the final latents of every clip go to R31Z_KEEP."""
import os, runpy, sys, threading, time
N = [0]; D = os.environ["R31Z_KEEP"]


def wrap():
    while True:
        m = sys.modules.get("diffusers.pipelines.wan.pipeline_wan"); v = sys.modules.get("diffusers.models.autoencoders.autoencoder_kl_wan")
        if hasattr(v, "AutoencoderKLWan") and hasattr(m, "WanPipeline"): break
        time.sleep(0.002)
    import torch
    P, V = m.WanPipeline, v.AutoencoderKLWan; enc, prep, dec = P.encode_prompt, P.prepare_latents, V.decode; box = {}
    def encode_prompt(self, *a, **k):
        q = os.environ.get("R31Z_SHIFT")
        if q: self.scheduler = type(self.scheduler).from_config(self.scheduler.config, flow_shift = float(q))
        print("KEEP shift", self.scheduler.config.flow_shift, flush = True)
        o = enc(self, *a, **k); box["prompt"] = [None if z is None else z.detach().float().cpu().clone() for z in o]; return o
    def prepare_latents(self, *a, **k):
        o = prep(self, *a, **k); g = next((y for x in (k.get("generator"), *a) for y in (x if isinstance(x, (list, tuple)) else (x,)) if isinstance(y, torch.Generator)), None); f = f"{os.environ.get('R31Z_NOISE', '')}/{g.initial_seed() if g is not None else 'none'}.npy"
        if os.path.exists(f): import numpy; o = torch.from_numpy(numpy.load(f)).reshape(o.shape).to(o.device, o.dtype); print("KEEP given noise", f, flush = True)
        box["noise"] = o.detach().float().cpu().clone(); return o
    def decode(self, z, *a, **k):
        f = f"{os.environ.get('R31Z_SWAP', '')}/swap{N[0]}.pt"
        if os.path.exists(f): z = torch.load(f, map_location = "cpu")["z"].reshape(z.shape).to(z.device, z.dtype); print("KEEP given latents", f, flush = True)
        torch.save({**box, "z": z.detach().float().cpu().clone(), "z_dtype": str(z.dtype), "vae_dtype": str(self.dtype)}, f"{D}/clip{N[0]}.pt"); N[0] += 1; print("KEEP", N[0], tuple(z.shape), z.dtype, self.dtype, float(z.abs().max()), flush = True); return dec(self, z, *a, **k)
    P.encode_prompt, P.prepare_latents, V.decode = encode_prompt, prepare_latents, decode; print("KEEP armed", flush = True)


threading.Thread(target = wrap, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
