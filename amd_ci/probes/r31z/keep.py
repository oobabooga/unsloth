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
        o = enc(self, *a, **k); box["prompt"] = [None if z is None else z.detach().float().cpu().clone() for z in o]; return o
    def prepare_latents(self, *a, **k):
        o = prep(self, *a, **k); box["noise"] = o.detach().float().cpu().clone(); return o
    def decode(self, z, *a, **k):
        torch.save({**box, "z": z.detach().float().cpu().clone(), "z_dtype": str(z.dtype), "vae_dtype": str(self.dtype)}, f"{D}/clip{N[0]}.pt"); N[0] += 1; print("KEEP", N[0], tuple(z.shape), z.dtype, self.dtype, float(z.abs().max()), flush = True); return dec(self, z, *a, **k)
    P.encode_prompt, P.prepare_latents, V.decode = encode_prompt, prepare_latents, decode; print("KEEP armed", flush = True)


threading.Thread(target = wrap, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
