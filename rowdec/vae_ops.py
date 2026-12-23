"""Which op of the image decoders is wrong on the AMD card? Runs the float32 encoder / decoder on the CPU; every module's input also goes to the same module on the card (stock float32, stock bf16, Studio's bf16), and the outputs are compared.
usage: vae_ops.py CHECKOUT OUT.json [--cpu]     An op is BAD when its relative mean error to the CPU's float32 is above 0.02 (float32) or 0.1 (bf16) and no smaller module inside it is bad."""
import gc, json, os, sys, time, traceback, types
from pathlib import Path
C, OUT, CPU = sys.argv[1], Path(sys.argv[2]), "--cpu" in sys.argv; H = Path(__file__).resolve().parent; sys.path.insert(0, C + "/studio/backend")
import diffusers, numpy as np, torch, torch.nn.functional as TF
from PIL import Image
D = "cpu" if CPU else "cuda"; res = []; bad = 0
def load(repo, cls, dt): return getattr(diffusers, cls).from_pretrained(repo, subfolder="vae", torch_dtype=dt).eval()
rel = lambda a, b: float((a.float().cpu() - b).abs().mean() / b.abs().mean().clamp_min(1e-6)); T0 = time.time()
def sized(v): return [list(x.shape) for x in v if torch.is_tensor(x)]
def to(v, dt): return v.to(D, dt) if torch.is_tensor(v) and v.is_floating_point() else v
def variants(m, a, y, dt):
    """The same op again in other ways, to see which switch heals it."""
    o = {}
    def t(k, f):
        try: o[k] = round(rel(f(), y), 5)
        except Exception as e: o[k] = repr(e)[:90]  # noqa: BLE001
    x = [to(v, dt) for v in a]; t("again", lambda: m(*x)); b = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False; t("no_miopen", lambda: m(*x)); torch.backends.cudnn.enabled = b
    if isinstance(m, torch.nn.Conv2d) or (type(m).__name__.endswith("Conv3d")):
        z = x[0]; t("contiguous_copy", lambda: m(z.clone(memory_format=torch.contiguous_format)))
        if z.dim() == 4: t("channels_last", lambda: m(z.to(memory_format=torch.channels_last)))
        t("batch_of_two", lambda: m(torch.cat([z, z]))[:1])
    return o
for label, repo, cls in (("Z-Image-Turbo", "unsloth/Z-Image-Turbo", "AutoencoderKL"), ("Krea-2", "unsloth/Krea-2-Turbo", "AutoencoderKLQwenImage"), ("MOSS-Image", "OpenMOSS-Team/MOSS-Image-SFT", "AutoencoderKLFlux2")):
    try:
        ref = load(repo, cls, torch.float32); cards = {"float32": (load(repo, cls, torch.float32).to(D), torch.float32, .02), "bf16": (load(repo, cls, torch.bfloat16).to(D), torch.bfloat16, .1)}
        for w, h in ((512, 512), (832, 1216)):
            if time.time() - T0 > 2100: print("VAEOPS_TIME", label, w, h, flush=True); break
            found = []; n = [0]; hooks = []
            mods = {k: dict(v[0].named_modules()) for k, v in cards.items()}
            def hook(name):
                def f(m, a, kw, y):
                    y = y[0] if isinstance(y, tuple) else y
                    if not torch.is_tensor(y) or not y.is_floating_point() or any(k for k in kw if kw[k] is not None and not isinstance(kw[k], (bool, int, float))): return
                    if any(isinstance(v, (list, dict)) for v in (*a, *kw.values())): return      # a cache list the call has already changed
                    n[0] += 1
                    for k, (_, dt, lim) in cards.items():
                        try:
                            c = mods[k][name]; o = c(*[to(v, dt) for v in a], **kw); o = o[0] if isinstance(o, tuple) else o; e = rel(o, y)
                            if not e <= lim: found.append({"arm": k, "name": name, "type": type(m).__name__, "in": sized(a), "rel": round(e, 4), "conv": str(m)[:150], "leaf": not list(m.children()), "ways": variants(c, a, y, dt) if not list(m.children()) else {}})
                        except Exception as e: found.append({"arm": k, "name": name, "error": repr(e)[:160]})  # noqa: BLE001
                return f
            for name, m in ref.named_modules():
                if name and not isinstance(m, torch.nn.ModuleList): hooks.append(m.register_forward_hook(hook(name), with_kwargs=True))
            im = Image.open(H / "p0.jpg"); r = max(w / im.width, h / im.height); im = im.resize((round(im.width * r + .5), round(im.height * r + .5)), Image.LANCZOS).crop((0, 0, w, h)); x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float()[None] / 127.5 - 1; x = x[:, :, None] if "QwenImage" in cls else x
            with torch.no_grad(): z = ref.encode(x).latent_dist.mode(); ref.decode(z, return_dict=False)
            for q in hooks: q.remove()
            inner = [f for f in found if f.get("error") or not any(g is not f and g.get("arm") == f["arm"] and g["name"].startswith(f["name"] + ".") for g in found)]
            res.append({"model": label, "shape": f"{w}x{h}", "modules": n[0], "bad": found}); OUT.write_text(json.dumps(res, indent=1)); print("VAEOPS", label, f"{w}x{h}", n[0], "module calls,", len(found), "bad,", len(inner), "innermost,", round(time.time() - T0), "s", flush=True)
            for f in inner[:14]: print("VAEOPS_BAD", label, f"{w}x{h}", json.dumps(f)[:900], flush=True)
        del ref, cards, mods; gc.collect(); D == "cuda" and torch.cuda.empty_cache()
    except Exception: bad += 1; print("VAEOPS_ERROR", label, traceback.format_exc()[-1500:], flush=True)  # noqa: E701
print("VAEOPS_DONE", len(res), "cells", bad, "errors", flush=True)
