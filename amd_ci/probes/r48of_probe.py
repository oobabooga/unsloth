#!/usr/bin/env python3
"""Which picture of a load is nearest to 32-bit weights and maths with the same noise: not compiled, in the middle of the switch, or compiled. State base: SDXL, state head: FLUX.2 klein 4B."""
import argparse, gc, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r48o"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--cells", default = ""); p.add_argument("--short", action = "store_true"); p.add_argument("--limit", type = float, default = 80); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "weights": {}, "far": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r48of_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r48of_")); ART = out.parent / f"r48of_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
SD = "stabilityai/stable-diffusion-xl-base-1.0"; K = "black-forest-labs/FLUX.2-klein-4B"
PROMPTS = ["A red fox in fresh snow in front of a small wooden cabin, morning light, photo", "A glass bowl of oranges and green grapes on a blue tablecloth beside a window, photo"]
SDXL = a.state == "base"; REPO = SD if SDXL else K; kind = "sdxl" if SDXL else "klein"
PAIRS = [(0, 11)] if a.short else [(p, s) for p in (0, 1) for s in (11, 12, 13)]; FORCED = PAIRS[:1] if a.short else [(0, 11), (1, 12), (0, 13)]
R.update(forced = {}, checks = {})
try:
    import torch, unsloth, diffusers, numpy as np
    from core.inference import diffusion as d, diffusion_lora as dl
    from safetensors.torch import save_file
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__
    if str(Path(a.checkout).resolve()) not in str(Path(d.__file__).resolve()): raise RuntimeError(f"wrong tree {d.__file__}")
    img, lat, ref = {}, {}, {}; F32, BF = torch.float32, torch.bfloat16
    den = lambda b: getattr(b._state.pipe, "unet", None) or b._state.pipe.transformer
    def own_loras(b, kind):
        """Two adapters of noise, large enough to change the picture: no download and nobody's likeness."""
        root = den(b)
        for i, name in enumerate(("lora_a", "lora_b")):
            f = dl.loras_dir() / f"{name}.safetensors"; g = torch.Generator().manual_seed(40 + i); t = {}
            if f.exists() and f.with_suffix(".kind").read_text() == kind: continue
            for n, m in root.named_modules():
                n = n.replace("_orig_mod.", "")
                if isinstance(m, torch.nn.Linear) and n.endswith(("to_q", "to_k", "to_v", "to_out.0", "to_out", "to_qkv_mlp_proj", "add_q_proj", "linear_in", "ff.net.2")):
                    pre = "unet" if kind == "sdxl" else "transformer"; s = float(m.weight.detach().float().std())
                    t[f"{pre}.{n}.lora_A.weight"] = torch.randn(8, m.in_features, generator = g) / 8 ** 0.5; t[f"{pre}.{n}.lora_B.weight"] = torch.randn(m.out_features, 8, generator = g) * s * 0.1
            save_file(t, str(f)); f.with_suffix(".kind").write_text(kind); print(name, len(t), "tensors", flush = True)
    def load(name, repo, extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(repo, **extra)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 1800: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.5)
        s = b._state; R["loads"][name] = dict(s = round(time.time() - t, 1), family = s.family.name, dtype = s.dtype, quant = s.transformer_quant, offload = s.offload_policy, offered = d._state_generation_defaults(s), resolved = {k: (v or {}).get("value") for k, v in (s.resolved or {}).items() if isinstance(v, dict)}); print(name, json.dumps(R["loads"][name], default = str), flush = True); save(); return b

    up = lambda x, t: x.to(t) if torch.is_tensor(x) and x.is_floating_point() else type(x)(up(y, t) for y in x) if isinstance(x, (tuple, list)) else {k: up(v, t) for k, v in x.items()} if isinstance(x, dict) else x
    first = lambda o: o[0] if isinstance(o, (tuple, list)) else o.sample
    def state(b):
        s = b._state; bg = getattr(s, "bg_compile", None); return "eager" if "compiled" not in (s.speed_optims or ()) else "middle" if bg is not None and bg.pending() else "compiled"
    class Watch:
        """Sees each call of the denoiser and of the decoder. mode "own": nothing is touched. mode "forced": the noisy picture of the 32-bit run goes in, so that each step is judged alone."""
        def __init__(self, b, cast = None, back = None):
            self.b, self.states = b, []; self.m, self.cast, self.back = den(b), cast, back; self.mode, self.key = "own", None; self.ins, self.outs, self.dec_in, self.dec_out = [], [], [], []; dec = b._state.pipe.vae.decoder
            self.h = [self.m.register_forward_pre_hook(self.pre, with_kwargs = True), self.m.register_forward_hook(self.post), dec.register_forward_pre_hook(self.dpre, with_kwargs = True), dec.register_forward_hook(self.dpost)]
        def pre(self, m, args, kw):
            if self.b is not None: self.states.append(state(self.b))
            k = "sample" if "sample" in kw else "hidden_states" if "hidden_states" in kw else None; x = kw[k] if k else args[0]
            if self.mode == "forced":
                y = ref[self.key]["ins"][len(self.ins)].to(x.device, x.dtype)
                if y.shape != x.shape: raise RuntimeError(f"another shape {y.shape} {x.shape}")
                x = y
            self.ins.append(x.detach().float().cpu())
            if self.cast is not None: args, kw = up(args, self.cast), up(kw, self.cast); x = x.to(self.cast)
            if k: kw = {**kw, k: x}
            else: args = (x, *args[1:])
            return args, kw
        def post(self, m, args, o):
            self.outs.append(first(o).detach().float().cpu())
            return None if self.back is None else (up(o, self.back) if isinstance(o, (tuple, list)) else type(o)(sample = o.sample.to(self.back)))
        def dpre(self, m, args, kw):
            x = args[0] if args else kw["sample"]
            if self.mode == "forced":
                x = ref[self.key]["dec_in"][len(self.dec_in)].to(x.device, x.dtype); args = (x, *args[1:]) if args else args; kw = {**kw, "sample": x} if not args else kw
            self.dec_in.append(x.detach().float().cpu()); return args, kw
        def dpost(self, m, args, o): self.dec_out.append(first(o).detach().float().cpu() if not torch.is_tensor(o) else o.detach().float().cpu())
        def start(self, mode, key): self.states = []; self.mode, self.key = mode, key; self.ins, self.outs, self.dec_in, self.dec_out = [], [], [], []
        def stop(self): [h.remove() for h in self.h]
    rel = lambda x, y: float((x.float() - y.float()).norm() / y.float().norm())
    def draw(b, w, how, i, seed, mode = "own", loras = None, steps = None):
        own = R["loads"][b.r48o]["offered"]; key = (i, seed); w.start(mode, key); t = time.time()
        im = b.generate(prompt = PROMPTS[i], seed = seed, width = 1024, height = 1024, loras = loras, steps = steps or int(own["steps"]), guidance = own["guidance"])["images"][0].convert("RGB")
        if loras: return
        px = np.asarray(im).astype(np.int16); seen = sorted(set(w.states[:steps or int(own["steps"])])); st = seen[0] if len(seen) == 1 else "+".join(seen); k = f"{how}_p{i}_s{seed}"
        sec = round(time.time() - t, 1)
        if mode == "own":
            if k in img: R["checks"][k + "_again"] = dict(same = bool((img[k] == px).all())); return st
            img[k] = px; lat[k] = w.dec_in[-1]; im.save(ART / f"{k}.jpg", quality = 92); x = R["pictures"][k] = dict(state = st, s = sec, calls = len(w.ins), sha = hashlib.sha256(np.asarray(im).tobytes()).hexdigest()[:16], noise = hashlib.sha256(w.ins[0][:1].to(BF).float().numpy().tobytes()).hexdigest()[:12])
            for r32 in ("ref32", "refden"):
                q = f"{r32}_p{i}_s{seed}"
                if q in img and q != k: e = np.abs(px - img[q]); x[r32] = dict(mean = round(float(e.mean()), 3), over8 = round(float((e > 8).mean()), 4), psnr = round(float(10 * np.log10(255 ** 2 / max(1e-9, float((e.astype(np.float64) ** 2).mean())))), 2), latents = round(rel(lat[k], lat[q]), 4))
        else:
            g = ref[key]; x = R["forced"][k] = dict(state = st, steps = [round(rel(o, y), 5) for o, y in zip(w.outs, g["outs"])], decoder = [round(rel(o, y), 5) for o, y in zip(w.dec_out, g["dec_out"])], calls = [len(w.outs), len(g["outs"])], ins_same = all(torch.equal(u, v.to(BF).float()) for u, v in zip(w.ins, g["ins"]))); x["mean"] = round(float(np.mean(x["steps"])), 5)
        print(k, mode, json.dumps(x), flush = True); save(); return st
    def cell(name, f):
        if mins() > a.limit: R["errors"][name] = f"no time left at {mins()} min"; save(); return
        try: f()
        except Exception: R["errors"][name] = traceback.format_exc()[-1800:]; print(name, R["errors"][name], flush = True); save()
        gc.collect(); torch.cuda.empty_cache()
    def begin(name, **k): b = load(name, REPO, k); b.r48o = name; return b
    def refden():
        """Only the denoiser in 32 bits, on the weights that Studio loaded; the loop, texts and decoder as Studio runs them."""
        b = begin("refden", speed_mode = "off"); den(b).to(F32); w = Watch(b, F32, BF)
        for i, s in PAIRS:
            draw(b, w, "refden", i, s)
            if (i, s) in FORCED: ref[(i, s)] = dict(ins = list(w.ins), outs = list(w.outs), dec_in = list(w.dec_in))
        w.stop(); den(b).to("cpu"); dec = b._state.pipe.vae.decoder; dec.to(F32); dev = next(dec.parameters()).device
        with torch.inference_mode():
            for g in ref.values(): g["dec_out"] = [first(o).float().cpu() if not torch.is_tensor(o) else o.float().cpu() for o in (dec(x.to(dev, F32)) for x in g["dec_in"])]
        b.unload()
    def ref32():
        """Everything in 32 bits, SDXL from its 32-bit files; the noise is the one of the 16-bit run."""
        b = begin("ref32", speed_mode = "off"); pipe = b._state.pipe; n = {}
        for part in ("text_encoder", "text_encoder_2", "vae", "unet", "transformer"):
            m = getattr(pipe, part, None)
            if m is None: continue
            m.to(F32)
            if SDXL and part != "vae":
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file
                f = load_file(hf_hub_download(SD, f"{part}/" + ("diffusion_pytorch_model" if part == "unet" else "model") + ".safetensors")); own = dict(m.named_parameters()); got = 0; far = 0.0
                with torch.inference_mode():
                    for q, v in f.items():
                        if q in own and own[q].shape == v.shape: far = max(far, float((own[q].float().cpu() - v.float()).abs().max())); own[q].data.copy_(v.to(own[q].device, F32)); got += 1
                n[part] = dict(tensors = got, of = len(own), dtype = str(next(iter(f.values())).dtype), farthest = far)
        R["checks"]["weights32"] = n; print(n, flush = True); real = pipe.prepare_latents
        def noise(*q, **k): return up(real(*[BF if isinstance(x, torch.dtype) else x for x in q], **{u: BF if isinstance(v, torch.dtype) else v for u, v in k.items()}), F32)
        pipe.prepare_latents = noise; w = Watch(b, F32)
        for i, s in PAIRS: draw(b, w, "ref32", i, s)
        w.stop(); b.unload()
    def off():
        """Speed off: the plain forward that a user can ask for."""
        b = begin("off", speed_mode = "off"); w = Watch(b)
        for i, s in PAIRS: draw(b, w, "off", i, s)
        for i, s in FORCED: draw(b, w, "off", i, s, "forced")
        w.stop(); b.unload()
    def auto():
        """What a user gets: pictures 1 and 2 of a load (the count is held, so that more of them can be drawn), 3, and 4 on."""
        b = begin("auto"); own_loras(b, kind); w = Watch(b)
        draw(b, w, "gen1", 0, 11); draw(b, w, "gen2", 0, 11)
        for i, s, mode in [(*p, "own") for p in PAIRS] + [(*p, "forced") for p in FORCED]: object.__setattr__(b._state, "generation_count", 0); draw(b, w, "eager", i, s, mode)
        R["checks"]["gen1_is_eager"] = all(bool((img[k] == img["eager_p0_s11"]).all()) for k in ("gen1_p0_s11", "gen2_p0_s11")); object.__setattr__(b._state, "generation_count", 2); draw(b, w, "middle", 0, 11)
        for _ in range(4):
            if draw(b, w, "warm", 0, 11) == "compiled": break
        for i, s in PAIRS: draw(b, w, "compiled", i, s)
        for i, s in FORCED: draw(b, w, "compiled", i, s, "forced")
        for i, s, mode in [(*p, "own") for p in PAIRS] + [(*p, "forced") for p in FORCED]:
            draw(b, w, "lora", i, s, loras = [("lora_a", 1.0)], steps = 2); draw(b, w, "middle", i, s, mode)
        w.stop(); b.unload()
    for n, f in (("ref32", ref32), ("refden", refden), ("auto", auto), ("off", off)): cell(n, f)
    # ref32 ran first: its distance to refden is written here
    for i, s in PAIRS:
        u, v = f"ref32_p{i}_s{s}", f"refden_p{i}_s{s}"
        if u in img and v in img: R["checks"][f"noise_same_p{i}_s{s}"] = R["pictures"][u]["noise"] == R["pictures"][v]["noise"]
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
