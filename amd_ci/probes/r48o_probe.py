#!/usr/bin/env python3
"""The plain picture of a model before and after LoRAs (on, off, strength, swapped), and its weights bit for bit. State base: SDXL, state head: FLUX.2 klein 4B."""
import argparse, gc, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r48o"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--cells", default = ""); p.add_argument("--short", action = "store_true"); p.add_argument("--limit", type = float, default = 45); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "weights": {}, "far": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r48o_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r48o_")); ART = out.parent / f"r48o_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
PROMPT = "A red fox in fresh snow in front of a small wooden cabin, morning light, photo"
SD = "stabilityai/stable-diffusion-xl-base-1.0"; K = "black-forest-labs/FLUX.2-klein-4B"
A, B = ("lora_a", 1.0), ("lora_b", 1.0)
plain, onA, onB = ("plain", None), ("A", [A]), ("B", [B])
def cycle(n, first): return [q for i in range(n) for q in (("A", [A]) if i % 2 == 0 else ("B", [B]),)] if first else []
# steps of a session: (name, loras); "plain" right after LoRAs is the question. Cycles 1, 3 and 10 of on and off, then strengths, then a swap.
def story(warm):
    s = [plain] * warm + [onA, plain, plain]
    s += [onB, ("off", None), onA, plain]
    s += [q for _ in range(3) for q in (onB, ("off", None), onA, ("off", None))] + [onB, plain]
    s += [("A%.1f" % w, [("lora_a", w)]) for w in (0.3, 0.7, 1.3, 0.5)] + [onA, onB, onA, onB, plain]
    return s
CELLS = {
    "sdxl_auto": (SD, {}, story(6)), "sdxl_eager": (SD, dict(speed_mode = "off"), story(2)), "sdxl_freshB": (SD, dict(speed_mode = "off"), [onB, onA, onB]),
    "klein_auto": (K, {}, story(6)), "klein_eager": (K, dict(speed_mode = "off"), story(2)), "klein_freshB": (K, dict(speed_mode = "off"), [onB, onA, onB]),
    "klein_int8": (K, dict(transformer_quant = "int8"), [plain] * 6), "klein_int8_lora": (K, dict(transformer_quant = "int8", loras = [A]), [onA] + [plain] * 6 + [q for _ in range(4) for q in (onA, ("A0.5", [("lora_a", 0.5)]), plain)]),
    "klein_int8_eager": (K, dict(transformer_quant = "int8", speed_mode = "off"), [plain] * 2), "klein_int8_lora_eager": (K, dict(transformer_quant = "int8", speed_mode = "off", loras = [A]), [onA, plain, onA, plain]),
}
try:
    import torch, unsloth, diffusers, numpy as np
    from core.inference import diffusion as d, diffusion_lora as dl
    from safetensors.torch import save_file
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__
    if str(Path(a.checkout).resolve()) not in str(Path(d.__file__).resolve()): raise RuntimeError(f"wrong tree {d.__file__}")
    img, den = {}, lambda b: getattr(b._state.pipe, "unet", None) or b._state.pipe.transformer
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
    def bits(b):
        """Every tensor of the denoiser and the text encoders, on the processor."""
        got = {}
        for part in ("unet", "transformer", "text_encoder", "text_encoder_2"):
            m = getattr(b._state.pipe, part, None)
            if m is not None:
                for n, t in m.state_dict().items():
                    if torch.is_tensor(t) and type(t.data) is torch.Tensor and "lora_" not in n: got[part + "." + n.replace("_orig_mod.", "").replace("base_layer.", "")] = t.detach().to("cpu", copy = True)
        return got
    def load(name, repo, extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(repo, **extra)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 1800: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.5)
        s = b._state; R["loads"][name] = dict(s = round(time.time() - t, 1), family = s.family.name, dtype = s.dtype, quant = s.transformer_quant, offload = s.offload_policy, offered = d._state_generation_defaults(s), resolved = {k: (v or {}).get("value") for k, v in (s.resolved or {}).items() if isinstance(v, dict)}); print(name, json.dumps(R["loads"][name], default = str), flush = True); save(); return b
    def far(x, y): q = np.abs(img[x].astype(np.int16) - img[y].astype(np.int16)); return dict(same = not q.any(), mean = round(float(q.mean()), 3), max = int(q.max()), over8 = round(float((q > 8).mean()), 4))
    names = a.cells.split(",") if a.cells else [c for c in CELLS if c.startswith("sdxl" if a.state == "base" else "klein")]
    for name in names:
        if name not in CELLS or name.startswith("sdxl") != (a.state == "base"): continue
        if mins() > a.limit: R["errors"][name] = f"no time left at {mins()} min"; save(); continue
        repo, extra, steps = CELLS[name]; kind = name.split("_")[0]
        if a.short: steps = steps[:9]
        try:
            if extra.get("loras") and not (dl.loras_dir() / "lora_a.kind").exists(): raise RuntimeError("no LoRA yet: run a cell without loras first")
            b = load(name, repo, dict(extra)); own_loras(b, kind); own = R["loads"][name]["offered"]; keep = None; seen = {}; dirty = False
            for i, (tag, loras) in enumerate(steps):
                k = f"{name}_{i:02d}_{tag}"; short = dict(steps = 6 if kind == "sdxl" else int(own["steps"]), guidance = own["guidance"]) if tag not in ("plain",) else dict(steps = int(own["steps"]), guidance = own["guidance"])
                if tag == "off": short["steps"] = 2
                try:
                    t = time.time(); im = b.generate(prompt = PROMPT, seed = 11, width = 1024, height = 1024, loras = loras, **short)["images"][0].convert("RGB"); px = np.asarray(im); img[k] = px; sec = round(time.time() - t, 1)
                    s = b._state; opt = tuple(s.speed_optims or ()); bg = getattr(s, "bg_compile", None)
                    x = R["pictures"][k] = dict(s = sec, sha = hashlib.sha256(px.tobytes()).hexdigest()[:16], std = round(float(px.std()), 1), optims = ",".join(opt), waiting = bool(bg is not None and bg.pending()), paused = getattr(s, "compile_paused", None) is not None)
                    if tag in seen: x["to_first"] = far(k, seen[tag][0]); x["to_last"] = far(k, seen[tag][-1])
                    else: im.save(ART / f"{k}.png")
                    if tag == "plain" and seen.get("plain"): im.save(ART / f"{k}.jpg", quality = 92)
                    seen.setdefault(tag, []).append(k)
                    if tag == "plain" and ("eager" in name or i >= 5):
                        now = bits(b)
                        if keep is None: keep = now
                        else:
                            both = [n for n in now if n in keep]; bad = [n for n in both if now[n].dtype != keep[n].dtype or now[n].shape != keep[n].shape or not torch.equal(now[n], keep[n])]
                            x["weights"] = dict(compared = len(both), only_before = len(keep) - len(both), only_after = len(now) - len(both), changed = len(bad), names = bad[:4])
                        del now
                except Exception: R["errors"][k] = traceback.format_exc()[-1500:]
                print(k, json.dumps(R["pictures"].get(k) or R["errors"][k]), flush = True); save()
            for x, y in (("sdxl_freshB", "sdxl_eager"), ("klein_freshB", "klein_eager"), ("klein_int8_lora", "klein_int8"), ("klein_int8_lora_eager", "klein_int8_eager"), ("sdxl_eager", "sdxl_auto"), ("klein_eager", "klein_auto")):
                if name in (x, y):
                    for tag in ("B", "A", "plain"):
                        u, v = ([k for k in img if k.startswith(z + "_") and k[len(z) + 1:].split("_", 1)[0].isdigit() and k.endswith("_" + tag)] for z in (x, y))
                        for q in dict.fromkeys((*u[:1], *u[-1:])):
                            for w in dict.fromkeys((*v[:1], *v[-1:])): R["far"][f"{q} : {w}"] = far(q, w)
            print(json.dumps(R["far"], indent = 0), flush = True); keep = None; b.unload(); del b; gc.collect(); torch.cuda.empty_cache(); save()
        except Exception: R["errors"][name] = traceback.format_exc()[-1800:]; print(name, R["errors"][name], flush = True); save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
