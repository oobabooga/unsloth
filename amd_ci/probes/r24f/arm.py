"""arm.py MODEL ARM OUT_DIR N: one Studio load, N pictures. ARM: ref (16 bits), wo (int8 as Studio picks it here), off / on (rotated INT8 multiply; the prompt layers with rounded / unrounded input), off2 (off again)."""
import faulthandler, hashlib, json, logging, os, sys, time
from pathlib import Path
faulthandler.enable(); H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.path.insert(0, os.getcwd())
model, arm, out, n = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]); END = float(os.environ.get("R24F_END", "0")) or time.time() + 1e9
KLEIN = model == "klein"; SW = "UNSLOTH_DIFFUSION_INT8_FLOAT_TEXT_INPUT"
os.environ.update(UNSLOTH_DIFFUSION_PREQUANT_CACHE="0", UNSLOTH_DIFFUSION_NATIVE_CACHE_RESIDENT="0")
if KLEIN and arm.startswith("o") and not os.environ.get("R24F_NVIDIA"): os.environ["UNSLOTH_NATIVE_INT8_ACT"] = "1"
if KLEIN and arm.startswith("off"): os.environ[SW] = "0"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout)
import same_noise; same_noise.install()
import torch
from core.inference import diffusion as d, diffusion_transformer_quant as tq
CFG = json.loads(os.environ.get("R24F_CFG") or "{}"); REPO = CFG.get("repo") or {"klein": "unsloth/FLUX.2-klein-4B", "krea2": "unsloth/Krea-2-Turbo"}[model]; SIDE = CFG.get("side", 1024); STEPS = CFG.get("steps", {"klein": 4, "krea2": 8}[model])
PROMPTS = ["a red fox walking through a birch forest in autumn", "a steam train crossing a stone bridge", "a lighthouse on a cliff at night with a full moon", "a bowl of ramen with a boiled egg on a wooden table",
    "a market street in the rain with yellow umbrellas", "a portrait of an old fisherman with a grey beard, natural light", 'a wooden shop sign that reads "FRESH BREAD DAILY" above the door of a small bakery, morning light', 'a chalkboard in a cafe with the handwritten words "Soup of the day: tomato, 4.50" and a drawing of a bowl',
    "a hot air balloon over a green valley, early morning mist", "a glass jar of honey next to a honeycomb, macro photo", "a pencil drawing of an old windmill", "two children building a sand castle on a beach, seen from behind", "an isometric model of a small library with bookshelves", "a snow covered village at dusk with lit windows",
    "a blue sports car in front of a concrete wall, overcast light", 'a travel poster for the mountains with the words "HIGH TRAILS" in bold letters', "a grey cat asleep on a window sill with potted herbs", "an oil painting of a harbour with fishing boats", "a violin on a red velvet cloth, soft side light", "an astronaut planting a tree on a rocky plain",
    "a stack of pancakes with blueberries, top view", "a wide desert road with a single petrol station at noon", 'a street sign that reads "MAPLE AVENUE" next to a brick house', "a tropical greenhouse with orchids and wet glass"]
r = {"model": model, "arm": arm, "pics": []}; rf = out / f"{model}_{arm}.json"; save = lambda: rf.write_text(json.dumps(r, indent=1)); TEXT = ("text_fusion.", "txt_in.")


def patch_krea():
    real = tq._quantize_native
    def build(pipe, scheme, **k):
        from core.inference.diffusion_native_quant import native_linear_class
        C, hit, tr = native_linear_class(), 0, pipe.transformer
        for name, m in list(tr.named_modules()):  # plain INT8 weights, no rotation, input as it comes; built first, so the build below skips them
            if name.startswith(TEXT) and isinstance(m, torch.nn.Linear) and min(m.in_features, m.out_features) >= 512:
                par, _, leaf = name.rpartition("."); par = tr.get_submodule(par); new = C(m, "int8"); hit += 1
                par.__setitem__(int(leaf), new) if leaf.isdigit() else setattr(par, leaf, new)
        r["unrounded"] = hit; return real(pipe, scheme, **k)
    tq._quantize_native = build


def main():
    if model == "krea2" and arm == "on": patch_krea()
    kw = dict(repo_id=REPO, model_kind="pipeline", transformer_quant="off" if arm == "ref" else "int8", text_encoder_quant="off", attention_backend="native", int8_attention="off", transformer_cache="off", **CFG.get("load", {})); b = d.DiffusionBackend(); t = time.time()
    for _ in range(4):
        b.begin_load(**kw)
        while (p := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(0.5)
        if p["phase"] == "ready": break
        print("LOAD ERROR", str(p)[:800], flush=True); r["load_error"] = str(p)[:800]; time.sleep(15)
    s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("loaded", "dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}; r["reason"] = str((s.get("resolved") or {}).get("transformer_quant"))[:400]
    tr = b._state.pipe.transformer; nat = {k: m for k, m in tr.named_modules() if type(m).__name__ == "NativeWeightOnlyLinear"}; text = lambda k: k == "context_embedder" or k.startswith(TEXT)
    kind = lambda m: f"{type(m).__name__}/act{int(m.act_int8)}/rot{m.rot_group}" if type(m).__name__ == "NativeWeightOnlyLinear" else f"{type(m).__name__}/{m.weight.dtype}"
    r["text_layers"] = sorted({kind(m) for k, m in tr.named_modules() if text(k) and hasattr(m, "in_features") and min(m.in_features, m.out_features) >= 512}); r["blocks"] = sorted({kind(m) for k, m in nat.items() if not text(k)}); r["native"] = len(nat)
    print("STATUS", json.dumps(r["status"]), r["reason"], "| text layers", r["text_layers"], "| blocks", r["blocks"], len(nat), flush=True); save()
    for i in range(-2, n):
        if time.time() > END: r["cut"] = f"time limit before {i}"; break
        if torch.cuda.is_available(): torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter(); im = b.generate(prompt=PROMPTS[i % len(PROMPTS)], width=SIDE, height=SIDE, steps=STEPS, seed=42, **CFG.get("gen", {}))["images"][0]; dt = round(time.perf_counter() - t, 3)
        if i < 0: r.setdefault("warm", []).append(dt); continue
        im.save(out / f"{model}_{arm}_q{i:02d}.png"); r["pics"].append({"i": i, "s": dt, "peak": torch.cuda.max_memory_allocated() >> 20 if torch.cuda.is_available() else 0, "px": hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16]}); print("PIC", model, arm, json.dumps(r["pics"][-1]), flush=True); save()
    r["done"] = True; save()


try: main()
except BaseException:
    import traceback
    r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
os._exit(0)
