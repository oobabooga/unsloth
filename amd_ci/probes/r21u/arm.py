"""arm.py MODEL ARM OUT_DIR PICTURES (0+4+7): one Studio load of a 4-bit GGUF on a card treated as one without bf16, pictures at one starting noise. ARM: f32 (float32 as before the change), fp16 (block multiplies and attention in float16), attn (attention only)."""
import base64, faulthandler, io, json, logging, os, sys, time
from pathlib import Path
faulthandler.enable(); H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.path.insert(0, os.getcwd())
model, arm, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); WANT = [int(x) for x in sys.argv[4].split("+")]; END = float(os.environ.get("R21U_END", "0")) or time.time() + 1e9
logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
import same_noise; same_noise.install()
import torch
from core.inference import diffusion as d, diffusion_fp16_attention as fa, diffusion_gguf_fp16 as gf
CFG = json.loads(os.environ.get("R21U_CFG") or "{}")
M = {"edit": ("Qwen/Qwen-Image-Edit-2511", "unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf"), "t2i": ("Qwen/Qwen-Image-2512", "unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf"),
     "edit2509": ("Qwen/Qwen-Image-Edit-2509", "unsloth/Qwen-Image-Edit-2509-GGUF", "Qwen-Image-Edit-2509-Q4_K_M.gguf"), "t2i1": ("Qwen/Qwen-Image", "unsloth/Qwen-Image-GGUF", "qwen-image-Q4_K_M.gguf")}
M.update(CFG.get("models", {})); EDIT = model.startswith("edit")
T2I = ["a red fox walking through a birch forest in autumn", "a steam train crossing a stone bridge", "a lighthouse on a cliff at night with a full moon", "a bowl of ramen with a boiled egg on a wooden table",
       "a market street in the rain with yellow umbrellas", "a portrait of an old fisherman with a grey beard, natural light", 'a wooden shop sign that reads "FRESH BREAD DAILY" above the door of a small bakery, morning light', 'a chalkboard in a cafe with the handwritten words "Soup of the day: tomato, 4.50" and a drawing of a bowl']
EDITS = ["Put a small red knitted hat on the fox. Keep everything else the same.", "Add a green hot air balloon in the sky on the right side. Keep the train, the bridge and everything else the same.", "Add a small white sailing boat with a light on the sea. Keep everything else the same.", "Put a pair of black chopsticks on the rim of the bowl. Keep everything else the same.",
         'Write the words "FLY HIGH" in large white letters in the sky. Keep everything else the same.', "Change the colour of the robot from white to blue. Keep everything else the same.", "Make all sails of the ship dark red. Keep the ship, the sea and the sky the same.", 'Replace the yellow umbrellas with red ones and add a black shop sign on the left wall that says "CAFE". Keep everything else the same.']
PROMPTS = EDITS if EDIT else T2I; SIDE, STEPS = CFG.get("side", 1024), CFG.get("steps", 20)
r = {"model": model, "arm": arm, "pics": []}; rf = out / f"{model}_{arm}.json"; save = lambda: rf.write_text(json.dumps(r, indent = 1))
assert os.environ["UNSLOTH_STUDIO_ROCM_BF16"] == "0"  # Studio's own switch: the load takes float16, which this family promotes to float32, as on a card without bf16
if arm != "f32": fa.card_has_only_fp16_tensor_cores = gf.card_has_only_fp16_tensor_cores = lambda device: True  # the change asks for an NVIDIA Volta / Turing card
if arm == "attn": os.environ["UNSLOTH_DIFFUSION_GGUF_FP16"] = "0"


def main():
    base, repo, name = M[model]
    kw = dict(repo_id = repo, gguf_filename = name, transformer_quant = "off", text_encoder_quant = "off", attention_backend = "native", int8_attention = "off", transformer_cache = "off", **CFG.get("load", {}), **CFG.get("gguf_load", {}))
    b = d.DiffusionBackend(); t = time.time()
    for turn in range(4):
        b.begin_load(**kw)
        while (p := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(1)
        if p["phase"] == "ready": break
        print("LOAD ERROR", str(p)[:800], flush = True); r["load_error"] = str(p)[:800]
        if "stall" not in str(p) and "onnection" not in str(p) and "imeout" not in str(p): break
        time.sleep(20)
    s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("loaded", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}
    print("STATUS", json.dumps(r["status"]), flush = True); save()
    tr = b._state.pipe.transformer; gpu = torch.cuda.is_available(); mib = lambda x: x >> 20; mem = {}
    r["layers"] = sum(1 for m in tr.modules() if getattr(m.__dict__.get("forward"), "__func__", None) is gf._forward); r["layers_float32"] = sum(1 for m in tr.modules() if type(m).__name__ == "GGUFLinear" and m.compute_dtype == torch.float32); r["attention_fp16"] = fa.installed()
    r["quant"] = {}
    for q in tr.parameters(): k = str(getattr(q, "quant_type", None) or q.dtype); r["quant"][k] = r["quant"].get(k, 0) + 1
    print("PATH", model, arm, "fp16 layers", r["layers"], "of", r["layers_float32"], "attention fp16", r["attention_fp16"], r["quant"], flush = True)
    if gpu:  # the denoiser's own need above what is loaded, per picture
        def before(m, a, k):
            if "start" not in mem: torch.cuda.reset_peak_memory_stats(); mem["start"] = torch.cuda.memory_allocated()
        def after(m, a, k, o): mem["peak"] = torch.cuda.max_memory_allocated()
        tr.register_forward_pre_hook(before, with_kwargs = True); tr.register_forward_hook(after, with_kwargs = True)
    todo = [(i, "") for i in WANT] + ([(WANT[0], "_again")] if arm == "f32" and len(WANT) > 1 else [])
    for i, tag in todo:
        if time.time() > END: r["cut"] = f"time limit before {i}{tag}"; break
        kw = dict(prompt = PROMPTS[i], width = SIDE, height = SIDE, steps = STEPS, seed = 42, guidance = 4.0, negative_prompt = " ")
        if EDIT:
            from PIL import Image
            im = Image.open(H / f"in_{i}.jpg").convert("RGB"); buf = io.BytesIO(); im = im.resize((SIDE, SIDE)) if SIDE != 1024 else im; im.save(buf, "PNG"); kw.update(init_image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), workflow = "edit")
        c0, a0 = gf.CALLS[0], fa.CALLS[0]; mem.clear(); t = time.time(); im = b.generate(**kw)["images"][0]; dt = round(time.time() - t, 1); f = out / f"{model}_{arm}_q{i}{tag}.png"; im.save(f)
        import hashlib
        r["pics"].append({"i": i, "tag": tag, "s": dt, "fp16_multiplies": gf.CALLS[0] - c0, "fp16_attentions": fa.CALLS[0] - a0, "denoise_mib": mib(mem["peak"] - mem["start"]) if "peak" in mem else None, "loaded_mib": mib(mem["start"]) if mem else None, "whole_mib": mib(torch.cuda.max_memory_allocated()) if gpu else None, "size": im.size, "px": hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16]}); print("PIC", model, arm, json.dumps(r["pics"][-1]), flush = True); save()
        got = (r["pics"][-1]["fp16_multiplies"] > 0, r["pics"][-1]["fp16_attentions"] > 0)
        if got != {"f32": (False, False), "fp16": (True, True), "attn": (False, True)}[arm]: raise SystemExit(f"VOID: wrong path {got}")
    r["done"] = True; save()


try: main()
except BaseException as e:
    import traceback
    r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
os._exit(0)
