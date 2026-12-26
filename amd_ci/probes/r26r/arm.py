"""arm.py MODEL ARM OUT_DIR N: one Studio load, pictures at one starting noise.
pair: the load a user gets on Auto (INT8); every prompt once in INT8 and once as stored (the marks taken off for that picture), order swapped each time, first a warm picture each.
off: UNSLOTH_DIFFUSION_GGUF_INT8=0, today's path: must give the pixels of the pair's stored pictures. ref: the 16-bit GGUF of the same model."""
import faulthandler, gc, hashlib, json, logging, os, sys, time
from pathlib import Path
faulthandler.enable(); H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.path.insert(0, os.getcwd())
model, arm, out, n = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]); END = float(os.environ.get("R26R_END", "0")) or time.time() + 1e9
if arm == "off": os.environ["UNSLOTH_DIFFUSION_GGUF_INT8"] = "0"
logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
import same_noise; same_noise.install()
import torch
from core.inference import diffusion as d, diffusion_gguf_int8 as gi8, diffusion_gguf_w8a8 as w8, diffusion_native_w8a8_rdna as rdna
CFG = json.loads(os.environ.get("R26R_CFG") or "{}")
# repo, 4-bit file, 16-bit file, steps, guidance, LoRA, how the kit opens the route ("" = the tree under test takes it by itself, else the family's name)
def _u(repo, stem, *a, full = "BF16"): return (f"unsloth/{repo}-GGUF", f"{stem}-Q4_K_M.gguf", f"{stem}-{full}.gguf", *a)
M = {"f29": _u("FLUX.2-klein-9B", "flux-2-klein-9b", 4, 1.0, "artificialguybr/ANALOG-REDMOND-FLUXKLEIN9B:[FLUX.2.Klein]Analog_Redmond.safetensors", ""),
     "f29b": _u("FLUX.2-klein-base-9B", "flux-2-klein-base-9b", 20, 4.0, None, "flux.2-klein"),
     "f24b": _u("FLUX.2-klein-base-4B", "flux-2-klein-base-4b", 20, 4.0, None, "flux.2-klein"),
     "qi1": _u("Qwen-Image", "qwen-image", 20, 4.0, None, "qwen-image"),
     "f1s": _u("FLUX.1-schnell", "flux1-schnell", 4, 0.0, None, "flux.1"),
     "f1d": _u("FLUX.1-dev", "flux1-dev", 20, 3.5, "alvdansen/flux-koda:araminta_k_flux_koda.safetensors", "flux.1"),
     "f2d": _u("FLUX.2-dev", "flux2-dev", 20, 4.0, None, "flux.2-dev"),
     "ktx": _u("FLUX.1-Kontext-dev", "flux1-kontext-dev", 20, 2.5, None, "flux.1-kontext"),
     "e2509": _u("Qwen-Image-Edit-2509", "qwen-image-edit-2509", 20, 4.0, None, "qwen-image-edit"),
     "lay": _u("Qwen-Image-Layered", "qwen-image-layered", 20, 4.0, None, "qwen-image-layered")}
M.update(CFG.get("models", {})); repo, q4, full, STEPS, GUID, LORA, OPEN = M[model]; SIDE = CFG.get("side", 1024)
P = ["a red fox walking through a birch forest in autumn", "a steam train crossing a stone bridge", "a lighthouse on a cliff at night with a full moon", "a bowl of ramen with a boiled egg on a wooden table",
     "a market street in the rain with yellow umbrellas", "a portrait of an old fisherman with a grey beard, natural light", 'a wooden shop sign that reads "FRESH BREAD DAILY" above the door of a small bakery, morning light', 'a chalkboard in a cafe with the handwritten words "Soup of the day: tomato, 4.50" and a drawing of a bowl']
EDITS = ["Put a small red knitted hat on the fox. Keep everything else the same.", "Add a green hot air balloon in the sky on the right side. Keep the train, the bridge and everything else the same.", "Add a small white sailing boat with a light on the sea. Keep everything else the same.", "Put a pair of black chopsticks on the rim of the bowl. Keep everything else the same.",
         'Write the words "FLY HIGH" in large white letters in the sky. Keep everything else the same.', "Change the colour of the robot from white to blue. Keep everything else the same.", "Make all sails of the ship dark red. Keep the ship, the sea and the sky the same.", 'Replace the yellow umbrellas with red ones and add a black shop sign on the left wall that says "CAFE". Keep everything else the same.']
EDIT = model in ("ktx", "e2509", "lay") or CFG.get("edit"); P = EDITS if EDIT else P
r = {"model": model, "arm": arm, "opened_by_kit": OPEN, "pics": []}; rf = out / f"{model}_{arm}.json"; save = lambda: rf.write_text(json.dumps(r, indent = 1)); CHECK, SEEN = [], set()


def EXTRA(i):
    if not EDIT: return {"negative_prompt": " "} if model == "qi1" else {}
    import base64
    return dict(init_image = "data:image/jpeg;base64," + base64.b64encode((H / f"in_{i}.jpg").read_bytes()).decode(), workflow = "edit", **({} if model == "ktx" else {"negative_prompt": " "}))


def check_arithmetic():
    """The card's result for real layers against the plain PyTorch definition of its kernels."""
    import gguf, numpy as np
    from torch.nn.functional import linear
    rows = []
    for name, x, weight, qt, bias, y in CHECK:
        fp32 = torch.from_numpy(np.array(gguf.quants.dequantize(weight.numpy(), gguf.GGMLQuantizationType(int(qt))), dtype = np.float32)); x2 = x.reshape(-1, x.shape[-1])[:512]; y2 = y.reshape(-1, y.shape[-1])[:512].float()
        rel = lambda a, b: round(float((a - b).norm() / b.norm()), 6)
        xq, xs = rdna.reference_rotq(x2, 256); wq, ws = rdna.reference_rotq(fp32.to(torch.bfloat16), 256); ref = rdna.reference_mm_stock(xq, xs, wq, ws, bias, torch.bfloat16).float(); exact = linear(x2.float(), fp32, None if bias is None else bias.float())
        rows.append(dict(layer = name, quant = str(qt), shape = list(fp32.shape), rows = int(x.numel() // x.shape[-1]), card_vs_reference = rel(y2, ref), card_vs_stored = rel(y2, exact), reference_vs_stored = rel(ref, exact)))
    r["arithmetic"] = rows; [print("ARITH", json.dumps(q), flush = True) for q in rows]


def watch(transformer):
    names = {id(m): k for k, m in transformer.named_modules()}; real = w8.multiply
    def multiply(module, inputs, codes, bias):
        y = real(module, inputs, codes, bias); key = (module.in_features, module.out_features)
        if key not in SEEN and len(SEEN) < 6: SEEN.add(key); CHECK.append((names.get(id(module), "?"), inputs.detach().cpu(), module.weight.as_tensor().detach().cpu(), module.weight.quant_type, None if bias is None else bias.detach().cpu(), y.detach().cpu()))
        return y
    w8.multiply = multiply; return lambda: setattr(w8, "multiply", real)


def radeon_as_nvidia():
    """takes() lists NVIDIA cards only; this Radeon runs the same rotated INT8 arithmetic. The model's own rule stays as in the tree, except for a model the kit opens (OPEN)."""
    import types
    if OPEN:
        gi8.NOT_COMPARED = frozenset(); gi8.COMPARED_RELEASE = {}; gi8.FAMILIES = gi8.FAMILIES | {OPEN}
        if OPEN != "flux.2-klein": gi8.ROTATED_BY_THE_ROUTE = gi8.ROTATED_BY_THE_ROUTE | {OPEN}
    real, card = gi8.takes, types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16); told = []
    def takes(fam, target, *a, **k):
        v = real(fam, card, *a, **k)
        if (a, v) not in told: told.append((a, v)); print("TAKES", getattr(fam, "name", None), a, v, flush = True)
        return v
    gi8.takes = takes; gi8.checked = lambda target: True


def one_picture(images):
    """The picture, or the layers of the layered model side by side on white."""
    from PIL import Image
    if model != "lay": return images[0]
    s = Image.new("RGB", (sum(x.width for x in images), images[0].height), "white"); at = 0
    for x in images: x = x.convert("RGBA"); s.paste(x, (at, 0), x); at += x.width
    return s


def main():
    radeon_as_nvidia()
    b = d.DiffusionBackend(); t = time.time(); r["disk_free_gb"] = __import__("shutil").disk_usage(os.environ.get("HF_HOME", "/") if Path(os.environ.get("HF_HOME", "/")).exists() else "/").free >> 30
    kw = dict(repo_id = repo, gguf_filename = full if arm == "ref" else q4, text_encoder_quant = CFG.get("te", "fp8" if model == "f2d" else "off"), transformer_cache = "off", **({"transformer_quant": "off"} if arm == "ref" else {}), **CFG.get("load", {}))
    for turn in range(4):
        b.begin_load(**kw)
        while (p := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(1)
        if p["phase"] == "ready": break
        print("LOAD ERROR", str(p)[:800], flush = True); r["load_error"] = str(p)[:800]
        if not any(w in str(p) for w in ("stall", "onnection", "imeout", "imed out")): break
        time.sleep(20)
    s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("loaded", "repo_id", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}; r["reason"] = str((s.get("resolved") or {}).get("transformer_quant"))[:500]
    print("STATUS", json.dumps(r["status"]), r["reason"], flush = True); save()
    tr = b._state.pipe.transformer; r["class"] = type(b._state.pipe).__name__; marks = [(m, getattr(m, w8._MARK)) for m in tr.modules() if getattr(m, w8._MARK, 0)]; r["marked"] = len(marks)
    if arm == "pair" and not marks: raise SystemExit("VOID: the default load marked no layer")
    if arm != "pair" and marks: raise SystemExit("VOID: layers marked")

    def pic(i, side, tag = "", loras = None):
        if time.time() > END: r["cut"] = f"time limit before {i}{side}{tag}"; return save()
        if arm == "pair": [setattr(m, w8._MARK, v if side == "int8" else 0) for m, v in marks]
        gc.collect(); cuda = torch.cuda.is_available()
        if cuda: torch.cuda.reset_peak_memory_stats()
        c0 = w8.call_count(); t = time.time(); im = one_picture(b.generate(prompt = P[i], width = SIDE, height = SIDE, steps = STEPS, seed = 42, guidance = GUID, **EXTRA(i), **({"loras": loras} if loras else {}))["images"]); dt = round(time.time() - t, 2)
        im.save(out / f"{model}_{side}_q{i}{tag}.png")
        r["pics"].append({"i": i, "side": side, "tag": tag, "s": dt, "int8_calls": w8.call_count() - c0, "peak_mib": torch.cuda.max_memory_allocated() >> 20 if cuda else None, "px": hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16]}); print("PIC", model, arm, json.dumps(r["pics"][-1]), flush = True); save()
        if (side == "int8") != bool(r["pics"][-1]["int8_calls"]): raise SystemExit("VOID: INT8 multiplies do not fit the side")

    if arm == "pair":
        undo = watch(tr); pic(0, "int8", "_warm"); undo(); pic(0, "stored", "_warm"); check_arithmetic(); CHECK.clear(); save()
        for i in range(n): [pic(i, side) for side in (("int8", "stored") if i % 2 == 0 else ("stored", "int8"))]
        if LORA and n > 1:
            L = [(LORA, 0.8)]
            try: [pic(1, side, tag, l) for side, tag, l in (("int8", "_lora_warm", L), ("stored", "_lora_warm", L), ("int8", "_lora", L), ("stored", "_lora", L), ("int8", "_after_lora", None))]
            except Exception as e: r["lora_error"] = repr(e)[:600]; print("LORA ERROR", r["lora_error"], flush = True)
    else: [pic(i, "off" if arm == "off" else "ref") for i in range(n)]
    r["done"] = True; save()


try: main()
except BaseException as e:
    import traceback
    r["error"] = (str(e) if isinstance(e, SystemExit) else traceback.format_exc())[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
os._exit(0)
