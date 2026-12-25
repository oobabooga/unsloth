"""arm.py MODEL ARM OUT_DIR [N]: one Studio load, N pictures at one starting noise. ARM: ref (released 16-bit weights), stored (GGUF as stored), int8 (every layer turned into rotated INT8 at use), int8o (the same, attn.to_out.0 stays 16-bit)."""
import base64, faulthandler, io, json, logging, os, sys, time
from pathlib import Path
faulthandler.enable(); H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.path.insert(0, os.getcwd())
model, arm, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 8; END = float(os.environ.get("R23A_END", "0")) or time.time() + 1e9
logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
import same_noise; same_noise.install()
import torch
from core.inference import diffusion as d, diffusion_gguf_int8 as gi8, diffusion_gguf_w8a8 as w8, diffusion_native_w8a8_cuda as cr
CFG = json.loads(os.environ.get("R23A_CFG") or "{}")
M = {"edit": ("Qwen/Qwen-Image-Edit-2511", "unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf"), "t2i": ("Qwen/Qwen-Image-2512", "unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf"),
     "edit2509": ("Qwen/Qwen-Image-Edit-2509", "unsloth/Qwen-Image-Edit-2509-GGUF", "Qwen-Image-Edit-2509-Q4_K_M.gguf"), "t2i1": ("Qwen/Qwen-Image", "unsloth/Qwen-Image-GGUF", "qwen-image-Q4_K_M.gguf")}
M.update(CFG.get("models", {})); EDIT = model.startswith("edit")
T2I = ["a red fox walking through a birch forest in autumn", "a steam train crossing a stone bridge", "a lighthouse on a cliff at night with a full moon", "a bowl of ramen with a boiled egg on a wooden table",
       "a market street in the rain with yellow umbrellas", "a portrait of an old fisherman with a grey beard, natural light", 'a wooden shop sign that reads "FRESH BREAD DAILY" above the door of a small bakery, morning light', 'a chalkboard in a cafe with the handwritten words "Soup of the day: tomato, 4.50" and a drawing of a bowl']
EDITS = ["Put a small red knitted hat on the fox. Keep everything else the same.", "Add a green hot air balloon in the sky on the right side. Keep the train, the bridge and everything else the same.", "Add a small white sailing boat with a light on the sea. Keep everything else the same.", "Put a pair of black chopsticks on the rim of the bowl. Keep everything else the same.",
         'Write the words "FLY HIGH" in large white letters in the sky. Keep everything else the same.', "Change the colour of the robot from white to blue. Keep everything else the same.", "Make all sails of the ship dark red. Keep the ship, the sea and the sky the same.", 'Replace the yellow umbrellas with red ones and add a black shop sign on the left wall that says "CAFE". Keep everything else the same.']
PROMPTS = EDITS if EDIT else T2I; SIDE, STEPS = CFG.get("side", 1024), CFG.get("steps", 20)
r = {"model": model, "arm": arm, "pics": []}; rf = out / f"{model}_{arm}.json"; save = lambda: rf.write_text(json.dumps(r, indent = 1))
CHECK = []; SEEN = {}


def check_arithmetic():
    """What the card computed for a real layer against the plain PyTorch definition of the NVIDIA kernels (``reference``: Hadamard groups of 256, one scale per row)."""
    import gguf, numpy as np
    from torch.nn.functional import linear
    rows = []
    for name, x, weight, qt, bias, y in CHECK:
        fp32 = torch.from_numpy(np.array(gguf.quants.dequantize(weight.numpy(), gguf.GGMLQuantizationType(int(qt))), dtype = np.float32)); x2 = x.reshape(-1, x.shape[-1])[:512]; y2 = y.reshape(-1, y.shape[-1])[:512].float()
        xq, xs = cr.reference(x2, 256); rel = lambda a, b: round(float((a - b).norm() / b.norm()), 6)
        def ref(w): q, s = cr.reference(w, 256); return cr.reference_gemm(xq, q, xs, s, bias).float()
        exact = linear(x2.float(), fp32, None if bias is None else bias.float())
        rows.append(dict(layer = name, quant = str(qt), shape = list(fp32.shape), rows = int(x.numel() // x.shape[-1]), card_vs_reference = rel(y2, ref(fp32.to(torch.bfloat16))), card_vs_reference_fp32_weight = rel(y2, ref(fp32)), card_vs_stored = rel(y2, exact), reference_vs_stored = rel(ref(fp32), exact)))
    r["arithmetic"] = rows; [print("ARITH", json.dumps(q), flush = True) for q in rows]


def wrap_multiply(transformer):
    names = {id(m): k for k, m in transformer.named_modules()}; blocks = ("transformer_blocks.0.", f"transformer_blocks.{len(transformer.transformer_blocks) // 2}."); real = w8.multiply
    def multiply(module, inputs, codes, bias):
        y = real(module, inputs, codes, bias); k = names.get(id(module), "")
        SEEN[k] = SEEN.get(k, 0) + 1
        if k.startswith(blocks) and SEEN[k] == 1: CHECK.append((k, inputs.detach().cpu(), module.weight.as_tensor().detach().cpu(), module.weight.quant_type, None if bias is None else bias.detach().cpu(), y.detach().cpu()))
        return y
    w8.multiply = multiply


def main():
    base, repo, name = M[model]
    if arm in ("int8", "int8o"):
        real_takes = gi8.takes  # an NVIDIA-only list; the Radeon of this machine runs the same arithmetic
        def takes(fam, target, *a, **k):
            import types
            return real_takes(fam, types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16), *a, **k)
        gi8.takes = takes; gi8.checked = lambda target: True
    kw = dict(text_encoder_quant = "off", attention_backend = "native", int8_attention = "off", transformer_cache = "off", **CFG.get("load", {}))
    kw.update(dict(repo_id = base, transformer_quant = "off", model_kind = "pipeline") if arm == "ref" else dict(repo_id = repo, gguf_filename = name, **({"transformer_quant": "off"} if arm == "stored" else {}), **CFG.get("gguf_load", {})))
    b = d.DiffusionBackend(); t = time.time()
    for turn in range(4):
        b.begin_load(**kw)
        while (p := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(1)
        if p["phase"] == "ready": break
        print("LOAD ERROR", str(p)[:800], flush = True); r["load_error"] = str(p)[:800]
        if "stall" not in str(p) and "onnection" not in str(p) and "imeout" not in str(p) and "Force download" not in str(p): break
        time.sleep(20)
    s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("loaded", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}; r["reason"] = str((s.get("resolved") or {}).get("transformer_quant"))[:400]
    print("STATUS", json.dumps(r["status"]), r["reason"], flush = True); save()
    tr = b._state.pipe.transformer; r["class"] = type(b._state.pipe).__name__; r["weight_dtypes"] = sorted({str(getattr(q, "quant_type", None) or q.dtype) for q in tr.parameters()})
    if arm == "int8o":
        for k, m in tr.named_modules():
            if k.endswith("attn.to_out.0") and getattr(m, w8._MARK, 0): setattr(m, w8._MARK, 0)
    marked = [k for k, m in tr.named_modules() if getattr(m, w8._MARK, 0)]; r["marked"] = len(marked); r["marked_block0"] = [k for k in marked if k.startswith("transformer_blocks.0.")]
    if arm.startswith("int8"): wrap_multiply(tr)
    todo = [(i, "") for i in range(n)] + ([(0, "_again")] if arm == "stored" and n > 1 else [])
    for i, tag in todo:
        if time.time() > END: r["cut"] = f"time limit before {i}{tag}"; break
        kw = dict(prompt = PROMPTS[i], width = SIDE, height = SIDE, steps = STEPS, seed = 42, guidance = 4.0, negative_prompt = " ")
        if EDIT:
            from PIL import Image
            im = Image.open(H / f"in_{i}.jpg").convert("RGB"); buf = io.BytesIO(); im = im.resize((SIDE, SIDE)) if SIDE != 1024 else im; im.save(buf, "PNG"); kw.update(init_image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), workflow = "edit")
        c0 = w8.call_count(); t = time.time(); im = b.generate(**kw)["images"][0]; dt = round(time.time() - t, 1); f = out / f"{model}_{arm}_q{i}{tag}.png"; im.save(f)
        import hashlib
        r["pics"].append({"i": i, "tag": tag, "s": dt, "int8_calls": w8.call_count() - c0, "size": im.size, "px": hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16]}); print("PIC", model, arm, json.dumps(r["pics"][-1]), flush = True); save()
        if CHECK and "arithmetic" not in r: check_arithmetic(); CHECK.clear(); save()
        if arm.startswith("int8") and not r["pics"][-1]["int8_calls"]: raise SystemExit("VOID: no INT8 multiply ran")
    r["done"] = True; r["peak_mib"] = torch.cuda.max_memory_allocated() >> 20 if torch.cuda.is_available() else None; save()


try: main()
except BaseException as e:
    import traceback
    r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
os._exit(0)
