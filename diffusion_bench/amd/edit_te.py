"""FLUX.3 klein edit: where the time before the first step goes. python edit_te.py CHECKOUT OUT.json"""
import base64, io, json, os, platform, sys, threading, time, traceback
CK, OUT = sys.argv[1:3]
sys.path.insert(0, os.path.join(CK, "studio", "backend"))
import torch
from PIL import Image, ImageDraw
from core.inference import diffusion as D
R = {"os": platform.system(), "torch": torch.__version__, "cpus": os.cpu_count(), "threads": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
     "omp": os.environ.get("OMP_NUM_THREADS"), "rows": []}
ROW = {}


def sync():
    if torch.cuda.is_initialized(): torch.cuda.synchronize()


def add(k, v): ROW.setdefault(k, []).append(round(v, 4))


def timed(name, fn):
    def run(*a, **k):
        sync(); t = time.perf_counter()
        try: return fn(*a, **k)
        finally: sync(); add(name, time.perf_counter() - t); add(name + "_at", t - ROW["_t0"])
    return run


def picture(seed):
    im = Image.new("RGB", (1024, 1024), (40 + seed * 20, 90, 160)); d = ImageDraw.Draw(im)
    for i in range(12): d.ellipse([60 * i, 40 * i + seed * 9, 60 * i + 260, 40 * i + 260], fill = (20 * i, 255 - 18 * i, 60 + 9 * seed))
    b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()


def save(): json.dump(R, open(OUT, "w"), indent = 1, default = str)


try:
    e = D.DiffusionBackend(); t = time.time()
    e.begin_load("unsloth/flux-3-image-klein-FP8", local_files_only = False)
    while True:
        p = e.load_progress() or {}
        if p.get("phase") == "ready": break
        if p.get("phase") == "error" or time.time() - t > 2400: raise RuntimeError(f"load: {p}")
        time.sleep(0.2)
    R["load_s"] = round(time.time() - t, 1); pipe = e._state.pipe; te = pipe.text_encoder
    R["resolved"] = {k: v.get("value") for k, v in (e.status().get("resolved") or {}).items() if isinstance(v, dict)}
    ps = list(te.parameters()) + list(te.buffers()); dev = {}
    for x in ps: k = f"{x.device}/{x.dtype}"; dev[k] = round(dev.get(k, 0) + x.numel() * x.element_size() / 2**30, 3)
    kinds = {}
    for m in te.modules():
        if "Linear" in type(m).__name__: kinds[type(m).__module__.split(".")[-1] + "." + type(m).__name__] = kinds.get(type(m).__module__.split(".")[-1] + "." + type(m).__name__, 0) + 1
    R["te"] = {"placement_gib": dev, "linears": kinds, "attn": getattr(te.config, "_attn_implementation", None), "hooked": bool(getattr(te, "_hf_hook", None))}
    cls = type(pipe); cls.encode_prompt = timed("encode_prompt", cls.encode_prompt)
    tk = type(pipe.tokenizer); tk.__call__ = timed("tokenizer", tk.__call__); tk.apply_chat_template = timed("chat_template", tk.apply_chat_template)
    pipe.vae.encode = timed("vae_encode", pipe.vae.encode)
    stacks = [m for m in te.modules() if isinstance(m, torch.nn.ModuleList) and len(m) >= 24]; layers = list(stacks[0]) if stacks else []
    clock = {}
    def pre(m, *a): sync(); clock[id(m)] = time.perf_counter()
    def post(m, *a): sync(); add("layers", time.perf_counter() - clock[id(m)]); add("layer_at", clock[id(m)] - ROW["_t0"])
    for m in layers: m.register_forward_pre_hook(pre); m.register_forward_hook(post)
    R["n_layers"] = len(layers)
    W = ["Make it a snowy evening with warm lights in the windows and a cat on the wall", "Turn the scene into a watercolor painting with soft edges and pale morning light",
         "Replace the background with a busy harbour at sunset, keep the circles unchanged", "Give everything a brushed metal look, add rain and a neon sign in the corner", "Add a wooden table in front and place three green apples on top of the table"]
    first_step = [None]
    def watch(stop):
        while not stop.is_set():
            g = e.generate_progress() or {}
            if (g.get("step") or 0) >= 1 and first_step[0] is None: first_step[0] = time.perf_counter()
            time.sleep(0.005)
    for i, prompt in enumerate(W):
        ROW.clear(); first_step[0] = None; stop = threading.Event(); th = threading.Thread(target = watch, args = (stop,), daemon = True); sync(); ROW["_t0"] = t0 = time.perf_counter(); th.start()
        e.generate(prompt = prompt, width = 1024, height = 1024, steps = 4, guidance = 1.0, seed = 5 + i, init_image = picture(i))
        total = time.perf_counter() - t0; stop.set(); th.join()
        r = {k: v for k, v in ROW.items() if k != "_t0"}; r.update(edit = i + 1, total_s = round(total, 2), first_step_s = first_step[0] and round(first_step[0] - t0, 2))
        r["layers_sum"] = round(sum(r.get("layers", [])), 3); R["rows"].append(r); save()
        print("EDIT", json.dumps({k: v for k, v in r.items() if k not in ("layers", "layer_at")}), "layers first 4", r.get("layers", [])[:4], "median", sorted(r.get("layers", [0]))[len(r.get("layers", [0])) // 2], flush = True)
    ROW.clear(); ROW["_t0"] = time.perf_counter()
    for i in range(3): pipe.encode_prompt(W[i] + f" and also a small bridge number {i}", device = next(iter(te.parameters())).device if ps else None)
    R["encode_alone"] = {k: v for k, v in ROW.items() if k not in ("_t0",)}; print("ALONE", json.dumps({k: v for k, v in R["encode_alone"].items() if k in ("encode_prompt", "tokenizer", "chat_template")}), flush = True)
    print("TE", json.dumps(R["te"]), R["threads"], R["cpus"], R["resolved"].get("text_encoder_quant"), flush = True); R["ok"] = True
except BaseException as x:
    traceback.print_exc(); R["error"] = repr(x)[:500]
save(); sys.stdout.flush(); os._exit(0 if R.get("ok") else 1)
