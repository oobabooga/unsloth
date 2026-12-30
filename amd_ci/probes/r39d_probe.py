#!/usr/bin/env python3
"""A LoRA picked, or the model unloaded, while Studio compiles a model whose blocks are streamed to the card (group offload): the wait, what stays on the card, and the pictures against an Eager load.
This chip shares its memory with the processor, where Studio never streams, so the probe tells it that the card has its own memory. With streamed blocks Studio compiles in the background on NVIDIA only; the probe lets this chip do the same."""
import argparse, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r39d"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r39d_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r39d_")); ART = out.parent / f"r39d_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
LORA = ("adirik/pixel-art-lora-flux.2-klein-4B", "pixelart_lora.safetensors"); REPO = "black-forest-labs/FLUX.2-klein-4B"; PROMPT = "PXART4. A pixel art of a red fox in fresh snow in front of a small cabin"; F = "klein_style"
R["lines"] = {}; R["waits"] = {}; R["unload"] = {}
try:
    from huggingface_hub import hf_hub_download
    L = W / "loras"; L.mkdir(); shutil.copyfile(hf_hub_download(*LORA, token = False), L / f"{F}.safetensors")
    import torch, unsloth, diffusers, gc, dataclasses, numpy as np
    from core.inference import diffusion as d, diffusion_lora as dl, diffusion_memory as dm
    R["env"] = dict(python = sys.version.split()[0], torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__; dl.loras_dir = lambda: L; PICS = {}; ROOM = [None]
    real = dm._cuda_memory_reading
    def reading(backend, *x, **k):
        free, total, kind, basis = real(backend, *x, **k)
        if ROOM[0]: used = max(0, total - free); total = ROOM[0]; free = max(0, total - 1024 - torch.cuda.memory_reserved() // 2**20)
        return free, total, "discrete_vram", basis
    dm._cuda_memory_reading = reading; now = {"unit": ""}
    pick, arm = d.bg_compile.select_module, d.bg_compile.arm
    d.bg_compile.select_module = lambda pipe, **k: pick(pipe, **{**k, "backend": "cuda"})
    d.bg_compile.arm = lambda module, **k: arm(module, **{**k, "waits": False})

    def on_card(b):
        """MiB of the streamed (not the resident) blocks that are on the card."""
        n = 0; seen = set()
        for g in dm._offload_groups(b._state.pipe.transformer):
            if getattr(g, "_unsloth_resident", False): continue
            for m in g.modules or ():
                for q in m.parameters():
                    if q.device.type == "cuda" and id(q) not in seen: seen.add(id(q)); n += q.nbytes
        return round(n / 2**20)

    was = d._wait_or_pause_bg_compile
    def wait(bg, state, loras, *x, **k):
        busy = bg is not None and bg.compiling(); t = time.time(); r = was(bg, state, loras, *x, **k)
        if busy and loras: now["wait"] = round(time.time() - t, 2); now["left_on_card"] = on_card(now["b"]); now["bg_after"] = bg.state
        return r
    d._wait_or_pause_bg_compile = wait

    def load(name, **extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(REPO, transformer_quant = "off", **extra)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 1200: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.2)
        s = b._state; g = dm._offload_groups(s.pipe.transformer); R["loads"][name] = dict(s = round(time.time() - t, 1), offload = s.offload_policy, streamed = sum(not getattr(x, "_unsloth_resident", False) for x in g), resident = sum(bool(getattr(x, "_unsloth_resident", False)) for x in g), dtype = s.dtype, speed = str(s.speed_optims)[:200]); print(name, json.dumps(R["loads"][name]), flush = True); save(); now["b"] = b; return b

    def drop(b): b.unload(); now["b"] = None; gc.collect(); torch.cuda.empty_cache()

    def draw(b, name, lora = False, seed = 11):
        for k in ("wait", "left_on_card", "bg_after"): now.pop(k, None)
        t = time.time(); x = R["pictures"][name] = {}
        try:
            im = b.generate(prompt = PROMPT, width = 512, height = 512, seed = seed, guidance = 1.0, steps = 4, loras = [(F, 1.0)] if lora else None)["images"][0].convert("RGB"); x["s"] = round(time.time() - t, 1); im.save(ART / f"{name}.png")
            PICS[name] = np.asarray(im).astype(int); x["std"] = round(float(PICS[name].std()), 1); x["sha"] = hashlib.sha256(PICS[name].astype("uint8").tobytes()).hexdigest()[:16]
        except Exception as e: x["s"] = round(time.time() - t, 1); x["refused"] = f"{type(e).__name__}: {e}"[:500]
        s = b._state; x.update(compiled = "compiled" in s.speed_optims, bg = getattr(s.bg_compile, "state", None), **{k: now.get(k) for k in ("wait", "left_on_card", "bg_after")}); print(name, json.dumps(x), flush = True); save()

    def until_compiling(b, name, tries = 4):
        """Pictures without the LoRA until a compile runs: True, or False when the model is compiled."""
        for i in range(tries):
            draw(b, f"{name}_{i + 1}"); t = time.time()
            while time.time() - t < 3:
                g = b._state.bg_compile
                if g is not None and g.compiling() and getattr(g, "_thread", None) is not None and g._thread.is_alive() and not getattr(g, "_idle_wait", False): return True
                if g is not None and g.state == "done": return False
                time.sleep(0.02)
        return False

    def settle(b, name):
        g = b._state.bg_compile; t = time.time()
        while time.time() - t < 240 and g is not None and g.compiling(): time.sleep(0.2)
        draw(b, f"{name}_compiled_1"); draw(b, f"{name}_compiled_2")

    for unit, extra, room in (("streamed", dict(memory_mode = "balanced"), None), ("tier24", {}, 20 * 1024)):
        try:
            ROOM[0] = room; b = load(f"{unit}_eager", speed_mode = "eager", **extra); draw(b, f"{unit}_eager_none"); draw(b, f"{unit}_eager_lora", True); draw(b, f"{unit}_eager_lora_2", True); drop(b); del b
            b = load(f"{unit}_auto", **extra); on = until_compiling(b, f"{unit}_first"); R["waits"][f"{unit}_compiling"] = on; time.sleep(2); draw(b, f"{unit}_lora_2.0s", True)
            for delay in ((0.0, 0.4, 1.0, 3.0, 4.5, 6.0, 8.0) if unit == "streamed" else (1.0, 5.0)):
                if not until_compiling(b, f"{unit}_before_{delay}", 3): break
                time.sleep(delay); draw(b, f"{unit}_lora_{delay}s", True)
            until_compiling(b, f"{unit}_last", 3); settle(b, unit); drop(b); del b
            b = load(f"{unit}_unload", **extra); on = until_compiling(b, f"{unit}_unload"); time.sleep(2); before = torch.cuda.memory_allocated() >> 20; t = time.time(); b.unload(); s = round(time.time() - t, 2); now["b"] = None; del b
            gc.collect(); R["unload"][unit] = dict(compiling = on, s = s, before_mib = before, after_mib = torch.cuda.memory_allocated() >> 20); print("unload", unit, json.dumps(R["unload"][unit]), flush = True)
        except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
        save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
