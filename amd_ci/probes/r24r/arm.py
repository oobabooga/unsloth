"""arm.py KIND ARM OUT_DIR N TAG: see r24r_probe.py. Runs in the tree of its arm (cwd)."""
import faulthandler, hashlib, json, logging, os, sys, time
from pathlib import Path
T0 = time.time(); faulthandler.enable(); H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.path.insert(0, os.getcwd())
kind, arm, out, n, tag = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; END = float(os.environ.get("R24R_END", "0")) or time.time() + 1e9
STACKS = open(out / f"stacks_{tag}.txt", "w"); faulthandler.dump_traceback_later(float(os.environ.get("R24R_STACKS_S", "200")), repeat = True, file = STACKS)
if sys.platform == "linux":
    import ctypes
    try: ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)  # a sibling may read this process's stacks
    except Exception: pass
logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
import same_noise; same_noise.install()
import torch
from core.inference import diffusion as d, family_profile
CFG = json.loads(os.environ.get("R24R_CFG") or "{}"); REPO = CFG.get("repo", "unsloth/Z-Image-Turbo" if arm.endswith("z") else "unsloth/FLUX.2-klein-4B"); SIDE = CFG.get("side", 1024); STEPS = CFG.get("steps", 4); LORA = [(CFG.get("lora", "adirik/pixel-art-lora-flux.2-klein-4B"), 1.0)]
PROMPTS = ["a red fox walking through a birch forest in autumn", "a steam train crossing a stone bridge", "a lighthouse on a cliff at night with a full moon", "a bowl of ramen with a boiled egg on a wooden table",
    "a market street in the rain with yellow umbrellas", "a portrait of an old fisherman with a grey beard, natural light", 'a wooden shop sign that reads "FRESH BREAD DAILY" above the door of a small bakery, morning light', 'a chalkboard in a cafe with the handwritten words "Soup of the day: tomato, 4.50" and a drawing of a bowl',
    "a hot air balloon over a green valley, early morning mist", "a glass jar of honey next to a honeycomb, macro photo", "a pencil drawing of an old windmill", "two children building a sand castle on a beach, seen from behind", "an isometric model of a small library with bookshelves", "a snow covered village at dusk with lit windows",
    "a blue sports car in front of a concrete wall, overcast light", 'a travel poster for the mountains with the words "HIGH TRAILS" in bold letters', "a grey cat asleep on a window sill with potted herbs", "an oil painting of a harbour with fishing boats", "a violin on a red velvet cloth, soft side light", "an astronaut planting a tree on a rocky plain",
    "a stack of pancakes with blueberries, top view", "a wide desert road with a single petrol station at noon", 'a street sign that reads "MAPLE AVENUE" next to a brick house', "a tropical greenhouse with orchids and wet glass"]
r = {"kind": kind, "arm": arm, "tree": str(Path(family_profile.__file__).resolve().parents[2]), "change": hasattr(family_profile.FamilyProfile, "rdna_explicit_w8a8_variants"), "import_s": round(time.time() - T0, 2), "loads": [], "pics": []}
assert Path(r["tree"]) == Path(os.getcwd()).resolve() and r["change"] == arm.startswith("o"), r
rf = out / f"{tag}.json"; save = lambda: rf.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); b = d.DiffusionBackend(); GPU = torch.cuda.is_available(); KNOWN = {}


def load(**extra):
    kw = dict(repo_id = REPO, model_kind = "pipeline", transformer_quant = "off" if arm.startswith("ref") else "int8", **({} if kind != "pic" else dict(text_encoder_quant = "off", attention_backend = "native", int8_attention = "off", transformer_cache = "off")), **CFG.get("load", {}), **extra); GPU and torch.cuda.reset_peak_memory_stats()
    for _ in range(4 if kind == "pic" else 1):
        t = time.time(); b.begin_load(**kw)
        while (q := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(0.1)
        if q["phase"] == "ready": break
        print("LOAD ERROR", str(q)[:800], flush = True); r["load_error"] = str(q)[:800]; time.sleep(10)
    s = b.status(); tr = b._state.pipe.transformer; nat = {k: m for k, m in tr.named_modules() if type(m).__name__ == "NativeWeightOnlyLinear"}; tq = (s.get("resolved") or {}).get("transformer_quant") or {}
    L = {"s": round(time.time() - t, 2), "peak": torch.cuda.max_memory_allocated() >> 20 if GPU else 0, "reason": str(tq.get("reason"))[:200], "artifact": tq.get("artifact"), "native": len(nat), "blocks": sorted({f"act{int(m.act_int8)}/rot{m.rot_group}" for m in nat.values()}), "text": type(getattr(tr, "context_embedder", None)).__name__, **{k: s.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}}
    r["loads"].append(L); print("STATUS", json.dumps(L), flush = True); save()


def hip_libraries():
    """Libraries of this process that link against HIP: which of them came after Studio's own import."""
    if sys.platform != "linux": return set()
    files = {x.split()[-1] for x in open("/proc/self/maps") if ".so" in x and "/" in x}; found = set()
    for f in files:
        try:
            if f not in KNOWN and os.path.getsize(f) < 200 << 20: KNOWN[f] = b"libamdhip64" in Path(f).read_bytes()
        except OSError: pass
    return {Path(f).name for f in files if KNOWN.get(f)}


def others():
    """Who else uses the card right now: GPU processes the driver lists, and its load while this process is idle."""
    try:
        busy = []; f = next(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
        for _ in range(4): time.sleep(0.05); busy.append(int(f.read_text()))
        return {"gpu_processes": len(list(Path("/sys/class/kfd/kfd/proc").glob("[0-9]*"))), "idle_load": min(busy)}
    except Exception as e: return {"unread": f"{type(e).__name__}"}


def pic(i, name, **gen):
    if GPU: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    around = others() if kind == "pic" else {}
    t = time.perf_counter(); im = b.generate(prompt = PROMPTS[i % len(PROMPTS)], width = SIDE, height = SIDE, steps = STEPS, seed = 42, **CFG.get("gen", {}), **gen)["images"][0]; dt = round(time.perf_counter() - t, 3)
    x = {"i": i, "name": name, "s": dt, "peak": torch.cuda.max_memory_allocated() >> 20 if GPU else 0, "px": hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16], **around}
    if not name.startswith("warm"): im.save(out / f"{tag}_{name}.png")
    r["pics"].append(x); print("PIC", tag, json.dumps(x), flush = True); save()


def main():
    before = hip_libraries(); mods = "bitsandbytes" in sys.modules, "diffusers" in sys.modules, "torchvision" in sys.modules; load()
    r["libraries"] = {"before": sorted(before), "added": sorted(hip_libraries() - before), "bnb_diffusers_torchvision_before": mods}; print("STATUS libraries", r["libraries"], flush = True)
    if kind == "start": r["ready_since_start_s"] = round(time.time() - T0, 2)
    elif kind == "pic":
        for i in range(-2, n):
            if time.time() > END: r["cut"] = f"time limit before {i}"; break
            pic(i, f"warm{i + 2}" if i < 0 else f"q{i:02d}")
    elif kind == "first":
        r["ready_since_start_s"] = round(time.time() - T0, 2); pic(0, "first"); r["first_picture_since_start_s"] = round(time.time() - T0, 2); pic(1, "second"); pic(2, "third")
    else:
        for name, kw in (("warm0", {}), ("plain", {}), ("lora", {"loras": LORA}), ("lora_again", {"loras": LORA}), ("after", {"loras": []})):
            try: pic(0, name, **kw)
            except Exception as e: r.setdefault("lora_errors", []).append(f"{name}: {type(e).__name__}: {e}"[:500]); print("LORA error", name, str(e)[:300], flush = True); save()
        b.unload()
        try: load(loras = LORA); pic(0, "loadlora", loras = LORA); pic(0, "loadlora_again", loras = LORA); b.unload(); load(); pic(0, "gone")
        except Exception as e: r.setdefault("lora_errors", []).append(f"load with LoRA: {type(e).__name__}: {e}"[:500]); print("LORA error load", str(e)[:300], flush = True); save()
    r["done"] = True; save()


try: main()
except BaseException:
    import traceback
    r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
sys.stdout.flush(); os._exit(0)
