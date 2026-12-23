"""After-load compile on a real int8 load: python al_life.py CHECKOUT PART OUT (PART: mem | stop | unload | lora)."""
import hashlib, io, json, os, sys, threading, time, traceback
CK, PART, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(CK, "studio", "backend"))
import torch
from core.inference import diffusion as D
from core.inference import diffusion_batch_idle_race as IDLE

assert os.path.realpath(D.__file__).startswith(os.path.realpath(CK)), D.__file__
HEAD = hasattr(D.DiffusionBackend, "after_load_pass")
MODEL = "Qwen/Qwen-Image-2.1"
LORA = "prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA:Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors"
G = 1 << 30
R = {"part": PART, "head": HEAD, "rows": []}
e = D.DiffusionBackend()
CUR = {}


def avail():
    if os.name == "nt":
        import psutil
        return psutil.virtual_memory().available / G
    return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / (1 << 20)


def sample():
    while True:
        try:
            if CUR and torch.cuda.is_initialized():
                CUR["card_free_min"] = min(CUR.get("card_free_min", 1e9), torch.cuda.mem_get_info()[0] / G)
                CUR["ram_avail_min"] = min(CUR.get("ram_avail_min", 1e9), avail())
        except Exception:
            pass
        time.sleep(0.1)


threading.Thread(target = sample, daemon = True).start()


def traces():
    from torch._dynamo.utils import counters
    return int(counters["stats"].get("unique_graphs", 0))


def say(name, **kw):
    row = {"what": name, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in kw.items()}}
    R["rows"].append(row)
    print("LIFE", json.dumps(row), flush = True)
    json.dump(R, open(OUT, "w"), indent = 1)


class phase:
    def __init__(self, name):
        self.name, self.kw = name, {}

    def __enter__(self):
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        CUR.clear(); CUR["on"] = 1
        self.n, self.t = traces(), time.perf_counter()
        return self.kw

    def __exit__(self, *exc):
        s = time.perf_counter() - self.t
        m = {k: round(v, 2) for k, v in CUR.items() if k != "on"}
        CUR.clear()
        say(self.name, s = s, traces = traces() - self.n, alloc_peak = torch.cuda.max_memory_allocated() / G,
            reserved_peak = torch.cuda.max_memory_reserved() / G, alloc_now = torch.cuda.memory_allocated() / G, **m, **self.kw)


def load(name = "load", loras = None):
    with phase(name) as kw:
        a = {"transformer_quant": "int8", "loras": loras} if loras else {}
        e.begin_load(MODEL, local_files_only = False, **a)
        t = time.time()
        while True:
            p = e.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error" or time.time() - t > 1800:
                raise RuntimeError(f"load: {p}")
            time.sleep(0.1)
        st = e.status()
        kw["quant"] = str((st.get("resolved") or {}).get("transformer_quant"))[:120]
        kw["baked"] = D._baked_lora_names(e._state.pipe)
        kw["after_load"] = getattr(e._state, "after_load", None)


def in_pass():
    return bool(IDLE._STATE["running"])


def wait_pass_start(limit = 15):
    t = time.time()
    while HEAD and not in_pass() and time.time() - t < limit:
        time.sleep(0.01)
    return in_pass()


def wait_pass_end(limit = 60):
    t = time.time()
    while time.time() - t < (limit if HEAD else 12):
        alive = any(x.name == "unsloth-compile-after-load" for x in threading.enumerate())
        if HEAD and not alive:
            break
        time.sleep(0.05)
    return time.time() - t


def image(name, loras = None, seed = 7, steps = 8):
    with phase(name) as kw:
        res = e.generate(prompt = "a red fox in fresh snow, morning light", width = 1024, height = 1024, steps = steps, seed = seed, loras = loras)
        im = res["images"][0].convert("RGB")
        kw["sha"] = hashlib.sha256(im.tobytes()).hexdigest()[:12]
    im.save(OUT.replace(".json", f"_{name}.png"))


def used():
    f, t = torch.cuda.mem_get_info()
    return (t - f) / G


try:
    if PART == "mem":
        say("before", card_free = torch.cuda.mem_get_info()[0] / G, ram_avail = avail())
        load()
        with phase("idle") as kw:
            kw["waited"] = round(wait_pass_end(), 1)
        image("first"); image("second")
    elif PART.startswith("gap"):  # the user clicks N seconds after the load
        load(); running = in_pass(); time.sleep(float(PART[3:])); say("click", after = float(PART[3:]), pass_running = in_pass())
        image("first", steps = 25); image("second", steps = 25)
    elif PART == "stop":
        load()
        started = wait_pass_start(); time.sleep(1.5)
        err = []

        def user():
            try:
                e.generate(prompt = "a boat", width = 1024, height = 1024, steps = 8, seed = 1)
                err.append("rendered")
            except BaseException as x:
                err.append(type(x).__name__)
        th = threading.Thread(target = user); th.start(); time.sleep(0.5)
        t = time.perf_counter(); hit = e.cancel_generate(); th.join(120)
        say("request_then_stop", queued_stop_worked = err != ["rendered"], pass_running = started, cancel_said = hit, ended = err, s = time.perf_counter() - t, hung = th.is_alive())
        image("after_stop")
        e.unload(); load("load2")
        started = wait_pass_start(); time.sleep(1.5)
        t = time.perf_counter(); hit = e.cancel_generate()
        while in_pass() and time.perf_counter() - t < 60:
            time.sleep(0.01)
        say("stop_without_request", pass_running = started, cancel_said = hit, s = time.perf_counter() - t)
        wait_pass_end(); image("after_stop2")
    elif PART == "unload":
        torch.cuda.init(); u0 = used()
        for name, wait in (("first_compile", 1.5), ("encode", 0.05), ("second_step", 8.5)):
            load("load_" + name)
            started = wait_pass_start(); time.sleep(wait); still = in_pass()
            t = time.perf_counter(); e.unload(); s = time.perf_counter() - t
            time.sleep(3)
            say("unload_" + name, pass_running = started, pass_running_at_unload = still, s = s, state_gone = e._state is None,
                card_left = used() - u0, alloc = torch.cuda.memory_allocated() / G,
                threads = [x.name for x in threading.enumerate() if "after-load" in x.name])
        load("load_a"); started = wait_pass_start(); time.sleep(1.5); still = in_pass()
        load("load_b_during_the_pass"); time.sleep(1)
        say("replaced_during_the_pass", pass_running = still, alloc = torch.cuda.memory_allocated() / G, card_left = used() - u0)
        wait_pass_end(); image("after_replace"); e.unload()
        load("load_last"); wait_pass_end(); image("after_unload")
    elif PART == "late":
        # an unload at many moments of the pass and right after a click: never near the old 10 s wait
        torch.cuda.init(); u0 = used()
        for i, wait in enumerate((0.0, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)):
            load(f"late_load_{i}"); started = wait_pass_start(); time.sleep(wait); still = in_pass()
            err = []
            def click():
                try: e.generate(prompt = "a boat", width = 1024, height = 1024, steps = 8, seed = 1); err.append("rendered")
                except BaseException as x: err.append(type(x).__name__)
            th = threading.Thread(target = click) if i % 2 else None
            if th: th.start(); time.sleep(0.05)
            t = time.perf_counter(); e.unload(); s = time.perf_counter() - t
            if th: th.join(120)
            time.sleep(2)
            say("late_unload", wait = wait, click = bool(th), pass_running = started, pass_running_at_unload = still, s = s, ended = err, state_gone = e._state is None, card_left = used() - u0)
        load("load_last"); wait_pass_end(); image("after_late")
    elif PART == "left":
        # what stays on the card after an unload; same steps on main and on the change
        import gc
        torch.cuda.init(); u0 = used()
        def left(name, **kw):
            time.sleep(2); a2 = used() - u0; r2 = torch.cuda.memory_reserved() / G; al = torch.cuda.memory_allocated() / G
            time.sleep(13); a15 = used() - u0
            gc.collect(); g = used() - u0; torch.cuda.empty_cache(); time.sleep(1)
            say("left_" + name, after_2s = a2, reserved_2s = r2, alloc_2s = al, after_15s = a15, after_gc = g, after_gc_empty = used() - u0, ram_avail = avail(), **kw)
        for i, name in enumerate(("plain", "after_image", "click_1s", "click_3s", "click_6s", "plain_again")):
            load("load_" + name); time.sleep(12); err = []
            if name == "after_image": image("img")
            th = None
            if name.startswith("click"):
                def click():
                    try: e.generate(prompt = "a boat", width = 1024, height = 1024, steps = 8, seed = 1); err.append("rendered")
                    except BaseException as x: err.append(type(x).__name__)
                th = threading.Thread(target = click); th.start(); time.sleep(float(name[6]))
            t = time.perf_counter(); e.unload(); s = time.perf_counter() - t
            if th: th.join(120)
            left(name, s = s, ended = err)
    elif PART == "lora":
        L = [(LORA, 1.0)]
        load("load_lora", L)
        with phase("idle") as kw:
            kw["waited"] = round(wait_pass_end(), 1)
            kw["applied"] = [list(map(str, x))[::2] for x in getattr(e._state.pipe, "_unsloth_loras", ())]
        image("lora_1", L); image("lora_1_again", L); image("lora_05", [(LORA, 0.5)]); image("no_lora"); image("lora_back", L)
        e.unload(); load("load_plain"); wait_pass_end()
        before = e.status().get("supports_lora")
        try:
            image("lora_added_later", L); said = "rendered"
        except Exception as x:
            said = f"{type(x).__name__}: {x}"[:300]
        say("lora_after_a_plain_load", supports_lora = before, supports_lora_after = e.status().get("supports_lora"), said = said)
        image("plain_after"); e.unload(); load("reload_with_lora", L); wait_pass_end(); image("lora_after_reload", L)
    e.unload()
    R["ok"] = True
except BaseException as x:
    traceback.print_exc(); R["error"] = f"{type(x).__name__}: {x}"[:400]
json.dump(R, open(OUT, "w"), indent = 1)
print("LIFE_END", R.get("ok"), R.get("error"), flush = True)
os._exit(0 if R.get("ok") else 1)
