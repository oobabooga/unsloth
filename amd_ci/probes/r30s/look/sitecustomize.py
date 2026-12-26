"""Measures what a LoRA layer whose second matrix has no values returns. Loaded only for the two measuring servers."""
import importlib.abc, importlib.util, json, os, sys

NAME = "core.inference.diffusion_lora_files"
MODE, OUT = os.environ.get("HALF_LOOK"), os.environ.get("HALF_OUT")
CALLS, META = [], []


def dump():
    import torch

    rows = [dict(layer = n, finite_in = bool(v[0]), finite_out = bool(v[1]), largest = float(v[2]), nonzero = float(v[3])) for n, t in CALLS for v in [t.tolist()]]
    raw = {}
    if torch.cuda.is_available():
        # the bare product, after memory that held a known value
        junk = [torch.full((4096, 3072), 7.0, device = "cuda", dtype = torch.bfloat16) for _ in range(4)]
        del junk
        o = torch.nn.functional.linear(torch.ones(4096, 16, device = "cuda", dtype = torch.bfloat16), torch.empty(3072, 16, device = "meta", dtype = torch.bfloat16))
        raw = dict(device = str(o.device), share_of_sevens = float((o == 7).float().mean()) if o.device.type != "meta" else None)
    open(OUT, "w").write(json.dumps(dict(meta = META, bare_product = raw, calls = rows[:400])))


def watch(pipe, name):
    import torch

    for path, module in pipe.transformer.named_modules():
        ups = getattr(module, "lora_B", None)
        if ups is None or name not in ups or not ups[name].weight.is_meta:
            continue
        META.append(path)
        up = ups[name]; plain = up.forward

        def forward(x, plain = plain, path = path):
            y = plain(x)
            if not torch.compiler.is_compiling() and len(CALLS) < 400:
                f = y.float()
                CALLS.append((path, torch.stack([x.isfinite().all().float(), f.isfinite().all().float(), f.nan_to_num(0, 0, 0).abs().max(), (f != 0).float().mean()]).cpu()))
            return y

        up.forward = forward


def patch(m):
    if MODE == "nofix":
        m._without_half_layers = lambda source, name: None
    real = m.load_adapter

    def load_adapter(pipe, path, name, family):
        real(pipe, path, name, family); watch(pipe, name)
        import atexit, threading, time
        open(OUT, "w").write(json.dumps(dict(meta = META, calls = [])))

        def later():
            seen = -1
            while True:
                time.sleep(5)
                if len(CALLS) != seen:
                    seen = len(CALLS)
                    try: dump()
                    except Exception as e: open(OUT + ".error", "w").write(repr(e))
        threading.Thread(target = later, daemon = True).start()

    m.load_adapter = load_adapter


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target = None):
        if name != NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name); run = spec.loader.exec_module

        def exec_module(m): run(m); patch(m)
        spec.loader.exec_module = exec_module
        return spec


if MODE:
    sys.meta_path.insert(0, Finder())
