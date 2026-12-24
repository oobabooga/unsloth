"""Speed and vectors of the CPU embedder of THIS checkout. usage: embed_speed.py OUT"""
import json, os, random, statistics, sys, time
sys.path.insert(0, os.environ["STUDIO_BACKEND"])
import torch
import core.rag.embeddings as E
print("TREE", E.__file__, "torch", torch.__version__, "hip", torch.version.hip, "mkl", torch.backends.mkl.is_available(), "mkldnn", torch.backends.mkldnn.is_available(), "threads", torch.get_num_threads(), flush=True)
rng = random.Random(5); W = "harbour ferry crane pallet invoice meeting budget garden signal copper winter engine letter bridge museum valley planet number season market doctor window silver forest".split()
text = lambda n: " ".join(rng.choice(W) for _ in range(n))
SETS = {"long": [text(330) for _ in range(64)], "short": [text(12) for _ in range(256)], "paragraphs": [text(rng.randint(40, 160)) for _ in range(128)]}
res = {"runs": {}, "vectors": {}}
E.encode(["warm up"] * 4)
model = E._model; res["routed"] = sum(type(m).__name__ == "OneDnnLinear" for m in model.modules()); res["linears"] = sum(isinstance(m, torch.nn.Linear) for m in model.modules()); res["device"] = str(model.device); res["model"] = str(E._name)
print("ROUTED", res["routed"], "of", res["linears"], res["device"], res["model"], flush=True)
for name, texts in SETS.items(): E.encode(texts[:16])
for k in range(7):
    for name, texts in SETS.items():
        t0 = time.perf_counter(); v = E.encode(texts); dt = time.perf_counter() - t0
        res["runs"].setdefault(name, []).append(len(texts) / dt)
        if not k: res["vectors"][name] = [[float(x) for x in row] for row in list(v)[:32]]
for name, r in res["runs"].items(): print("SPEED", name, "median %.1f texts/s" % statistics.median(r), "min %.1f max %.1f" % (min(r), max(r)), flush=True)
json.dump(res, open(sys.argv[1], "w"))
