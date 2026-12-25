"""How long Studio's own embedder of this checkout takes for a long chat's 370 passages (real LongMemEval text). usage: embed_time.py DEVICE BACKEND"""
import json, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import public_data as D
from pathlib import Path
import glob
for root in (os.environ.get("INSTALL_STUDIO_HOME"), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))), os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
    if root and glob.glob(os.path.join(root, "llama.cpp", "**", "llama-server*"), recursive=True): os.environ.setdefault("UNSLOTH_LLAMA_CPP_PATH", os.path.join(root, "llama.cpp")); break
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ["EVAL_STUDIO_HOME"]; sys.path.insert(1, os.environ["STUDIO_BACKEND"])
import core.rag.embeddings as E
q = D.load("longmemeval", "A")[0]; h = q["history"]; texts = [("user: " + h[i]["content"] + "\nassistant: " + h[i + 1]["content"])[:1800] for i in range(0, len(h) - 1, 2)]; texts = (texts * 3)[:370]
t0 = time.perf_counter(); E.encode(["warm up"] * 4); load = time.perf_counter() - t0; runs = []
for _ in range(3):
    t0 = time.perf_counter()
    for i in range(0, len(texts), 64): E.encode(texts[i:i + 64])
    runs.append(round(time.perf_counter() - t0, 2))
print("EMBED", sys.argv[1], sys.argv[2], "engine", type(getattr(E, "_backend", None)).__name__, "device", getattr(getattr(E, "_model", None), "device", "?"), "passages", len(texts), "mean chars", sum(map(len, texts)) // len(texts), "first start s", round(load, 1), "seconds", runs, flush=True); os._exit(0)
