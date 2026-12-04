"""Tensor-by-tensor byte comparison of every qwen_image_2.1_int8_convrot.safetensors found under --root. JSON to --out."""
import argparse, glob, hashlib, json, os, sys
from safetensors import safe_open
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
files = sorted({os.path.realpath(p) for p in glob.glob(os.path.join(a.root, "**", "qwen_image_2.1_int8_convrot.safetensors"), recursive=True)})
res = {"files": files, "hashes": {}}
for f in files:
    h = {}
    with safe_open(f, "pt") as s:
        for k in s.keys():
            t = s.get_tensor(k)
            h[k] = hashlib.sha256(t.contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes()).hexdigest()[:16]
    res["hashes"][f] = h
if len(files) >= 2:
    a0, b0 = res["hashes"][files[0]], res["hashes"][files[1]]
    res["same_keys"] = sorted(a0) == sorted(b0)
    res["differing"] = sorted(k for k in a0 if a0.get(k) != b0.get(k))[:200]
    res["n_differing"] = sum(1 for k in a0 if a0.get(k) != b0.get(k))
json.dump({k: v for k, v in res.items() if k != "hashes"} | {"n_tensors": {f: len(h) for f, h in res["hashes"].items()}}, open(a.out, "w"), indent=1)
