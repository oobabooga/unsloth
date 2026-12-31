"""Published step number layers of Wan2.2 TI2V 5B as FP32 files a/b/c.weight and .bias (range requests, about 270 MB)."""
import json, os, pathlib, struct, sys, urllib.request
from array import array
R = os.environ.get("HF_ENDPOINT", "https://huggingface.co") + "/Wan-AI/Wan2.2-TI2V-5B-Diffusers/resolve/main/transformer/"; O = pathlib.Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True)
def part(u, a, b): return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=300).read()
index = json.load(urllib.request.urlopen(R + "diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
for k, n in (("time_embedder.linear_1", "a"), ("time_embedder.linear_2", "b"), ("time_proj", "c")):
    for s in ("weight", "bias"):
        name = f"condition_embedder.{k}.{s}"; u = R + index[name]; size = struct.unpack("<Q", part(u, 0, 7))[0]; m = json.loads(part(u, 8, 7 + size))[name]
        assert m["dtype"] == "F32", m; a, b = m["data_offsets"]; (O / f"{n}.{s}").write_bytes(part(u, 8 + size + a, 8 + size + b - 1)); print(name, m["shape"])
