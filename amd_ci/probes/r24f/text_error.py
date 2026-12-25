"""text_error.py MODEL OUT.json: real text encoder states of 4 prompts through the denoiser's first text layers: rotated INT8 as Studio builds it, INT8 weights with the input unrounded, against 16 bits."""
import json, os, struct, sys, time, gc
import torch, requests
from huggingface_hub import hf_hub_url
sys.path.insert(0, os.getcwd())
P = ["a red fox walking through a birch forest in autumn", "a market street in the rain with yellow umbrellas, evening light, reflections on the wet stones",
     'a wooden shop sign that reads "FRESH BREAD DAILY" above the door of a small bakery', "a minimalist watercolour of mountains at dawn, pastel colours"]
KLEIN = "unsloth/FLUX.2-klein-4B"
M = {"klein4b": (KLEIN, "Flux2KleinPipeline", torch.float32), "klein9b": ("unsloth/FLUX.2-klein-9B", "Flux2KleinPipeline", torch.float32), "flux2dev": ("unsloth/FLUX.2-dev", "Flux2Pipeline", torch.bfloat16),
     "zimage": ("unsloth/Z-Image-Turbo", "ZImagePipeline", torch.bfloat16), "krea2": ("unsloth/Krea-2-Turbo", "Krea2Pipeline", torch.bfloat16), "flux1": ("unsloth/FLUX.1-schnell", "FluxPipeline", torch.bfloat16)}
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def fetch(repo, want):
    """The transformer tensors whose name ``want`` accepts, by HTTP range."""
    S = requests.Session()
    def get(f, a=None, b=None):
        for k in range(5):
            try: q = S.get(hf_hub_url(repo, "transformer/" + f), headers={"Range": f"bytes={a}-{b}"} if b is not None else {}, timeout=60); q.raise_for_status(); return q.content
            except Exception:  # noqa: BLE001
                if k == 4: raise
                time.sleep(5)
    try: files = sorted({v for k, v in json.loads(get("diffusion_pytorch_model.safetensors.index.json"))["weight_map"].items() if want(k)})
    except Exception: files = ["diffusion_pytorch_model.safetensors"]  # noqa: BLE001
    out = {}
    for f in files:
        n = struct.unpack("<Q", get(f, 0, 7))[0]; head = json.loads(get(f, 8, 7 + n))
        for k, e in head.items():
            if k != "__metadata__" and want(k): a, b = e["data_offsets"]; out[k] = torch.frombuffer(bytearray(get(f, 8 + n + a, 7 + n + b)), dtype=DT[e["dtype"]]).reshape(e["shape"]).clone()
    return out


def rel(y, ref):
    y, ref = y.double().flatten(0, -2), ref.double().flatten(0, -2); c = ref - ref.mean(0, keepdim=True)
    return {"raw": round(float((y - ref).norm() / ref.norm()), 5), "between_tokens": round(float(((y - y.mean(0, keepdim=True)) - c).norm() / c.norm()), 5)}


@torch.no_grad()
def main(name, out):
    import diffusers
    from core.inference.diffusion_native_quant import native_linear_class
    repo, cls, dt = M[name]; dev = "cuda" if torch.cuda.is_available() else "cpu"; t = time.time(); Cls = getattr(diffusers, cls); C = native_linear_class(); r = {"model": name, "repo": repo}
    pipe = Cls.from_pretrained(repo, transformer=None, vae=None, torch_dtype=dt).to(dev); r["load_s"] = round(time.time() - t)
    xs = []
    for p in P:
        e = pipe.encode_prompt(prompt=p, prompt_2=p, device=dev) if name == "flux1" else pipe.encode_prompt(p, device=dev, **({"do_classifier_free_guidance": False} if name == "zimage" else {}))
        e = e[1] if name == "flux1" and e[0].ndim == 2 else e[0]; e = e[0] if isinstance(e, (list, tuple)) else e; xs.append((e if e.ndim > 2 else e[None]).to(torch.bfloat16))
    del pipe; gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
    r["input"] = [list(x.shape) for x in xs]; q = xs[0].float().abs().amax(tuple(range(xs[0].ndim - 1))).sort(descending=True).values; r["channels_max_top5_median"] = [round(float(v), 2) for v in q[:5]] + [round(float(q.median()), 3)]
    cfg = Cls and getattr(diffusers, {"klein4b": "Flux2Transformer2DModel", "klein9b": "Flux2Transformer2DModel", "flux2dev": "Flux2Transformer2DModel", "zimage": "ZImageTransformer2DModel", "krea2": "Krea2Transformer2DModel", "flux1": "FluxTransformer2DModel"}[name])
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=False): model = cfg.from_config(cfg.load_config(repo, subfolder="transformer"))
    parts = {"zimage": ("cap_embedder",), "krea2": ("text_fusion", "txt_in")}.get(name, ("context_embedder",)); sd = fetch(repo, lambda k: k.startswith(tuple(p + "." for p in parts)))
    blocks = torch.nn.ModuleDict({p: getattr(model, p) for p in parts}); blocks.load_state_dict(sd, strict=True, assign=True); blocks = blocks.to(dev, torch.bfloat16).eval()
    f32 = __import__("copy").deepcopy(blocks).float()
    def run(b, x):
        for p in parts: x = b[p](x)
        return x
    def quant(b, act):
        b = __import__("copy").deepcopy(b); n = 0
        for k, m in list(b.named_modules()):
            if isinstance(m, torch.nn.Linear) and min(m.in_features, m.out_features) >= 512:
                new = C(m, "int8", act_int8=act, rot_group=256 if act else 0); par, _, leaf = k.rpartition("."); par = b.get_submodule(par); (par.__setitem__(int(leaf), new) if leaf.isdigit() else setattr(par, leaf, new)); n += 1
        return b, n
    arms = {"16bit": (blocks, 0), "int8": quant(blocks, True), "int8_input_unrounded": quant(blocks, False)}; r["int8_layers"] = arms["int8"][1]; r["err"] = {}
    for a, (b, _) in arms.items():
        e = [rel(run(b, x), run(f32, x.float())) for x in xs]; r["err"][a] = {k: round(sum(v[k] for v in e) / len(e), 5) for k in e[0]}
        if dev == "cuda":
            s = []
            for _ in range(12): torch.cuda.synchronize(); t0 = time.perf_counter(); run(b, xs[0]); torch.cuda.synchronize(); s.append(time.perf_counter() - t0)
            r["err"][a]["ms"] = round(sorted(s)[6] * 1000, 3)
    r["min"] = round((time.time() - t) / 60, 1); json.dump(r, open(out, "w"), indent=1); print("ERR", json.dumps(r), flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
