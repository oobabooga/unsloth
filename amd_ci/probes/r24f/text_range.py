"""text_range.py MODEL OUT.json: number range and float16 error of FLUX.2 klein 4B's context_embedder on the real text encoder states of the 24 prompts of arm.py."""
import ast, json, os, struct, sys, time
from pathlib import Path
import torch, requests
from huggingface_hub import hf_hub_url
H = Path(__file__).resolve().parent; sys.path[:0] = [os.getcwd(), str(H)]
from text_error import KLEIN, fetch, rel
P = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse((H / "arm.py").read_text())) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPTS")
LIM = 65504.0


def hosted():
    """The published INT8 layer, unpacked by the change itself, for a float16 card."""
    from core.inference.diffusion_int8_text_input import _unpacked_weight
    from core.inference.diffusion_native_quant import native_linear_class
    url = hf_hub_url("unsloth/FLUX.2-klein-4B-FP8", "FLUX.2-klein-4B-INT8-ConvRot.safetensors"); get = lambda a, b: requests.get(url, headers = {"Range": f"bytes={a}-{b}"}, timeout = 120).content
    n = struct.unpack("<Q", get(0, 7))[0]; head = json.loads(get(8, 7 + n)); t = {}
    for k, e in head.items():
        if k.startswith("context_embedder."): a, b = e["data_offsets"]; t[k.rsplit("._weight_", 1)[-1]] = torch.frombuffer(bytearray(get(8 + n + a, 7 + n + b)), dtype = {"I8": torch.int8, "F32": torch.float32, "BF16": torch.bfloat16}[e["dtype"]]).reshape(e["shape"]).clone()
    lin = torch.nn.Linear(t["qdata"].shape[1], t["qdata"].shape[0], bias = False, device = "meta", dtype = torch.float16)
    return _unpacked_weight(native_linear_class()(lin, "int8", act_int8 = True, rot_group = 256, codes = t["qdata"], scale = t["scale"].float()))


@torch.no_grad()
def main(out):
    import diffusers
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t = time.time()
    pipe = diffusers.Flux2KleinPipeline.from_pretrained(KLEIN, transformer = None, vae = None, torch_dtype = torch.float32).to(dev); X = [pipe.encode_prompt(p, device = dev)[0] for p in P]; del pipe
    W = {"released": fetch(KLEIN, lambda k: k == "context_embedder.weight")["context_embedder.weight"], "hosted_unpacked": hosted()}; r = {"model": "klein4b-range", "prompts": len(X), "input": list(X[0].shape), "limit": LIM, "weights": {}}
    r["max_abs_input_fp32"] = max(float(x.abs().max()) for x in X); r["input_not_finite_in_fp16"] = sum(int((~x.half().isfinite()).sum()) for x in X)
    for name, w in W.items():
        w = w.to(dev); w32, w16 = w.float(), w.half(); q = dict(weight_dtype = str(w.dtype), max_abs_weight = float(w32.abs().max()), max_abs_output = 0.0, max_partial_sum = 0.0, bound = 0.0, fp16_not_finite = 0); e16, eb = [], []
        for x in X:
            x16 = x.half(); a = x16.float().reshape(-1, x.shape[-1]); y = a @ w32.t(); q["max_abs_output"] = max(q["max_abs_output"], float(y.abs().max())); q["bound"] = max(q["bound"], float((a.abs() @ w32.abs().t()).max()))
            for part in a.split(8):
                for rows in w32.split(512): q["max_partial_sum"] = max(q["max_partial_sum"], float((part[:, None] * rows[None]).cumsum(-1).abs().max()))
            y16 = torch.nn.functional.linear(x16, w16); q["fp16_not_finite"] += int((~y16.isfinite()).sum()); ref = torch.nn.functional.linear(x.float(), w32); e16.append(rel(y16, ref)); eb.append(rel(torch.nn.functional.linear(x.bfloat16(), w.bfloat16()), ref))
        q["share_of_limit"] = {k: round(q[k] / LIM, 5) for k in ("max_abs_output", "max_partial_sum", "bound")}
        for k, e in (("fp16_against_fp32", e16), ("bf16_against_fp32", eb)): q[k] = {m: {"mean": round(sum(v[m] for v in e) / len(e), 6), "worst": max(v[m] for v in e)} for m in ("raw", "between_tokens")}
        r["weights"][name] = q
    r["min"] = round((time.time() - t) / 60, 1); json.dump(r, open(out, "w"), indent = 1); print("ERR", json.dumps(r), flush = True)


if __name__ == "__main__": main(sys.argv[2])
