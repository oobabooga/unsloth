"""Which MoE backend returns float32 for bf16 activations? Loads a model like arm.py (FastLanguageModel 16-bit +
LoRA with the default targets), captures layer 0's experts inputs during one forward, then replays them eagerly
through each zoo backend and reports the output dtypes.

usage: moe_dtype_probe.py MODEL_DIR OUT.json
"""
import json
import sys

import torch

torch.set_num_threads(8)
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
from unsloth_zoo.temporary_patches import moe_utils as M

model_dir, out = sys.argv[1], sys.argv[2]
model, tok = FastLanguageModel.from_pretrained(model_dir, load_in_4bit = False, max_seq_length = 512)
model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"])
res = {"backend": M.select_moe_backend()}
layers = [m for n, m in model.named_modules() if n.endswith("layers.0")]
mlp = layers[0].mlp
experts = mlp.experts
inner = experts
while hasattr(inner, "base_layer"):
    inner = inner.base_layer
res["experts_types"] = [type(experts).__name__, type(inner).__name__]
res["fp32_reference"] = bool(M._moe_fp32_reference(inner))
cap = {}


def hook(mod, a, kw, o):
    if "args" not in cap:
        cap["args"] = [x.detach().clone() if isinstance(x, torch.Tensor) else x for x in a]
        cap["kw"] = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
        cap["out"] = o.dtype if isinstance(o, torch.Tensor) else type(o).__name__


h = inner.register_forward_hook(hook, with_kwargs = True)
ids = tok("hello world " * 20, return_tensors = "pt").input_ids.cuda()
model.train()
loss = model(input_ids = ids, labels = ids).loss
h.remove()
res["captured_in"] = [str(getattr(x, "dtype", type(x).__name__)) for x in cap.get("args", [])]
res["captured_kw"] = {k: str(getattr(v, "dtype", v)) for k, v in cap.get("kw", {}).items()}
res["captured_out"] = str(cap.get("out"))
args = cap["args"]
hs, idx, w = (args + [cap["kw"].get(k) for k in ("hidden_states", "top_k_index", "top_k_weights")])[:3] if len(args) >= 3 else (
    args[0] if args else cap["kw"]["hidden_states"], cap["kw"].get("top_k_index", args[1] if len(args) > 1 else None),
    cap["kw"].get("top_k_weights", args[2] if len(args) > 2 else None))
res["router_weights_dtype"] = str(getattr(w, "dtype", None))
for name in ("forward_moe_backend", "forward_triton_grouped_gemm", "forward_native_grouped_mm", "forward_native_moe_loop"):
    fn = getattr(M, name, None)
    if fn is None:
        continue
    for wd in ("as_captured", "bf16_weights"):
        try:
            ww = w if wd == "as_captured" else w.to(hs.dtype)
            with torch.no_grad():
                o = fn(inner, hs, idx, ww)
            res[f"{name}:{wd}"] = str(o.dtype)
        except Exception as e:
            res[f"{name}:{wd}"] = f"{type(e).__name__}: {str(e)[:200]}"
json.dump(res, open(out, "w"), indent = 1)
print("MOE_DTYPE", json.dumps(res))
