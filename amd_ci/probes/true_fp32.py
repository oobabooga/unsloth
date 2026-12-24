"""A float32 model trains under bf16 autocast on a card with bf16. force() switches that off and proves on every call of one layer that the run is float32."""
import torch
SEEN = {}


def force(model, stamp = True):
    if stamp: model.__dict__["_unsloth_forced_float32"] = True   # what the trainer reads: no mixed precision
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def look(mod, x, o):
        k = f"autocast={torch.is_autocast_enabled(dev)} in={x[0].dtype} out={o.dtype}"
        SEEN[k] = SEEN.get(k, 0) + 1
        if k != "autocast=False in=torch.float32 out=torch.float32": raise RuntimeError("not a float32 run: " + k)
    next(q for n, q in model.named_modules() if n.endswith("layers.0.self_attn.q_proj")).register_forward_hook(look)


def check():
    if not SEEN: raise RuntimeError("the float32 check never ran")
    return dict(SEEN)


def trainer(tr):
    """The SFT path keeps its own mixed precision setting: switch it off before the model is prepared."""
    import os
    os.environ["ACCELERATE_MIXED_PRECISION"] = "no"; tr.args.bf16 = tr.args.fp16 = False
    if hasattr(tr.args, "mixed_precision"): tr.args.mixed_precision = "no"
    tr.accelerator.state._mixed_precision = "no"; tr.accelerator.native_amp = False; tr.accelerator.scaler = None
