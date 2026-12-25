"""Prototype: PEFT's LoRA layers in a one-token step go through fast_linear_forward (Radeon's one-launch kernels). FASTGEN=1; FASTGRAPH=1 also lets the generic decode graphs run on ROCm."""
import collections, functools, os, torch
STATS = collections.Counter(); EV = []; TIME = os.environ.get("LINTIME") == "1"; FAST = os.environ.get("FASTGEN") == "1"
def linear_ms():
    """ms inside LoRA layers since the last call, on the card's clock; call after a sync."""
    t = sum(a.elapsed_time(b) for a, b in EV); n = len(EV); EV.clear(); return round(t, 1), n
def install():
    from unsloth.kernels import utils as U
    from peft.tuners.lora import layer as L
    from peft.tuners.lora import bnb as B
    def wrap(cls):
        old = cls.forward
        @functools.wraps(old)
        def forward(self, x, *a, **k):
            if TIME and type(x) is torch.Tensor and x.is_cuda and x.dim() == 3 and x.shape[1] == 1 and not torch.is_grad_enabled() and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing():
                e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True); e[0].record(); y = inner(self, x, *a, **k); e[1].record(); EV.append(e); return y
            return inner(self, x, *a, **k)
        def inner(self, x, *a, **k):
            if FAST and not a and not k and type(x) is torch.Tensor and x.dim() == 3 and x.shape[1] == 1 and x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling() and not self.merged and not self.disable_adapters and len(self.active_adapters) == 1:
                base = self.base_layer; w = base._parameters.get("weight"); q = getattr(w, "quant_state", None)
                if (getattr(type(base), "_unsloth_gguf_packed_linear", False) or q is not None or (w is not None and x.dtype is w.dtype)) and x.dtype in (torch.bfloat16, torch.float16):
                    STATS[type(self).__name__] += 1
                    return U.fast_linear_forward(self, x)
            STATS["old " + type(self).__name__ + (" 1" if x.dim() == 3 and x.shape[1] == 1 else " n")] += 1
            return old(self, x, *a, **k)
        cls.forward = forward
    wrap(L.Linear); wrap(B.Linear4bit)
    from unsloth_zoo.temporary_patches import utils as Z
    def eager(args, kwargs):   # a compiled region would hide the layers: one-token steps run its plain code
        x = next((v for v in (*args[1:], *kwargs.values()) if type(v) is torch.Tensor and v.is_floating_point()), None)
        ok = x is not None and x.is_cuda and not torch.is_grad_enabled() and (x.dim() == 2 or (x.dim() == 3 and x.shape[1] == 1)); STATS["region eager" if ok else "region compiled"] += 1
        return ok
    if hasattr(Z, "EAGER_FORWARD_HOOK"): Z.EAGER_FORWARD_HOOK[0] = eager
    if os.environ.get("FASTGRAPH") == "1":
        from unsloth.models import _generic_decode_graphs as G
        G._Cuda.available = staticmethod(lambda: torch.cuda.is_available())
        os.environ.setdefault("UNSLOTH_DECODE_GENERIC_CUDA_GRAPHS", "1")
