# crash.py DIR TAG : experts with LoRA, forward + backward with new random routes each time, until REP or a GPU error. TRACE=1 waits after every Triton launch and before it, so the error belongs to ONE kernel (or to the torch ops between two)
import json, os, sys, time; import unsloth, unsloth_zoo, torch, triton; from unsloth import FastModel as F
d, tag = sys.argv[1:3]; T = [int(v) for v in os.environ.get("TOKENS", "16384").split(",")]; REP = int(os.environ.get("REP", 25)); TRACE = os.environ.get("TRACE") == "1"; dev = "cuda"
log, last = [], ["start"]
def desc(v): return f"{str(v.dtype)[6:]}{tuple(v.shape)}@{v.data_ptr():x}+{v.numel() * v.element_size():x}/end-in-page {(-(v.data_ptr() + v.numel() * v.element_size())) % 4096}" if isinstance(v, torch.Tensor) else (v if isinstance(v, (int, float, bool, str, type(None))) else type(v).__name__)
if TRACE:
    from triton.runtime import jit as J; real = J.JITFunction.run; n = [0]
    def run(self, *a, **k):
        name = self.__name__ if hasattr(self, "__name__") else self.fn.__name__; what = f"{name} grid {k.get('grid')} " + str([desc(v) for v in a]) + str({x: desc(v) for x, v in k.items() if x not in ("grid", "warmup")})
        try: torch.cuda.synchronize()
        except Exception as ex: print("FAULT in torch ops after", last[0], "\nBEFORE", what, flush = True); os._exit(7)
        o = real(self, *a, **k); n[0] += 1
        try: torch.cuda.synchronize()
        except Exception as ex: print("FAULT IN KERNEL", what, "\nLAUNCH", n[0], "PREVIOUS", last[0], flush = True); os._exit(8)
        last[0] = what; return o
    J.JITFunction.run = run
four = "quantization_config" in json.load(open(d + "/config.json"))
m, tok = F.from_pretrained(d, max_seq_length = 4096, load_in_4bit = four, dtype = torch.bfloat16)
if os.environ.get("LORA", "1") == "1":
    m = F.get_peft_model(m, r = 16, lora_alpha = 16, target_modules = ["gate_up_proj", "down_proj"], use_gradient_checkpointing = False, random_state = 3407)
F.for_training(m); W = [(n, x) for n, x in m.named_modules() if n.endswith(".experts")]; top = W[-1][1]; x = top
while hasattr(x, "base_layer"): x = x.base_layer
hid = m.config.get_text_config().hidden_size; ne = getattr(x, "num_experts", None) or x.config.num_experts; K = m.config.get_text_config().num_experts_per_tok
cg = torch.Generator().manual_seed(int(os.environ.get("SEED", 1))); i = 0
try:
    for t in T:
        for r in range(REP):
            if os.environ.get("EMPTY") == "1" and i: torch.cuda.empty_cache()
            h = torch.randn(t, hid, generator = cg).to(dev, torch.bfloat16).requires_grad_(True); sc = (torch.randn(t, ne, generator = cg) + torch.randn(ne, generator = cg)).to(dev); w, ix = torch.softmax(sc, -1).topk(K, -1)
            with torch.autocast(dev, dtype = torch.bfloat16): o = top(h, ix, (w / w.sum(-1, keepdim = True)).to(torch.bfloat16))
            o = o[0] if isinstance(o, tuple) else o
            if os.environ.get("BACK", "1") == "1": o.backward(torch.ones_like(o))
            (None if os.environ.get("EMPTY") == "1" else torch.cuda.synchronize()); i += 1; del o, h
        torch.cuda.synchronize(); print("OKAY", tag, t, "x", REP, "reserved", torch.cuda.memory_reserved() >> 20, flush = True)
except Exception as ex:
    import traceback; print("DIED", tag, "tokens", t, "round", r, type(ex).__name__, str(ex)[:90].replace("\n", " "), "| " + " < ".join(f"{os.path.basename(q.filename)}:{q.lineno}" for q in reversed(traceback.extract_tb(ex.__traceback__)[-4:])), flush = True); os._exit(9)
print("DONE", tag, flush = True); os._exit(0)
