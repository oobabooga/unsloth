#CELL setup
import os, sys, gc, time, json, traceback, warnings
import unsloth, torch
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer
from transformers import TrainerCallback
from datasets import Dataset
import transformers, trl, inspect; from unsloth.models import _utils
print("TREE", unsloth.__file__, sys.version.split()[0], torch.__version__, transformers.__version__, trl.__version__, torch.cuda.get_device_name(0), "repair in", hasattr(_utils, "_release_last_error_frames"))
def free(): return round(torch.cuda.mem_get_info()[0] / 2**30, 2)
def load():
    m, t = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B-unsloth-bnb-4bit", max_seq_length = 8192, load_in_4bit = True)
    return FastLanguageModel.get_peft_model(m, r = 16, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 3407,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]), t
model, tok = load()
def rows(tokens, n = 8): return Dataset.from_list([{"text": f"Item {i}." + " pear" * (tokens - 8)} for i in range(n)])
class Steps(TrainerCallback):
    def __init__(self): self.t = []
    def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.a = time.perf_counter()
    def on_step_end(self, *a, **k): torch.cuda.synchronize(); self.t.append(round(time.perf_counter() - self.a, 3))
def make(tokens, steps, cbs = (), **kw):
    return SFTTrainer(model = model, processing_class = tok, train_dataset = rows(tokens), eval_dataset = rows(tokens, 2) if kw else None, callbacks = list(cbs),
        args = SFTConfig(output_dir = "out", dataset_text_field = "text", per_device_train_batch_size = 1, gradient_accumulation_steps = 2, max_steps = steps, learning_rate = 2e-4, warmup_steps = 0,
            logging_steps = 1, seed = 3407, optim = "adamw_torch", report_to = "none", save_strategy = "no", max_length = 8192, dataset_num_proc = 1, disable_tqdm = True, **kw))
def gb(): gc.collect(); torch.cuda.empty_cache(); return round(torch.cuda.memory_allocated() / 2**30, 3)
HOOK = []
def arm(when, at, error = None):
    layer = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")][20]; seen = [0]
    def pre(m, a):
        if m.training == when:
            seen[0] += 1
            if seen[0] == at:
                HOOK.pop().remove()
                if error is not None: raise error("CUDA out of memory (test)")
                print("INTERRUPT NOW", flush = True); time.sleep(30)
    HOOK.append(layer.register_forward_pre_hook(pre))
def short(tag):
    s = Steps(); t = make(3000, 6, [s]); torch.cuda.reset_peak_memory_stats(); start = gb(); room = free(); t.train()
    print("NEXT", tag, json.dumps(dict(start_gb = start, free_gb = room, peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3), seconds = s.t, plan = plan(), losses = [round(x["loss"], 4) for x in t.state.log_history if "loss" in x])))
def last(): return {k: type(getattr(sys, k, None)).__name__ for k in ("last_type", "last_value", "last_traceback", "last_exc")}
def frames():
    n = 0; tb = getattr(sys, "last_traceback", None)
    while tb is not None: n += 1; tb = tb.tb_next
    return n
def quiet(at, error = None, times = 1):
    mlp = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")][20].mlp; had = mlp.__dict__.get("forward"); own = mlp.forward; seen = [0]
    def forward(*a, **k):
        seen[0] += 1
        if seen[0] >= at:
            if seen[0] == at + times - 1:
                if had is None: del mlp.forward
                else: mlp.forward = had
            if error is not None: raise error("CUDA out of memory (test)")
            print("INTERRUPT NOW", flush = True); time.sleep(30)
        return own(*a, **k)
    mlp.forward = forward
def plan():
    p = [m.__dict__["_unsloth_auto_skip"] for m in model.modules() if "_unsloth_auto_skip" in m.__dict__]
    return dict(planned = getattr(p[0], "planned", None), last = str(getattr(p[0], "last_forward", None)), oom = p[0].oom_seen) if p else "no plan"
def name(r):
    d = type(r).__name__
    if d == "frame": return "frame " + r.f_code.co_filename.split("site-packages/")[-1][-45:] + ":" + r.f_code.co_name
    if d == "function": return "function " + str(r.__module__) + "." + r.__qualname__
    if d == "dict": return "dict(" + ",".join(map(str, list(r)[:4])) + ")"
    return d
def look(tag):
    print("MEM", tag, gb(), "free", free(), "error kept:", type(getattr(sys, "last_value", None)).__name__, "lines", frames(), "plan", plan())
class Button(TrainerCallback):
    def on_step_begin(self, *a, **k): print("INTERRUPT NOW", flush = True)
#CELL warm
short("warm"); look("idle")
#CELL next
short("second run, no stop"); look("idle after second run, no stop")
#CELL diag
import types, collections, unsloth_zoo
IDS = collections.defaultdict(list)
def P(*a): print("HOLD", *a, flush = True)
def frlist(e): return [f"{f.f_globals.get('__name__')}:{f.f_code.co_name}:{f.f_lineno}" for f, _ in traceback.walk_tb(e.__traceback__)]
def nm(r, o):
    d = type(r).__name__
    if d == "frame": return f"frame {r.f_globals.get('__name__')}:{r.f_code.co_qualname}:{r.f_lineno} as {[k for k, v in r.f_locals.items() if v is o]}"
    if d in ("function", "method"): return f"{d} {r.__module__}.{r.__qualname__}"
    if d == "dict": return "dict(" + ",".join(str(k)[:28] for k in list(r)[:10]) + ") key " + str([str(k)[:40] for k, v in list(r.items()) if v is o][:3])
    if d in ("list", "tuple"): return f"{d} len {len(r)} of {sorted({type(x).__name__ for x in r})[:6]}"
    return d
def tree(o, depth, pad, skip, out):
    if depth == 0 or len(out) > 60: return
    for r in gc.get_referrers(o):
        if id(r) in skip or type(r).__name__ == "list_iterator" or (type(r).__name__ == "frame" and r.f_code.co_name in ("tree", "diag", "graph_tensors")): continue
        skip.add(id(r)); out.append(pad + nm(r, o)[:260]); tree(r, depth - 1, pad + "  ", skip, out)
def graph_tensors(): gc.collect(); return [o for o in gc.get_objects() if type(o) is torch.Tensor and o.grad_fn is not None]
def diag(tag):
    e = sys.last_value; fr = frlist(e); P(tag, "gb", gb(), "frames", len(fr), " ".join(fr[-34:]))
    ts = graph_tensors(); P(tag, "tensors", len(ts), dict(collections.Counter((tuple(t.shape), t.grad_fn.name()) for t in ts)))
    last = gb(); skip0 = {id(ts), id(globals())}
    for n, t in enumerate(sorted(ts, key = lambda t: -t.numel())):
        out = []; tree(t, 6, "    ", set(skip0) | {id(globals())}, out); what = (tuple(t.shape), t.grad_fn.name(), "seen as", IDS.get(id(t), [])[:12])
        try: t.detach_()
        except RuntimeError as x: P("  view", what); continue
        now = gb()
        if last - now > 0.02:
            P("FREED", round(last - now, 3), "by cutting", what)
            for l in out: P(l)
        last = now
    P(tag, "after the cuts", gb())
def spy():
    import UnslothSFTTrainer as U
    real = U._unsloth_release_traceback_locals
    def rel(error):
        for i, (f, _) in enumerate(traceback.walk_tb(error.__traceback__)):
            who = f"{i} {f.f_globals.get('__name__')}:{f.f_code.co_name}"
            for k, v in f.f_locals.items():
                for kk, x in ([(k, v)] + ([(k + "[]", y) for y in (v.values() if isinstance(v, dict) else v)] if type(v) in (dict, list, tuple) else [])):
                    if type(x) is torch.Tensor and x.grad_fn is not None: IDS[id(x)].append(who + " " + kk)
        v = x = None; real(error); gc.collect(); print("HOLD inside the release", gb(), flush = True)
    U._unsloth_release_traceback_locals = rel
import unsloth.models._block_compile as bc
P("block", bc.get_block_compile_stats(), "gpu", torch.cuda.get_device_name(0), torch.__version__, sys.version.split()[0], unsloth.__version__, unsloth_zoo.__version__)
#CELL stop forward 1
quiet(1); trainer = make(8000, 2); trainer.train()
#CELL look 1
look("stop 1"); diag("stop 1"); IDS.clear()
#CELL next 1
short("after stop 1"); P("next gb", gb())
#CELL stop forward 2
quiet(1); spy(); trainer = make(8000, 2); trainer.train()
#CELL look 2
look("stop 2"); diag("stop 2"); IDS.clear()
#CELL next 2
short("after stop 2"); P("next gb", gb())
#CELL stop forward 3
quiet(1); trainer = make(8000, 2); trainer.train()
#CELL look 3
look("stop 3"); diag("stop 3"); IDS.clear()
#CELL next 3
short("after stop 3"); P("next gb", gb())
