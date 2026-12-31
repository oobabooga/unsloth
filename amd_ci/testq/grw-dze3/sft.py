# first.py, no counters inside compiled code: the first version's own counter made Dynamo recompile in every step (with SPY=1 it also splits step 1) MODEL TAG [offload] : seconds of the first LoRA training steps with SFTTrainer, and how many graphs were compiled
import os, sys, json, time; import unsloth; from unsloth import FastModel as F; import torch
SPY = os.environ.get("SPY") == "1"
if SPY:
    import spy2
    import triton.runtime.jit as tj; from unsloth.kernels import cuda_runtime as cr
    spy2.wrap(tj.JITFunction, "_do_compile", "triton jit", lambda a, k: str(getattr(a[0], "__name__", a[0]))[:60])
    spy2.wrap(cr, "_build", "nvrtc._build", lambda a, k: len(a[0])); spy2.wrap(cr, "_compile", "nvrtc._compile", lambda a, k: len(a[0]))
    import torch._dynamo.convert_frame as cf
    _was = cf.compile_frame; N = [0]
    def _frame(code, *a, **k):
        t0 = time.perf_counter(); N[0] += 1; n = N[0]; g = torch.is_grad_enabled(); lo = k.get("locals") or (a[1] if len(a) > 1 else {}); o = lo.get("self"); who = f"{type(o).__name__} {getattr(o, 'layer_idx', '')} {getattr(o, 'layer_type', '')}"
        try: return _was(code, *a, **k)
        finally: print(f"FRAME {n} {spy2.PH[0]} {code.co_qualname} {code.co_filename.split('/')[-1]}:{code.co_firstlineno} grad {g} | {who} | {time.perf_counter() - t0:.2f} s", flush = True)
    cf.compile_frame = _frame
import compile_names
from datasets import Dataset; from trl import SFTConfig, SFTTrainer
name, tag = sys.argv[1:3]; card = torch.cuda.is_available(); sync = torch.cuda.synchronize if card else (lambda: None); L, STEPS = int(os.environ.get("LEN", 512)), int(os.environ.get("STEPS", 8))
m, tok = F.from_pretrained(name, max_seq_length = L, **{"4bit": dict(load_in_4bit = True), "16bit": dict(load_in_4bit = False), "fp8": dict(load_in_4bit = False, load_in_fp8 = True), "mx": dict(load_in_4bit = False), "gguf": dict(gguf_file = "m.gguf", gguf_packed = True)}[os.environ.get("LOAD", "4bit")], **(dict(offload_layers = 8) if "offload" in sys.argv else {}))
tok = getattr(tok, "tokenizer", tok)
t0 = dict(r = 16, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 3407)
m = F.get_peft_model(m, **t0, **(dict(target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]) if "attn" in sys.argv else dict(finetune_vision_layers = False)))
g = torch.Generator().manual_seed(3); vocab = min(len(tok), 200000); SHORT = [0, 1, 3, 3, 1, 8, 5, 2]; rows = [dict(input_ids = torch.randint(10, vocab, (L - SHORT[i % 8] - (i % 2 if j else 0) * 0,), generator = g).tolist()) for i in range(STEPS) for j in range(2)]
a = SFTConfig(output_dir = "o", per_device_train_batch_size = 2, max_steps = STEPS, learning_rate = 1e-4, logging_steps = 1, report_to = "none", save_strategy = "no", dataset_kwargs = dict(skip_prepare_dataset = True), max_length = L, seed = 3407, remove_unused_columns = False)
t = SFTTrainer(model = m, processing_class = tok, train_dataset = Dataset.from_list(rows), args = a); step, S = t.training_step, []
def timed(*x, **k):
    if card: torch.cuda.reset_peak_memory_stats() if len(S) == STEPS // 2 else None
    if SPY: spy2.PH[0] = f"step{len(S) + 1}"
    print('NM S step', len(S) + 1, {k_: tuple(v_.shape) for k_, v_ in x[1].items() if hasattr(v_, 'shape')}, flush = True); sync(); s = time.perf_counter(); r = step(*x, **k); sync(); S.append(round(time.perf_counter() - s, 3))
    if SPY: spy2.PH[0] = "between"
    return r
if SPY: spy2.PH[0] = "train_setup"
import traceback, unsloth_zoo.temporary_patches.deepseek_v41 as P_
from unsloth.models.deepseek_v41 import modeling as D_
w_ = P_._warm_triton_moe_configs
def exp_(l):
    e = getattr(l.mlp, "experts", None)
    while hasattr(e, "base_layer"): e = e.base_layer
    return e
def warm_(l, h):
    e = exp_(l); b = "_unsloth_moe_configs" in vars(e); w_(l, h); print("DBG warm", getattr(l, "layer_idx", "?"), type(e).__name__, type(e).__module__, getattr(type(e), "_unsloth_already_patched", None), b, "_unsloth_moe_configs" in vars(e), getattr(h, "dtype", None), torch.compiler.is_compiling(), flush = True)
P_._warm_triton_moe_configs = warm_
if hasattr(P_, "_set_triton_moe_configs"):
    s_ = P_._set_triton_moe_configs
    def set_(*x):
        try: s_(*x)
        except BaseException: print("DBG set failed", traceback.format_exc()[-900:], flush = True); raise
    P_._set_triton_moe_configs = set_
LL_ = [x for x in m.modules() if type(x).__name__.endswith("DecoderLayer")]
print("DBG layers", [(type(x).__module__, x.gradient_checkpointing, type(x).__call__.__qualname__, "forward" in vars(x), type(getattr(x, "_gradient_checkpointing_func", None)).__name__) for x in LL_][:6], flush = True)
def pre_(i):
    def f(mod, args):
        e = exp_(LL_[i])
        if len(S) == 0 and "_unsloth_moe_configs" not in vars(e): print("DBG layer without configs", i, "".join(traceback.format_stack()[-14:-1]), flush = True)
    return f
for i_, x_ in enumerate(LL_): x_.self_attn.register_forward_pre_hook(pre_(i_)) if False else None; x_.register_forward_pre_hook(pre_(i_))
t.training_step = timed; T0 = time.perf_counter(); t.train(); print("TRAIN", round(time.perf_counter() - T0, 2)); 
if SPY:
    for p in ("step1", "step2", "between", "train_setup"): spy2.show(p)
    from torch._dynamo.utils import compile_times; print("DYNAMO", compile_times(repr = "str", aggregate = True), flush = True)
from unsloth_zoo.temporary_patches.moe_gc_keep_base import KEEP_BASE_STATS as KB, keep_base_budget_bytes as kbb
L_ = [x for x in m.modules() if type(x).__name__.endswith("DecoderLayer")]
out_ = [i for i, x in enumerate(L_) if any(getattr(y, "_unsloth_block_outside", False) for y in x.modules())]; gc_ = [i for i, x in enumerate(L_) if getattr(x, "gradient_checkpointing", False)]
dev_ = [str(next((p.device for n, p in x.named_parameters() if n.endswith("gate_up_proj")), None))[:4] for x in L_]
print("KEEP", json.dumps(dict(tag = tag, kinds = sorted({type(getattr(getattr(x, "_gradient_checkpointing_func", None), "_unsloth_block_swap", None)).__name__ for x in L_}), stats = dict(KB), outside = out_, checkpointed = gc_, cuda_layers = [i for i, d in enumerate(dev_) if d == "cuda"], budget_mib = kbb(torch.device("cuda", 0)) >> 20 if card else 0)), flush = True)
C = torch._dynamo.utils.counters
print("FIRST", json.dumps(dict(tag = tag, model = name.split("/")[-1], first = S[0], second = S[1], rest = S[2:], graphs = C["stats"].get("unique_graphs"), frames = C["frames"].get("ok"), loss = [round(h["loss"], 5) for h in t.state.log_history if "loss" in h], norm = [round(float(h["grad_norm"]), 4) for h in t.state.log_history if "grad_norm" in h], peak = torch.cuda.max_memory_allocated() >> 20 if card else 0, torch = torch.__version__, card = torch.cuda.get_device_name() if card else "cpu")), flush = True); os._exit(0)
