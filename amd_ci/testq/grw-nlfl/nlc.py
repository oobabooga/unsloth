# nlc.py TAG KIND PATH LENGTHS [BATCH] : one training step per row length; what compiles at a length not seen before, counted and timed
import collections, hashlib, json, os, sys, threading, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TAG, KIND, PATH = sys.argv[1:4]; LEN = [int(x) for x in sys.argv[4].split(",")]; BATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 1
DRY = os.environ.get("NLC_DRY") == "1"
EV = collections.Counter(); SEC = collections.Counter(); NAMES = collections.Counter()
def hook():
    import torch
    from triton.runtime.jit import JITFunction
    from triton.runtime.autotuner import Autotuner
    o = JITFunction._do_compile
    def dc(self, *a, **k):
        t = time.perf_counter(); r = o(self, *a, **k); d = time.perf_counter() - t
        EV["triton"] += 1; SEC["triton"] += d; EV["triton_slow"] += d > 0.3; NAMES["T:" + self.__name__] += 1; return r
    JITFunction._do_compile = dc
    b = Autotuner._bench
    def be(self, *a, **k):
        t = time.perf_counter(); r = b(self, *a, **k); EV["bench"] += 1; SEC["bench"] += time.perf_counter() - t
        NAMES["B:" + getattr(getattr(self, "fn", None), "__name__", "?")] += 1; return r
    Autotuner._bench = be
    from torch._dynamo import convert_frame as C
    i = C._compile
    def co(code, *a, **k):
        t = time.perf_counter()
        try: return i(code, *a, **k)
        finally: EV["dynamo"] += 1; SEC["dynamo"] += time.perf_counter() - t; NAMES["D:" + code.co_name] += 1
    C._compile = co
    return [f.__name__ for f in (o, b, i)]
S = collections.Counter(); ON = [False]
def where(f):
    names = []
    while f is not None: names.append((f.f_code.co_filename, f.f_code.co_name)); f = f.f_back
    for fn, n in names:  # innermost first
        for k, lab in (("triton/compiler", "triton compile"), ("triton/backends", "triton compile"), ("cudagraph_trees", "cuda graph"), ("torch/_inductor", "inductor"), ("aot_autograd", "aot"), ("_aot_autograd", "aot"), ("torch/_dynamo", "dynamo"), ("triton/runtime/autotuner", "autotune"), ("triton/runtime", "triton run")):
            if k in fn: break
        else: continue
        return lab, next((f"{os.path.basename(a)}:{b}" for a, b in names if "/unsloth" in a), "?")
    return "other", f"{os.path.basename(names[0][0])}:{names[0][1]}"
def sampler(main):
    while True:
        time.sleep(0.03)
        if ON[0]:
            f = sys._current_frames(); n = 0
            for t, fr in f.items():
                if t == threading.get_ident(): continue
                w = where(fr)
                if t == main or w[0] != "other": S[w] += 1
if DRY:
    print("HOOKS", hook()); import torch; f = torch.compile(lambda x: x + 1); f(torch.ones(3)); f(torch.ones(4)); print("EV", dict(EV), dict(NAMES)); print(where(sys._getframe())); assert EV["dynamo"] >= 2; print("DRY OK"); sys.exit(0)
import unsloth; from unsloth import FastLanguageModel as FL; import torch
import unsloth_zoo; print("\nTREE", TAG, unsloth.__version__, unsloth_zoo.__version__, unsloth.__file__, torch.__version__, flush = True); hook(); threading.Thread(target = sampler, args = (threading.main_thread().ident,), daemon = True).start()
from datasets import Dataset; from transformers import TrainerCallback; from trl import SFTConfig, SFTTrainer
BF = torch.cuda.is_bf16_supported(including_emulation = False)
if KIND.startswith("gguf"):
    import pc32
    f = [x for x in os.listdir(PATH) if x.endswith(".gguf")][0]
    m, tok = FL.from_pretrained(PATH, max_seq_length = 2048, dtype = torch.bfloat16 if BF else None, offload_layers = "auto", gguf_file = f, **(dict(gguf_packed = True) if KIND == "gguf" else dict(load_in_4bit = KIND == "gguf4")))
    T = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
else:
    m, tok = FL.from_pretrained(PATH, max_seq_length = 2048, load_in_4bit = KIND == "4bit"); T = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] + (["in_proj_qkv", "in_proj_z", "out_proj"] if any(k in str(getattr(m.config, "model_type", "")).lower() for k in ("qwen4", "qwen3_5", "lfm")) or os.environ.get("GDN") else [])
m = FL.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", target_modules = T, target_parameters = [], use_gradient_checkpointing = "unsloth", random_state = 3407)
g = torch.Generator().manual_seed(7); V = min(len(getattr(tok, "tokenizer", tok)), 31000); text = os.environ.get("TEXT") == "1"
rows = [dict(input_ids = torch.randint(1000, V, (max(4, n - 3 * j),), generator = g).tolist()) for n in LEN for j in range(BATCH)]
if text: rows = [dict(text = tok.decode(r["input_ids"])) for r in rows]
LINES = []
class Clock(TrainerCallback):
    def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.perf_counter(); self.e, self.s, self.n = EV.copy(), SEC.copy(), NAMES.copy(); S.clear(); ON[0] = True
    def on_step_end(self, *a, **k):
        torch.cuda.synchronize(); ON[0] = False; d = time.perf_counter() - self.t; n = LEN[len(LINES)]; seen = n in LEN[:len(LINES)]
        LINES.append((n, seen, d))
        print("\nSTEP", TAG, len(LINES), "len", n, "seen" if seen else "new", f"{d:.2f}s", json.dumps({k: v - self.e[k] for k, v in EV.items() if v - self.e[k]}), json.dumps({k: round(v - self.s[k], 2) for k, v in SEC.items() if v - self.s[k] > 0.01}), json.dumps({k: v for k, v in (NAMES - self.n).most_common(12)}), flush = True)
        if d > 1: print("WHERE", TAG, len(LINES), [(round(c * 0.03, 1), *w) for w, c in S.most_common(9)], flush = True)
a = SFTConfig(dataset_text_field = "text", max_length = 2048, per_device_train_batch_size = BATCH, gradient_accumulation_steps = 1, warmup_steps = 1, max_steps = len(LEN), learning_rate = 2e-5, logging_steps = 1, optim = "adamw_8bit", seed = 3407, output_dir = "o", report_to = "none", save_strategy = "no", bf16 = BF, fp16 = not BF, **({} if text else dict(dataset_kwargs = dict(skip_prepare_dataset = True))))
t = SFTTrainer(model = m, processing_class = tok, train_dataset = Dataset.from_list(rows), args = a, callbacks = [Clock()]); t._get_train_sampler = lambda *x, **k: torch.utils.data.SequentialSampler(t.train_dataset)
t.train()
try: from unsloth.models import _block_compile as B; B.BUCKET_STATS, B._CUDAGRAPH_MODE
except Exception: B = None
new = [d for n, s, d in LINES[1:] if not s]; old = [d for n, s, d in LINES if s]
print("SUM", TAG, json.dumps(dict(first = round(LINES[0][2], 1), new = [round(x, 2) for x in new], seen = [round(x, 2) for x in old], bucket = B and B.BUCKET_STATS, compiles = EV["dynamo"], gdn = {k: v for k, v in getattr(B, "_GDN_STATS", {}).items() if v}, card = torch.cuda.get_device_name(0), losses = [round(h["loss"], 3) for h in t.state.log_history if "loss" in h][-3:])), flush = True); print("DONE", TAG, flush = True); os._exit(0)
