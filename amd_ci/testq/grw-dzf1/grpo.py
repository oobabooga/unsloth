# grpo.py DIR TAG OFFLOADED(number, 0 or auto) LORA(all or attn) [steps=6] [profile] : seconds of every part of a GRPO step (4 answers of 256 tokens, prompt of about 200), counted from outside the trainer: no callback, no model hook
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import spy; spy.start()
import functools, json, os, re, statistics, sys, time, resource
d, tag, n, lora, prof = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], "profile" in sys.argv; steps = int(next((x[6:] for x in sys.argv if x.startswith("steps=")), 6)); NEW = int(os.environ.get("NEW", 256)); ROWS = int(os.environ.get("ROWS", 4)); PROMPT = int(os.environ.get("PROMPT", 200))
if prof: os.environ.setdefault("DISABLE_CUPTI_LAZY_REINIT", "1"); os.environ.setdefault("TEARDOWN_CUPTI", "0")   # tracing beside CUDA graphs
import unsloth, unsloth_zoo; from unsloth import FastModel as F, FastLanguageModel as FL; import torch; import transformers, trl
import pc32, compile_names
from datasets import Dataset; from trl import GRPOConfig, GRPOTrainer
card = torch.cuda.is_available(); sync = torch.cuda.synchronize if card else (lambda: None); GiB = 2**30
kw = {} if n == "0" else dict(offload_layers = "auto" if n == "auto" else int(n))
m, tok = F.from_pretrained(d, max_seq_length = 1024, **{"4bit": dict(load_in_4bit = True), "16bit": dict(load_in_4bit = False), "fp8": dict(load_in_4bit = False, load_in_fp8 = True), "mx": dict(load_in_4bit = False), "gguf": dict(gguf_file = "m.gguf", gguf_packed = True)}[os.environ.get("LOAD", "4bit")], dtype = torch.bfloat16, **kw)
mt = m.config.model_type; names = ["q_proj", "k_proj", "v_proj", "o_proj"] + (["in_proj_qkv", "in_proj_z", "out_proj"] if "qwen" in mt else [])
if lora == "all": m = F.get_peft_model(m, finetune_vision_layers = False, finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True, r = 8, lora_alpha = 16, lora_dropout = 0, bias = "none", use_gradient_checkpointing = "unsloth", random_state = 3407)
else: m = F.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", target_modules = names, use_gradient_checkpointing = "unsloth", random_state = 3407)
from unsloth.models import _decode_promote as dp, _generic_decode_graphs as gg, _decode_graphs as dg, rl as RL
sw = dp._live_swap(m); trainable = [(k, p) for k, p in m.named_parameters() if p.requires_grad]
print("SETUP", json.dumps(dict(tag = tag, lora = lora, model = mt, swapped = 0 if sw is None else len(sw.indices), trainable_million = round(sum(p.numel() for _, p in trainable) / 1e6, 1), experts_lora = any("expert" in k and "shared" not in k for k, _ in trainable), after_load_mib = round(torch.cuda.memory_allocated() / 2**20) if card else 0, card = os.popen("nvidia-smi --query-gpu=name,pcie.link.gen.max,pcie.link.width.current,clocks.max.sm,power.limit --format=csv,noheader 2>/dev/null").read().strip(), versions = [torch.__version__, transformers.__version__, trl.__version__], core = unsloth.__file__, zoo = unsloth_zoo.__file__)), flush = True)
E, STEP = [], [0]   # (step, name, start, end)
def timed(owner, name, label = None, static = False):
    f = getattr(owner, name, None)
    if f is None: print("NO", name, flush = True); return
    if getattr(f, "_grw", False): return
    label = label or name.strip("_")
    @functools.wraps(f)
    def g(*a, **k):
        sync(); s = time.perf_counter()
        try: return f(*a, **k)
        finally: sync(); E.append((STEP[0], label, s, time.perf_counter()))
    g._grw = True; setattr(owner, name, staticmethod(g) if static else g)
import unsloth.models.loader as LD
for o in {FL, F, LD.FastLanguageModel}: timed(o, "for_inference", static = True); timed(o, "for_training", static = True)
timed(dp, "_promote"); timed(dp, "demote_for_training"); timed(RL, "_park_optimizer_to_host", "park"); timed(RL, "_restore_optimizer_from_host", "restore"); timed(dg, "release_for_training", "release")
from transformers.generation.utils import GenerationMixin as G, StoppingCriteriaList as SC
timed(G, "_prefill", "prompt_pass"); timed(G, "_sample", "sample")
TOK, W = [], {}; call = SC.__call__; P0, P1 = min(100, NEW // 2), min(100, NEW // 2) + min(16, NEW // 4)   # tokens traced
def stop(self, ids, scores, **k):
    W['ids'] = ids
    TOK.append(time.perf_counter()); W["n"] = W.get("n", 0) + 1
    if W.get("on"):
        if W["n"] == P0: start("decode")
        if W["n"] == P1: finish("decode", P1 - P0)
    return call(self, ids, scores, **k)
SC.__call__ = stop
def start(name): sync(); W["p"] = torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CUDA]); W["p"].start(); W["t"] = time.perf_counter()
def finish(name, per): sync(); w = time.perf_counter() - W["t"]; W["p"].stop(); W.setdefault("done", []).append((name, per, w, W.pop("p")))
from unsloth_zoo import offloaded_experts as oe; X = []; close = oe.OffloadedExperts.close
def closing(self):
    if self.layers: X.append(dict(step = STEP[0], layers = len(self.layers), free_mib = round(torch.cuda.mem_get_info()[0] / 2**20), lent = len(getattr(self, "lent", ())), **self.report()))
    return close(self)
oe.OffloadedExperts.close = closing
g = torch.Generator().manual_seed(7); text = lambda k: " ".join(f"x{int(i)}" for i in torch.randint(10, min(len(tok), 200000), (k,), generator = g))
data = Dataset.from_list([dict(prompt = [dict(role = "user", content = text(PROMPT))]) for _ in range(64)]); LEN = []
def reward(completions, completion_ids, **k): LEN.append([len(x) for x in completion_ids]); return [float(sum(x) % 7) for x in completion_ids]
args = GRPOConfig(output_dir = os.path.join(d, "..", "o"), max_steps = steps + (1 if prof else 0), per_device_train_batch_size = ROWS, num_generations = ROWS, gradient_accumulation_steps = 1, max_completion_length = NEW, temperature = 1.0, learning_rate = 5e-6, weight_decay = 0.1, warmup_steps = 2, max_grad_norm = 0.1, optim = "adamw_8bit" if card else "adamw_torch", logging_steps = 1, save_strategy = "no", report_to = "none", seed = 3407, use_vllm = False)
t = GRPOTrainer(model = m, processing_class = tok, args = args, train_dataset = data, reward_funcs = [reward])
tr = t.training_step; marks, peaks = [], []
def report(s):   # printed when the next step begins: a crash later loses nothing
    q = {}
    for st, k, a, b in E:
        if st == s: x = q.setdefault(k, [0, 0.0]); x[0] += 1; x[1] += b - a
    ms = W["tokens"][s - 1]; l = sorted(ms[8:]) or [0]
    print("\nPARTS", json.dumps(dict(tag = tag, step = s, whole = round(marks[s] - marks[s - 1], 3), ms_per_token = dict(median = l[len(l) // 2], mean = round(sum(l) / len(l), 2), low = l[len(l) // 10], high = l[len(l) * 9 // 10], first8 = ms[:8]), peak = [round(x / 2**20) for x in peaks[s]] if peaks else [], **{k: [c, round(x, 3)] for k, (c, x) in q.items()})), flush = True)
def training_step(*a, **k):
    sync(); marks.append(time.perf_counter())
    if card: peaks.append([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]); torch.cuda.reset_peak_memory_stats()
    spy.show(spy.PHASE[0]); spy.PHASE[0] = f'step {STEP[0] + 1}'
    if False: pass   # the timed steps run alone
    if STEP[0]: report(STEP[0])
    print('NM S step', STEP[0] + 1, flush = True)
    STEP[0] += 1; W["n"] = 0; W["on"] = prof and STEP[0] == steps + 1; x = len(TOK); out = tr(*a, **k); sync(); E.append((STEP[0], "training_step", marks[-1], time.perf_counter()))
    TT = TOK[x:]; W.setdefault("tokens", []).append([round((b - a_) * 1e3, 2) for a_, b in zip(TT, TT[1:])]); W.setdefault('seen', []).append(__import__('hashlib').sha1(W['ids'].cpu().numpy().tobytes()).hexdigest()[:12]); return out
t.training_step = training_step
for name in ("_prepare_inputs", "_generate_single_turn", "_calculate_rewards", "_get_per_token_logps_and_entropies", "compute_loss"): timed(t, name)
bw = t.accelerator.backward
def backward(*a, **k):
    sync(); s = time.perf_counter(); out = bw(*a, **k); sync(); E.append((STEP[0], "backward", s, time.perf_counter()))
    if W.get("on"): finish("train", 1)
    return out
t.accelerator.backward = backward; cl = t.compute_loss
def compute_loss(*a, **k):
    if W.get("on"):
        if card: W["before_train"] = torch.cuda.max_memory_allocated(); torch.cuda.reset_peak_memory_stats()
        start("train")
    return cl(*a, **k)
t.compute_loss = compute_loss
at = time.perf_counter(); t.train(); sync(); marks.append(time.perf_counter())
if card: peaks.append([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()])
CC = torch._dynamo.utils.counters; print('COMPILED', json.dumps({a: {str(k)[:60]: v for k, v in list(CC[a].items())[:8]} for a in ('stats', 'frames', 'inductor', 'aot_autograd') if a in CC}), json.dumps({k: round(sum(v), 1) for k, v in __import__('torch._dynamo.utils', fromlist = ['x']).compilation_time_metrics.items() if sum(v) > 0.5}), flush = True)
sys.stdout.flush(); print("ALL", json.dumps(dict(tag = tag, train_s = round(marks[-1] - at, 1), step_s = [round(b - a, 2) for a, b in zip(marks, marks[1:])], peak_mib = [[round(x / 2**20) for x in p] for p in peaks[1:]], rss_gib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), lengths = LEN, parks = getattr(t, "_unsloth_park_count", 0))), flush = True)
if not prof: report(steps)
print("EXPERTS", json.dumps(X, default = str), flush = True)
st = [gg.stats(x) for x in m.modules() if getattr(x, "__dict__", {}).get(gg._ATTR) is not None]; print("GRAPHS", json.dumps(st, default = str)[:3000], flush = True)
h = [x for x in t.state.log_history if "loss" in x]; print("LOSS", json.dumps(dict(tag = tag, tokens = W.get("seen"), rows = [(x["loss"], x.get("grad_norm")) for x in h])), flush = True)
import hashlib; w = hashlib.sha256(); [w.update(p.detach().float().cpu().numpy().tobytes()) for _, p in trainable]; print("WEIGHTS", w.hexdigest()[:16], flush = True)
print("DONE", tag, flush = True); os._exit(0)
