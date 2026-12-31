# sft_chat.py DIR TAG SFT_STEPS GRPO_STEPS : one session as in our notebooks: SFT (offload_layers = "auto"), generate 128 tokens for one row twice, then GRPO rounds.
# Prints which layers SFT copied to the card, ms per token, host bytes per token, hashes of all tokens. LAYERS=auto|N  SFTLEN=mean tokens of a chat  FORCE=N layers copied when SFT copied none
import hashlib, json, os, resource, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
d, tag, sft, grpo = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); E = os.environ; MB, GiB = 2**20, 2**30
import unsloth, unsloth_zoo; from unsloth import FastLanguageModel as FL, FastModel; import torch, transformers, trl, pc32
from datasets import Dataset; from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
from unsloth.models import _decode_promote as dp, _generic_decode_graphs as gg; from unsloth_zoo import block_swap as bs, offloaded_experts as oe
from transformers.generation.utils import StoppingCriteriaList as SC
sync = torch.cuda.synchronize; full = torch.cuda.get_device_properties(0).total_memory / GiB; cap = float(E.get("CARD_GIB", 0)); L = E.get("LAYERS", "auto"); N = int(E.get("SFTLEN", 500)); S = int(E.get("SEQ", 2048))
if cap and full > cap + 0.3: torch.cuda.set_per_process_memory_fraction(cap / full)
f = [x for x in os.listdir(d) if x.endswith(".gguf")]; t0 = time.perf_counter()
m, tok = (FL if f else FastModel).from_pretrained(d, max_seq_length = S, dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation = False) else None, offload_layers = int(L) if L.isdigit() else L, **(dict(gguf_file = f[0], gguf_packed = True) if f else dict(load_in_4bit = True)))
m = (FL if f else FastModel).get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"], **(dict(target_parameters = []) if f else {}), use_gradient_checkpointing = "unsloth", random_state = 3407)
sw = dp._live_swap(m)
if E.get("NOLIFT"): sw.lift = lambda budgets: (0, 0)   # a small model on a large card: the whole-model lift is not what is tested
where = lambda: [i for i, b in zip(sw.indices, sw.blocks) if b.in_vram()]
print("SETUP", json.dumps(dict(tag = tag, model = m.config.model_type, layers = getattr(m.config, "text_config", m.config).num_hidden_layers, swapped = len(sw.indices), layer_mib = round(sw.blocks[0].nbytes() / MB), load_s = round(time.perf_counter() - t0), card = torch.cuda.get_device_name(), gib = round(full, 1), versions = [torch.__version__, transformers.__version__, trl.__version__], core = unsloth.__file__, zoo = unsloth_zoo.__file__, blocks = bs.__file__)), flush = True)
FETCH = [0, 0]; pre = bs._Block.prefetch   # whole layers copied from host RAM
def prefetch(b, slot):
    cold = not b.resident and not b.in_vram(); r = pre(b, slot)
    if cold and b.resident: FETCH[0] += 1; FETCH[1] += b.nbytes()
    return r
bs._Block.prefetch = prefetch; READ = [0]; close = oe.OffloadedExperts.close; HITS = []
def closing(self):
    if self.layers: s = self.stats; READ[0] += s["bytes"]; HITS.append((round(s["hits"] / max(1, s["hits"] + s["misses"]), 3), dict(slots = list(self.slots.values()), layers = sum(map(bool, self.layers)), lent = len(self.lent), in_place = s.get("in_place", 0)))); s["bytes"] = 0
    return close(self)
oe.OffloadedExperts.close = closing
host = lambda: FETCH[1] + READ[0] + (sw._experts.stats["bytes"] if sw._experts is not None else 0)
TOK = []; call = SC.__call__
def stop(self, *a, **k): TOK.append((time.perf_counter(), host(), FETCH[0], sw._experts is not None, sw.lifted)); return call(self, *a, **k)
SC.__call__ = stop
def tokens(T):
    x = T[len(T) // 4:]; ms = sorted((b[0] - a[0]) * 1e3 for a, b in zip(x, x[1:])) or [0]; n = max(1, len(x) - 1)
    return dict(tokens = len(T), ms_median = round(ms[len(ms) // 2], 1), ms_mean = round(sum(ms) / n, 1), host_mib_per_token = round((x[-1][1] - x[0][1]) / MB / n, 1), whole_layers_per_token = round((x[-1][2] - x[0][2]) / n, 2), reader = x[-1][3], whole_model_on_card = x[-1][4])
sha = lambda x: hashlib.sha1(x.cpu().numpy().tobytes()).hexdigest()[:12]
def adapter(): w = hashlib.sha256(); [w.update(p.detach().float().cpu().numpy().tobytes()) for p in m.parameters() if p.requires_grad]; return w.hexdigest()[:12]
g = torch.Generator().manual_seed(7); V = min(len(tok), 200000); words = lambda k: " ".join(f"x{int(i)}" for i in torch.randint(10, min(V, 31000), (k,), generator = g))
per = len(getattr(tok, "tokenizer", tok)(words(200)).input_ids) / 200; text = lambda n: words(max(4, int(n / per)))
if sft:
    size = (torch.randn(4 * sft + 8, generator = g) * 0.5).exp() * N * 0.88; rows = Dataset.from_list([dict(text = text(int(min(n, S - 8)))) for n in size]); torch.cuda.reset_peak_memory_stats(); s = time.perf_counter()
    t = SFTTrainer(model = m, processing_class = tok, train_dataset = rows, args = SFTConfig(dataset_text_field = "text", max_length = S, per_device_train_batch_size = 1, gradient_accumulation_steps = 4, warmup_steps = 1, max_steps = sft, learning_rate = 2e-4, logging_steps = 1, optim = "adamw_8bit", weight_decay = 0.001, seed = 3407, output_dir = os.path.join(d, "..", "o1"), report_to = "none", save_strategy = "no"))
    t.train(); sync(); c = where(); force = 0
    if not c and int(E.get("FORCE", 0)): force = sw.promote_host_to_vram({torch.device("cuda", 0): int(E["FORCE"]) * max(b.nbytes() for b in sw.blocks)})[0]
    print("\nSFT", json.dumps(dict(tag = tag, s = round(time.perf_counter() - s, 1), copied_to_the_card = c, forced = force, rows = [int(x) for x in size[:6]], loss = [round(x["loss"], 5) for x in t.state.log_history if "loss" in x], adapter = adapter(), peak_mib = [round(x / MB) for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())])), flush = True); del t
for i in range(2):   # the first call also records its graphs
    ids = torch.randint(1000, min(V, 31000), (1, 60), generator = torch.Generator().manual_seed(i)).cuda(); TOK.clear(); torch.cuda.reset_peak_memory_stats(); sync(); s = time.perf_counter()
    out = m.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 128, min_new_tokens = 128, do_sample = False); sync(); whole = time.perf_counter() - s
    print("\nCHAT", json.dumps(dict(tag = tag, call = i, whole_s = round(whole, 2), **tokens(TOK), on_card = where(), peak_mib = round(torch.cuda.max_memory_allocated() / MB), ids = sha(out))), flush = True)
m.train(); print("\nBACK", where(), "reader", sw._experts is not None, "hits", HITS, flush = True); HITS.clear()
if grpo:
    ROWS = 8; ids = []
    def reward(completions, completion_ids, **k): ids.append(hashlib.sha1(json.dumps(completion_ids).encode()).hexdigest()[:12]); return [float(sum(x) % 7) for x in completion_ids]
    data = Dataset.from_list([dict(prompt = [dict(role = "user", content = text(200))]) for _ in range(16)])
    t = GRPOTrainer(model = m, processing_class = tok, train_dataset = data, reward_funcs = [reward], args = GRPOConfig(output_dir = os.path.join(d, "..", "o2"), max_steps = grpo, per_device_train_batch_size = ROWS, num_generations = 2, gradient_accumulation_steps = 1, max_completion_length = 128, temperature = 1.0, learning_rate = 5e-6, warmup_steps = 2, max_grad_norm = 0.1, optim = "adamw_8bit", logging_steps = 1, save_strategy = "no", report_to = "none", seed = 3407, use_vllm = False))
    tr = t.training_step; k_ = [0]
    def step(*a, **k):
        TOK.clear(); HITS.clear(); torch.cuda.reset_peak_memory_stats(); sync(); s = time.perf_counter(); out = tr(*a, **k); sync(); k_[0] += 1
        print("\nGRPO", json.dumps(dict(tag = tag, round = k_[0], round_s = round(time.perf_counter() - s, 1), write_s = round(TOK[-1][0] - s, 1), **tokens(TOK), on_card = where(), hits = HITS, peak_mib = [round(x / MB) for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())], ids = ids[-1])), flush = True); return out
    t.training_step = step; t.train(); print("\nGLOSS", [(x["loss"], x.get("grad_norm")) for x in t.state.log_history if "loss" in x], "adapter", adapter(), flush = True)
print("GRAPHS", json.dumps(gg.stats(m), default = str)[:600], "rss_gib", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), flush = True); print("DONE", tag, flush = True); os._exit(0)
