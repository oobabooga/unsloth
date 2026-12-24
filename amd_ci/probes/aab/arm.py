"""One arm: LoRA on the experts of a small MoE, 20 steps. ROOM=0: adapters made in float32, the trainer casts them (main). ROOM=1: made in bf16."""
import json, os, sys
os.environ["UNSLOTH_OFFLOAD_EXPERT_LORA_ROOM"] = os.environ["ROOM"]
import unsloth, unsloth_zoo, torch, transformers, peft, trl
from unsloth import FastModel
from unsloth.models import _utils as U, loader
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
OPT, N, SEED = os.environ.get("OPT", "adamw_8bit"), int(os.environ.get("STEPS", "20")), int(os.environ.get("SEED", "3407"))
G = 2**30; repo, out = sys.argv[1:3]
if os.environ["ROOM"] == "0": loader._AUTO_BF16_LORA_FREE_SHARE = 0.0   # main as on a crowded card: it trains in bf16; the patch must do so by its own tag
R = dict(room = os.environ["ROOM"], repo = repo, tree = unsloth.__file__, gpu = torch.cuda.get_device_name(), v = [torch.__version__, transformers.__version__, peft.__version__, trl.__version__])
m, tok = FastModel.from_pretrained(repo, max_seq_length = 512, load_in_4bit = True, dtype = torch.bfloat16)
setattr(m, U.EXPERT_LORA_NOTE_ATTR, "test")      # as if "auto" had left the experts out of its plan
seen = []; real = lambda *a: (U.__dict__["make_room_for_expert_lora"](*a), dict(U.LORA_CALL.get() or {}))[1]
import unsloth.models.vision as V, unsloth.models.llama as L
for mod in (V, L): mod.make_room_for_expert_lora = lambda *a: seen.append(real(*a)) or seen[-1]
torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
m = FastModel.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = SEED, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing = "unsloth")
P = lambda: [(n, p) for n, p in m.named_parameters() if p.requires_grad]
dt = lambda: {k: sorted({str(p.dtype) for n, p in P() if (".experts." in n) == (k == "experts")}) for k in ("experts", "other")}
R.update(extra = str(seen), made = dt(), experts_M = round(sum(p.numel() for n, p in P() if ".experts." in n) / 1e6, 1), make_peak_gib = round((torch.cuda.max_memory_allocated() - base) / G, 3), made_gib = round((torch.cuda.memory_allocated() - base) / G, 3))
d = load_dataset("yahma/alpaca-cleaned", split = "train[:1100]"); T = tok if hasattr(tok, "eos_token") else tok.tokenizer
d = d.map(lambda x: dict(text = f"### Instruction:\n{x['instruction']}\n{x['input']}\n### Response:\n{x['output']}{T.eos_token or ''}"), remove_columns = d.column_names)
ev = d.select(range(1000, 1100)); d = d.select(range(1000 if N > 40 else 80)); torch.manual_seed(0)
t = SFTTrainer(model = m, processing_class = tok, train_dataset = d, eval_dataset = ev, args = SFTConfig(output_dir = "o", per_device_train_batch_size = 2, max_steps = N, per_device_eval_batch_size = 4, learning_rate = 2e-4, warmup_steps = 2, optim = OPT, logging_steps = 1, seed = SEED, report_to = "none", save_strategy = "no", dataset_text_field = "text", max_length = 512, bf16 = True))
torch.cuda.reset_peak_memory_stats(); s = t.train()
R.update(trained = dt(), loss = [x["loss"] for x in t.state.log_history if "loss" in x], grad = [x.get("grad_norm") for x in t.state.log_history if "loss" in x], s_per_step = round(s.metrics["train_runtime"] / N, 3), peak_gib = round(torch.cuda.max_memory_allocated() / G, 2))
R.update(opt = OPT, seed = SEED, eval_loss = t.evaluate()["eval_loss"] if N > 40 else None)
if N <= 40: torch.save({n: p.detach().cpu() for n, p in P()}, out + ".pt")
json.dump(R, open(out, "w"), default = str); print("ARM", json.dumps(R, default = str), flush = True)
want = R["room"] == "1"
if ("planned_bf16" in str(seen)) != want or R["trained"]["experts"] != ["torch.bfloat16"]: sys.exit(f"VOID: planned {seen}, trained in {R['trained']}")
