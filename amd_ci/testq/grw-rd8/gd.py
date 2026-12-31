# gd.py : Qwen3.5 sizes (0.8B, 8 layers, random weights), 4-bit, loaded in float32, bf16 autocast, 20 LoRA steps: linear attention in bf16 (now) against float32 (UNSLOTH_GDN_AUTOCAST=0), compiled and eager
import json, os, statistics, subprocess, sys, tempfile, time, importlib.util
here = os.path.abspath(__file__); out = os.environ.get("TESTQ_OUT") or os.path.join(os.getcwd(), "out"); os.makedirs(out, exist_ok = True); os.environ.setdefault("HF_HUB_OFFLINE", "1")
def make(d):
    import torch, tokenizers; from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5ForCausalLM
    small = not torch.cuda.is_available(); n = 4 if small else 8; torch.manual_seed(0)
    c = Qwen3_5TextConfig(hidden_size = 256 if small else 1024, intermediate_size = 512 if small else 3584, num_hidden_layers = n, layer_types = (["linear_attention"] * 3 + ["full_attention"]) * (n // 4), head_dim = 256, num_attention_heads = 8, num_key_value_heads = 2, linear_key_head_dim = 128, linear_value_head_dim = 128, linear_num_key_heads = 16, linear_num_value_heads = 16, vocab_size = 32000, tie_word_embeddings = True, bos_token_id = 0, eos_token_id = 1, pad_token_id = 2, max_position_embeddings = 4096)
    Qwen3_5ForCausalLM(c).to(torch.bfloat16).save_pretrained(d)
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, 31000)}}, unk_token = "<unk>")); t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = t, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>").save_pretrained(d); print("MADE")
def step(d, tag):
    import unsloth; from unsloth import FastModel as F; import torch, triton; from datasets import Dataset; from trl import SFTConfig, SFTTrainer
    card = torch.cuda.is_available(); L, STEPS = (512, 20) if card else (48, 3); sync = torch.cuda.synchronize if card else (lambda: None)
    m, tok = F.from_pretrained(d, max_seq_length = L, load_in_4bit = card, dtype = torch.float32)
    m = F.get_peft_model(m, r = 16, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 3407); print("DTYPES", sorted({str(p.dtype) for p in m.parameters()}))
    g = torch.Generator().manual_seed(3); one = [torch.randint(10, 31000, (L,), generator = g).tolist() for _ in range(4)]; rows = [dict(input_ids = one[i % 4]) for i in range(2 * STEPS)]
    a = SFTConfig(output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, max_steps = STEPS, learning_rate = 2e-4, bf16 = card, fp16 = False, logging_steps = 1, report_to = "none", save_strategy = "no", dataset_kwargs = dict(skip_prepare_dataset = True), max_length = L, seed = 3407, remove_unused_columns = False)
    t = SFTTrainer(model = m, processing_class = getattr(tok, "tokenizer", tok), train_dataset = Dataset.from_list(rows), args = a); was, S = t.training_step, []
    def timed(*x, **k): sync(); s = time.perf_counter(); r = was(*x, **k); sync(); S.append(time.perf_counter() - s); return r
    from unsloth_zoo.temporary_patches import fla_vendor as fv; seen = {"bf16": 0}
    if hasattr(fv, "_run_under_autocast"):
        r0 = fv._run_under_autocast
        def r1(*x, **k): seen["bf16"] += 1; return r0(*x, **k)
        fv._run_under_autocast = r1
    t.training_step = timed; t.train(); from unsloth.models import _block_compile as bc
    print("STEP", json.dumps(dict(tag = tag, ms = round(1000 * statistics.median(S[len(S) // 2:]), 1), first = round(S[0], 1), op = bc._GDN_OP[0], core_has_it = hasattr(bc, "_GDN_AUTOCAST"), zoo_has_it = hasattr(fv, "_run_under_autocast"), eager_bf16_calls = seen["bf16"], peak = torch.cuda.max_memory_allocated() >> 20 if card else 0, loss = [round(h["loss"], 4) for h in t.state.log_history if "loss" in h])), flush = True)
if len(sys.argv) > 1 and sys.argv[1] == "make": make(sys.argv[2]); sys.exit()
if len(sys.argv) > 1 and sys.argv[1] == "step": step(*sys.argv[2:4]); sys.exit()
where = str(getattr(importlib.util.find_spec("unsloth_zoo"), "origin", ""))
if "states/head" in where.replace("\\", "/"): print("SECOND ARM IS THE SAME CODE"); sys.exit()
d = os.path.join(tempfile.mkdtemp(), "m"); subprocess.run([sys.executable, here, "make", d], check = True); bad = 0
for tag, env in [("now_compiled", {}), ("before_compiled", {"UNSLOTH_GDN_AUTOCAST": "0"}), ("now_eager", {"UNSLOTH_BLOCK_COMPILE": "0"}), ("before_eager", {"UNSLOTH_BLOCK_COMPILE": "0", "UNSLOTH_GDN_AUTOCAST": "0"}), ("now_compiled2", {}), ("now_eager2", {"UNSLOTH_BLOCK_COMPILE": "0"})]:
    log = os.path.join(out, tag + ".log"); t0 = time.time()
    with open(log, "w") as f:
        try: rc = subprocess.run([sys.executable, "-u", here, "step", d, tag], env = {**os.environ, **env}, stdout = f, stderr = subprocess.STDOUT, timeout = 420).returncode
        except subprocess.TimeoutExpired: rc = "over 7 min"
    s = open(log, errors = "replace").read().splitlines(); print("==", tag, "rc", rc, round(time.time() - t0), "s"); [print(x[:700]) for x in s if x.startswith(("STEP", "DTYPES"))]
    if rc: [print("  ", x[:250]) for x in s[-6:]]
print("GD1DONE")
