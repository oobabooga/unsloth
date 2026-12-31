# tiny random Gemma 3: LoRA steps with compiled layers (switched off on Radeon today) against the plain ones
import os, sys, json, torch, tempfile
on = sys.argv[1] == "compiled"; import unsloth; from unsloth import FastModel
import unsloth.kernels.utils as U
if on: U.is_rdna = lambda: False
from transformers import Gemma3TextConfig, Gemma3ForCausalLM, PreTrainedTokenizerFast; import tokenizers
d = tempfile.mkdtemp(); torch.manual_seed(0)
c = Gemma3TextConfig(vocab_size = 4096, hidden_size = 1152, intermediate_size = 6912, num_hidden_layers = 12, num_attention_heads = 4, num_key_value_heads = 1, head_dim = int(sys.argv[2]), query_pre_attn_scalar = int(sys.argv[2]), max_position_embeddings = 4096, sliding_window = 64, pad_token_id = 0, eos_token_id = 1, bos_token_id = 2)
Gemma3ForCausalLM(c).to(torch.bfloat16).save_pretrained(d)
t = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, 4096)}}, unk_token = "<unk>")); t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace(); PreTrainedTokenizerFast(tokenizer_object = t, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>").save_pretrained(d)
m, tok = FastModel.from_pretrained(d, max_seq_length = 1024, load_in_4bit = sys.argv[3] == "4", dtype = None); m = FastModel.get_peft_model(m, r = 8, lora_alpha = 8, use_gradient_checkpointing = "unsloth" if len(sys.argv) > 4 else False, random_state = 1, finetune_vision_layers = False)
import time; p = [x for x in m.parameters() if x.requires_grad]; o = torch.optim.AdamW(p, lr = 1e-3); g = torch.Generator().manual_seed(1); L, N = [], []; TT = []
for s, n in enumerate([512, 384] * 14):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    x = torch.randint(4, 4096, (2, n), generator = g).cuda()
    with torch.autocast("cuda", torch.bfloat16): l = m(input_ids = x, labels = x).loss
    l.backward(); N.append(round(float(torch.nn.utils.clip_grad_norm_(p, 1.0)), 4)); o.step(); o.zero_grad(); L.append(round(float(l), 4)); torch.cuda.synchronize(); TT.append(time.perf_counter() - t0)
C = torch._dynamo.utils.counters; import statistics; print("STEPMS", sys.argv[1:], "first", round(TT[0], 1), "s, median", round(1e3 * statistics.median(TT[8:]), 1), "ms", "peak", torch.cuda.max_memory_allocated() >> 20); print("GEMMA3", json.dumps(dict(args = sys.argv[1:], fix = os.environ.get("UNSLOTH_TRITON_DUAL_ISSUE_FIX"), graphs = C["stats"].get("unique_graphs"), loss = L, norm = N)), flush = True); os._exit(0)
