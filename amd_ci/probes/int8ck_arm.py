"""int8ck_arm.py OUT : LLM.int8 checkpoints through Unsloth's loaders against transformers + PEFT, on whichever tree is on PYTHONPATH."""
import os, sys, json, traceback, tempfile, gc, time
import unsloth, torch, bitsandbytes as bnb
from unsloth import FastLanguageModel, FastModel
import transformers, peft
out = sys.argv[1]; R = dict(unsloth = unsloth.__file__, bnb = bnb.__version__, shim = bool(getattr(bnb, "__unsloth_shim__", False)), gpu = torch.cuda.get_device_name(0), torch = torch.__version__, tf = transformers.__version__, peft = peft.__version__, cases = {}); save = lambda: json.dump(R, open(out, "w"), indent = 1)
W = tempfile.mkdtemp(); tok = transformers.AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B"); BF = torch.cuda.is_bf16_supported(including_emulation = False); DT = torch.bfloat16 if BF else torch.float16
C = dict(vocab_size = len(tok), hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 512, bos_token_id = None, eos_token_id = tok.eos_token_id, pad_token_id = tok.pad_token_id, tie_word_embeddings = False)
T = transformers; MODELS = dict(llama = (T.LlamaConfig, {}), qwen3 = (T.Qwen3Config, dict(head_dim = 64)), gemma2 = (T.Gemma2Config, dict(head_dim = 64, query_pre_attn_scalar = 64, tie_word_embeddings = True)), falcon_h1 = (T.FalconH1Config, dict(mamba_d_ssm = 256, mamba_n_heads = 8, mamba_d_head = 32, mamba_d_state = 16)))
q8 = T.BitsAndBytesConfig(load_in_8bit = True); ids = tok("The quick brown fox jumps over the lazy dog, and the lazy dog sleeps in the warm sun. " * 4, return_tensors = "pt").input_ids[:, :64].cuda().repeat(2, 1)
TG = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
def steps(m, n = 9):
    o = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr = 2e-3); L = []; m.train()
    for _ in range(n):
        with torch.autocast("cuda", dtype = DT): l = m(input_ids = ids, labels = ids).loss
        l.backward(); o.step(); o.zero_grad(); L.append(float(l.detach()))
    return L
def logits(m):
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype = DT): return m(input_ids = ids[:1]).logits.float()
def case(name, f):
    t = time.time()
    try: R["cases"][name] = f()
    except Exception as e: R["cases"][name] = dict(error = f"{type(e).__name__}: {str(e)[:300]}", where = [l.strip()[:200] for l in traceback.format_exc().splitlines() if "unsloth" in l][-4:])
    R["cases"][name]["sec"] = round(time.time() - t, 1); print(name, str(R["cases"][name])[:500], flush = True); save(); gc.collect(); torch.cuda.empty_cache()
for arch, (cfg, extra) in MODELS.items():
    P = f"{W}/{arch}"
    try:
        torch.manual_seed(0); m = T.AutoModelForCausalLM.from_config(cfg(**{**C, **extra}), dtype = DT); m.save_pretrained(P + "_16"); tok.save_pretrained(P + "_16"); del m
        m = T.AutoModelForCausalLM.from_pretrained(P + "_16", quantization_config = q8, device_map = {"": 0}, dtype = DT); m.save_pretrained(P); tok.save_pretrained(P); del m
    except Exception as e: R["cases"][arch] = dict(error = "setup " + repr(e)[:400]); save(); continue
    for kind, FM, load, lora in (("lora", FastLanguageModel, dict(load_in_4bit = False), {}), ("lora_default_flags", FastLanguageModel, {}, {}), ("dora", FastLanguageModel, dict(load_in_4bit = False), dict(use_dora = True)), ("fastmodel", FastModel, dict(load_in_4bit = False), {})):
        if arch != "llama" and kind != "lora": continue
        def run():
            m, tk = FM.from_pretrained(P, max_seq_length = 256, dtype = DT, **load); m = FM.get_peft_model(m, r = 8, lora_alpha = 16, lora_dropout = 0, target_modules = TG, random_state = 0, **lora)
            q = next(x for n, x in m.named_modules() if n.endswith("q_proj")); r = dict(base = type(q.base_layer).__name__, weight = str(q.base_layer.weight.dtype))
            sd = {k: v.detach().clone() for k, v in peft.get_peft_model_state_dict(m).items()}
            p = T.AutoModelForCausalLM.from_pretrained(P, device_map = {"": 0}, dtype = DT); p = peft.get_peft_model(p, peft.LoraConfig(r = 8, lora_alpha = 16, target_modules = TG, task_type = "CAUSAL_LM", **lora)); peft.set_peft_model_state_dict(p, sd)
            p.enable_input_require_grads(); r["want"] = steps(p); r["want2"] = None
            r["got"] = steps(m); r["max_diff"] = max(abs(a - b) for a, b in zip(r["got"], r["want"]))
            peft.set_peft_model_state_dict(p, {k: v.detach().clone() for k, v in peft.get_peft_model_state_dict(m).items()}); a, b = logits(p), logits(m); r["logits_rel"] = float((a - b).norm() / a.norm())
            FM.for_inference(m); g = lambda x: x.generate(input_ids = ids[:1, :20], attention_mask = torch.ones_like(ids[:1, :20]), max_new_tokens = 24, do_sample = False)[0, 20:].tolist()
            try: r["generate_same"] = g(m) == g(p.eval())
            except Exception as e: r["generate_error"] = repr(e)[:300]
            try:
                m.save_pretrained_merged(f"{P}_{kind}_m", tk, save_method = "merged_16bit"); z = T.AutoModelForCausalLM.from_pretrained(f"{P}_{kind}_m", device_map = {"": 0}, dtype = DT); r["merged_quantized"] = bool(getattr(z.config, "quantization_config", None)); r["merged_rel"] = float((logits(z) - a).norm() / a.norm())
            except Exception as e: r["merge_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            return r
        case(f"{arch}_{kind}", run)
save(); print("OK")
