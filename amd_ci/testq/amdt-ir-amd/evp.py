"""GGUF prompt reading after for_inference, with and without a LoRA: time per prompt length, first tokens. Base and head run on the same card"""
import json, os, time, torch, unsloth
from unsloth import FastLanguageModel as FM
C = torch.cuda; O = os.environ.get("TESTQ_OUT", "."); res = {}
print("EV", C.get_device_name(), torch.__version__, unsloth.__file__, flush = True)
torch.manual_seed(0); ids = torch.randint(1000, 90000, (1, 2047), device = "cuda")
for lora in (0, 1):
    m, tok = FM.from_pretrained("unsloth/Qwen3-4B-GGUF", gguf_file = os.environ.get("GF", "Qwen3-4B-Q4_K_M.gguf"), gguf_packed = True, max_seq_length = 2304, dtype = None, load_in_4bit = False)
    if lora: m = FM.get_peft_model(m, r = 16, lora_alpha = 16, random_state = 3407, use_gradient_checkpointing = "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    FM.for_inference(m)
    with torch.inference_mode():
        for T in (1, 16, 64, 128, 256, 512, 1024, 2047):
            x = ids[:, :T]; mask = torch.ones_like(x); ts = []
            for _ in range(8): C.synchronize(); s = time.perf_counter(); y = m(input_ids = x, attention_mask = mask, use_cache = False).logits[0, -1]; C.synchronize(); ts.append((time.perf_counter() - s) * 1e3)
            res[f"{lora} {T}"] = dict(ms = sorted(ts[2:])[3], lo = min(ts[2:]), hi = max(ts[2:]), top = y.float().topk(5).indices.tolist(), sum = float(y.float().abs().sum())); print("EV", "LoRA" if lora else "base", T, res[f"{lora} {T}"], flush = True)
    t = tok("The capital of France is", return_tensors = "pt").to("cuda"); C.synchronize(); C.reset_peak_memory_stats(); s = time.perf_counter(); g = m.generate(**t, max_new_tokens = 64, do_sample = False); C.synchronize(); print("EV text", round(time.perf_counter() - s, 2), "s, peak", round(C.max_memory_allocated() / 2**30, 2), repr(tok.decode(g[0])[:200]), flush = True); del m; import gc; gc.collect(); C.empty_cache()
json.dump(res, open(O + "/evp.json", "w")); print("EVDONE")
