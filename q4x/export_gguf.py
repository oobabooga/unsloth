"""Q4X export cell: FastModel load (+ optional adapter), save_pretrained_gguf full model, LoRA GGUF;
greedy tokens from PyTorch for comparison with llama.cpp. usage: export_gguf.py MODEL_OR_ADAPTER OUTDIR [quant,...]"""
import os, sys, json, time, torch
src, out = sys.argv[1], sys.argv[2]
quants = (sys.argv[3] if len(sys.argv) > 3 else "q8_0").split(",")
os.makedirs(out, exist_ok=True)
from unsloth import FastModel
R = {}
m, tok = FastModel.from_pretrained(src, load_in_4bit=False, load_in_16bit=True, max_seq_length=512)
it = getattr(tok, "tokenizer", tok)
prompt = "The quick brown fox jumps over the lazy dog. Seven bright stars"
ids = it(prompt, return_tensors="pt").input_ids.to(next(m.parameters()).device)
m.eval()
with torch.no_grad():
    g = m.generate(input_ids=ids, max_new_tokens=24, do_sample=False)
R["prompt_ids"] = ids[0].tolist(); R["greedy_ids"] = g[0, ids.shape[1]:].tolist()
R["greedy_text"] = it.decode(g[0, ids.shape[1]:])
print("GREEDY", R["greedy_ids"], flush=True)
t = time.time()
try:
    m.save_pretrained_gguf(os.path.join(out, "full"), tok, quantization_method=quants)
    import glob as _g
    R["full_gguf"] = {"ok": True, "s": round(time.time() - t), "files": sorted(_g.glob(os.path.join(out, "full*", "*.gguf")))}
except Exception as e:
    import traceback; R["full_gguf"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:800]}", "tb": traceback.format_exc()[-3000:]}
print("FULL", json.dumps(R["full_gguf"])[:3000], flush=True)
if hasattr(m, "peft_config"):
    t = time.time()
    try:
        m.save_pretrained_gguf(os.path.join(out, "lora"), tok, save_method="lora")
        import glob as _g
        R["lora_gguf"] = {"ok": True, "s": round(time.time() - t), "files": sorted(_g.glob(os.path.join(out, "lora*", "*.gguf")))}
    except Exception as e:
        import traceback; R["lora_gguf"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:800]}", "tb": traceback.format_exc()[-3000:]}
    print("LORA", json.dumps(R["lora_gguf"])[:3000], flush=True)
json.dump(R, open(os.path.join(out, "export.json"), "w"), indent=1)
