"""Q4X export diagnosis: separate "the exported file is wrong" from "Unsloth's GPU forward differs".

usage: diag_export.py BASE_DIR GGUF_F16 LLAMA_COMPLETION MERGE_BASE ADAPTER_DIR MERGED_DIR OUT_JSON
Arms (same prompt, greedy 24 tokens + last-position logits of the prompt):
  stock_cpu32   stock transformers, CPU fp32, base            (the reference)
  stock_gpu16   stock transformers, GPU bf16, base
  unsloth_gpu   Unsloth FastModel 16-bit, GPU, base
  llama_f16     llama.cpp on the F16 GGUF Unsloth exported from BASE_DIR
Merge:
  peft_cpu32    stock transformers + PEFT adapter, CPU fp32
  merged_cpu32  stock transformers on MERGED_DIR (Unsloth save_pretrained_merged), CPU fp32
"""
import json, os, subprocess, sys
import torch

base, gguf, llama, mbase, adapter, merged, out = sys.argv[1:8]
torch.set_num_threads(8)
PROMPT = "The quick brown fox jumps over the lazy dog. Seven bright stars"
R = {}


def run(model, tok, device):
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
    model.eval()
    with torch.no_grad():
        lg = model(input_ids=ids).logits[0].float().cpu()
        g = model.generate(input_ids=ids, max_new_tokens=24, do_sample=False)
    new = g[0, ids.shape[1]:].tolist()
    return {"ids": ids[0].tolist(), "greedy": new, "text": tok.decode(new), "last_logits": lg[-1].tolist(), "all_logits": lg}


def rel(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return float((a - b).norm() / b.norm())


def agree(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


from transformers import AutoModelForImageTextToText, AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.path.join(base, "tokenizer-compat")) if os.path.isdir(os.path.join(base, "tokenizer-compat")) else AutoTokenizer.from_pretrained(base)
res = {}
m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32)
res["stock_cpu32"] = run(m, tok, "cpu")
del m
m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16).cuda()
res["stock_gpu16"] = run(m, tok, "cuda")
del m; torch.cuda.empty_cache()
try:
    p = subprocess.run([llama, "-m", gguf, "-p", PROMPT, "-n", "24", "--temp", "0", "--top-k", "1", "-no-cnv", "--no-warmup", "-ngl", "0"],
                       capture_output=True, text=True, timeout=600)
    res["llama_f16"] = {"text": p.stdout.strip()[len(PROMPT):].strip()[:400], "rc": p.returncode}
except Exception as e:
    res["llama_f16"] = {"error": repr(e)}
# merge check on CPU fp32, stock only
from peft import PeftModel
m = AutoModelForImageTextToText.from_pretrained(mbase, dtype=torch.float32)
pm = PeftModel.from_pretrained(m, adapter)
res["peft_cpu32"] = run(pm, tok, "cpu")
del pm, m
m = AutoModelForImageTextToText.from_pretrained(merged, dtype=torch.float32)
res["merged_cpu32"] = run(m, tok, "cpu")
del m
# Unsloth last (it patches transformers in place)
import unsloth  # noqa: F401
from unsloth import FastModel
m, _t = FastModel.from_pretrained(base, load_in_4bit=False, load_in_16bit=True, max_seq_length=512)
res["unsloth_gpu"] = run(m, tok, "cuda")
ref = res["stock_cpu32"]
for k, v in res.items():
    if "greedy" in v:
        R[k] = {"text": v["text"][:200], "greedy_agree_with_stock_cpu32": agree(v["greedy"], ref["greedy"]),
                "prompt_logits_rel_vs_stock_cpu32": rel(v["all_logits"], ref["all_logits"]),
                "last_argmax": int(torch.tensor(v["last_logits"]).argmax())}
    else:
        R[k] = v
R["peft_vs_base_cpu32_rel"] = None
R["merged_vs_peft_cpu32_rel"] = rel(res["merged_cpu32"]["all_logits"], res["peft_cpu32"]["all_logits"])
R["merged_vs_peft_greedy_agree"] = agree(res["merged_cpu32"]["greedy"], res["peft_cpu32"]["greedy"])
R["stock_cpu32_text"] = ref["text"][:200]
json.dump(R, open(out, "w"), indent=1)
print(json.dumps(R, indent=1)[:4000])
