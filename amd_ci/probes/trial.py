import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
import time
import subprocess
import unsloth
from unsloth import FastLanguageModel
import torch
import transformers as tf
from tokenizers import Tokenizer, models, pre_tokenizers

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--out", type=Path)
p.add_argument("--checkout")
args = p.parse_args()
assert Path(unsloth.__file__).resolve().is_relative_to(Path(args.checkout).resolve())
torch.manual_seed(3407)
free = torch.cuda.mem_get_info()[0] / 2**20
with tempfile.TemporaryDirectory() as d:
    words = ["<unk>","<s>","</s>","<pad>"] + [f"word{i}" for i in range(2044)]
    t = Tokenizer(models.WordLevel({w:i for i,w in enumerate(words)}, unk_token=words[0]))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = tf.PreTrainedTokenizerFast(tokenizer_object=t, unk_token=words[0], bos_token=words[1], eos_token=words[2], pad_token=words[3])
    tok.save_pretrained(d)
    cfg = tf.LlamaConfig(vocab_size=2048, hidden_size=512, intermediate_size=1536, num_attention_heads=8,
                         num_key_value_heads=4, num_hidden_layers=4, max_position_embeddings=2048, pad_token_id=3)
    tf.LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d)
    model, tok = FastLanguageModel.from_pretrained(d, max_seq_length=2048, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=8, lora_alpha=16, random_state=0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, par in model.named_parameters():
            if "lora_" in name:
                par.data = par.data.float()
            if "lora_B" in name:
                par.copy_(torch.randn(par.shape,generator=g)*0.05)
    FastLanguageModel.for_inference(model)
    ids = torch.arange(4,132,device="cuda").unsqueeze(0)
    mask = torch.ones_like(ids)
    def gen(n):
        return model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=n,min_new_tokens=n,do_sample=False,use_cache=True,pad_token_id=3)
    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        y = fn()
        torch.cuda.synchronize()
        return time.perf_counter()-start,y
    with torch.inference_mode():
        cold, _ = timed(lambda:gen(64))
        count = sum(hasattr(p,"_fast_lora") for p in model.parameters())
        assert count, "adapter cache not engaged"
        timed(lambda:model(input_ids=ids,attention_mask=mask))
        timed(lambda:gen(1))
        torch.cuda.reset_peak_memory_stats()
        rows = []
        for _ in range(9):
            pf,_ = timed(lambda:model(input_ids=ids,attention_mask=mask))
            tt,_ = timed(lambda:gen(1))
            total,out = timed(lambda:gen(64))
            rows.append([128/pf,tt*1000,63/(total-tt)])
        pre,ttft,decode = map(statistics.median,zip(*rows))
        result = dict(prefill_tok_s=pre,ttft_ms=ttft,decode_tok_s=decode,peak_mem_gb=torch.cuda.max_memory_allocated()/2**30,
            free_mib=free,tokens_sha=str(out[0,128:].tolist()),versions=dict(torch=torch.__version__,transformers=tf.__version__),
            unsloth_path=unsloth.__file__, cold=cold, casts=count, rows=rows, device=torch.cuda.get_device_name(),
            sha=subprocess.check_output(["git","-C",args.checkout,"rev-parse","HEAD"],text=True).strip())
        args.out.write_text(json.dumps(result),encoding="utf-8")
