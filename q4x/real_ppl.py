"""Real-weight Qwen4-35B-A3B forward check: perplexity on a fixed ~2K-token text, top-1 agreement with the
stock transformers reference, a 32-token greedy sample, and a grad-enabled training forward + backward.

usage: real_ppl.py ref REPO OUT.pt                       stock transformers bf16 on GPU (no unsloth import)
       real_ppl.py arm NAME REF.pt OUT.json --model M [--gguf-file F] [--load 4bit|none]
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(8)
T_TOKENS = 2048
DEV = os.environ.get("Q4X_DEV", "cuda")
PROMPT = "The history of the printing press begins with"


def text_ids(tok):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type = "dataset")
    lines = [l for l in pq.read_table(p).column("text").to_pylist() if l.strip()]
    text = "".join(lines[:400])
    ids = tok(text, return_tensors = "pt", add_special_tokens = False).input_ids[0, :T_TOKENS]
    assert ids.numel() == T_TOKENS, ids.numel()
    return ids


def score(logits, ids):
    """logits [T, V] for ids [T]: per-token NLL of ids[1:], argmax of every position."""
    lg = logits.float()
    nll = F.cross_entropy(lg[:-1], ids[1:].to(lg.device), reduction = "none")
    return nll.cpu(), lg.argmax(-1).cpu()


def chunked_logits(model, ids):
    with torch.no_grad():
        out = model(input_ids = ids[None].to(DEV))
    return out.logits[0]


def greedy(model, tok_ids):
    with torch.no_grad():
        out = model.generate(input_ids = tok_ids[None].to(DEV), attention_mask = torch.ones_like(tok_ids[None]).to(DEV),
                             max_new_tokens = 32, do_sample = False)
    return out[0, tok_ids.numel():].cpu()


def main():
    mode = sys.argv[1]
    if mode == "ids":
        repo, out = sys.argv[2], sys.argv[3]
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(repo, subfolder = "tokenizer-compat")
        ids = text_ids(tok)
        prompt = tok(PROMPT, return_tensors = "pt", add_special_tokens = False).input_ids[0]
        torch.save({"ids": ids, "prompt": prompt}, out)
        print("IDS", ids.numel(), prompt.numel(), flush = True)
        return
    if mode == "ref":
        # Stock transformers, bnb NF4 like Unsloth's 4-bit (bf16 does not fit next to the page cache here).
        repo, ids_path, out = sys.argv[2], sys.argv[3], sys.argv[4]
        from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(repo, subfolder = "tokenizer-compat")
        I = torch.load(ids_path)
        ids, prompt = I["ids"], I["prompt"]
        t0 = time.time()
        q = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = True,
                               bnb_4bit_compute_dtype = torch.bfloat16)
        m = AutoModelForImageTextToText.from_pretrained(repo, dtype = torch.bfloat16, device_map = DEV,
                                                        quantization_config = q).eval()
        print("REF loaded", round(time.time() - t0), "s", flush = True)
        nll, am = score(chunked_logits(m, ids), ids)
        g = greedy(m, prompt)
        R = {"ids": ids, "prompt": prompt, "nll": nll, "argmax": am, "greedy": g,
             "ppl": math.exp(float(nll.mean())), "greedy_text": tok.decode(g)}
        torch.save(R, out)
        print("REF RESULT", json.dumps({"ppl": R["ppl"], "greedy_text": R["greedy_text"]}), flush = True)
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("name"); ap.add_argument("ref"); ap.add_argument("out")
    ap.add_argument("--model", required = True); ap.add_argument("--gguf-file", default = "")
    ap.add_argument("--load", default = "4bit"); ap.add_argument("--api", default = "fm")
    ap.add_argument("--ids", required = True)
    a = ap.parse_args()
    os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
    import unsloth  # noqa: F401
    from unsloth import FastModel, FastLanguageModel
    import unsloth_zoo
    I = torch.load(a.ids)
    ids, prompt = I["ids"], I["prompt"]
    R = torch.load(a.ref) if os.path.exists(a.ref) else None
    res = {"name": a.name, "zoo": unsloth_zoo.__file__, "unsloth": unsloth.__file__,
           "ref_ppl": R["ppl"] if R else None, "ref_greedy_text": R["greedy_text"] if R else None}
    kw = dict(max_seq_length = T_TOKENS + 64)
    if a.load == "4bit":
        kw["load_in_4bit"] = True
    elif a.load == "none":
        pass
    if a.gguf_file:
        kw["gguf_file"] = a.gguf_file
    API = FastModel if a.api == "fm" else FastLanguageModel
    t0 = time.time()
    model, tok = API.from_pretrained(a.model, **kw)
    res["load_s"] = round(time.time() - t0)
    res["class"] = type(model).__name__

    def put(prefix, nll, am):
        res[f"{prefix}_ppl"] = math.exp(float(nll.mean()))
        torch.save({"nll": nll, "argmax": am}, a.out.replace(".json", f"_{prefix}.pt"))
        if R is not None:
            res[f"{prefix}_top1_agree"] = float((am == R["argmax"]).float().mean())
            res[f"{prefix}_nll_absdiff_vs_ref"] = float((nll - R["nll"]).abs().mean())

    model.eval()
    try:
        nll, am = score(chunked_logits(model, ids), ids)
        put("eval", nll, am)
    except Exception as e:
        res["eval_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    try:
        g = greedy(model, prompt)
        res["greedy_ids"] = g.tolist()
        if R is not None:
            res["greedy_match_prefix"] = int(next((i for i, (x, y) in enumerate(zip(g.tolist(), R["greedy"].tolist())) if x != y), min(len(g), len(R["greedy"]))))
        res["greedy_text"] = (getattr(tok, "tokenizer", tok)).decode(g)
    except Exception as e:
        res["greedy_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    print(a.name, "EVAL", json.dumps(res), flush = True)

    # Training forward with grad (compiled blocks run here), then backward.
    try:
        model = API.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0.0,
                                   use_gradient_checkpointing = "unsloth")
        model.train()
        t0 = time.time()
        out = model(input_ids = ids[None].to(DEV), labels = ids[None].to(DEV))
        res["grad_loss"] = float(out.loss)
        res["grad_ppl"] = math.exp(float(out.loss))
        out.loss.backward()
        res["grad_step_s"] = round(time.time() - t0, 1)
        lg = getattr(out, "logits", None)
        try:
            nll, am = score(lg[0].detach(), ids)
            put("grad", nll, am)
        except Exception as e:
            res["grad_logits"] = f"not materialized: {type(lg).__name__}"
    except Exception as e:
        import traceback
        res["grad_error"] = f"{type(e).__name__}: {str(e)[:600]}"
        res["grad_tb"] = traceback.format_exc()[-2500:]
    try:
        from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc
        res["conv_stats"] = {k: v for k, v in gcc.GDN_CAUSAL_CONV1D_STATS.items() if v}
    except Exception as e:
        res["conv_stats"] = str(e)
    try:
        from unsloth.models import _block_compile as bc
        res["block_stats"] = {k: v for k, v in bc._GDN_STATS.items() if v}
    except Exception as e:
        res["block_stats"] = str(e)
    json.dump(res, open(a.out, "w"), indent = 1, default = str)
    print(a.name, "RESULT", json.dumps({k: v for k, v in res.items() if k != "grad_tb"}, default = str), flush = True)


if __name__ == "__main__":
    main()
