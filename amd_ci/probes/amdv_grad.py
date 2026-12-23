#!/usr/bin/env python3
"""Loss and LoRA gradients of a real model on fixed batches at changing lengths, for one attention arm. Saves them."""
import argparse
import json
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--model", required = True)
ap.add_argument("--attn", required = True)
ap.add_argument("--batches", required = True, help = "kind:tokens,...  kind = packed | right | left")
ap.add_argument("--float32", action = "store_true")
ap.add_argument("--four-bit", action = "store_true")
ap.add_argument("--core", required = True)
ap.add_argument("--allow-cpu", action = "store_true")
a = ap.parse_args()
import unsloth  # noqa: E402
from unsloth import FastModel  # noqa: E402
import torch  # noqa: E402

assert os.path.realpath(unsloth.__file__).lower().startswith(os.path.realpath(a.core).lower())
res = {"ok": False, "torch": torch.__version__, "hip": torch.version.hip, "rows": [], "flex_lengths": []}
dump = lambda: json.dump(res, open(a.out, "w"), indent = 1, default = str)
try:
    assert a.allow_cpu or torch.version.hip and torch.cuda.is_available()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = FastModel.from_pretrained(a.model, max_seq_length = 4096, dtype = torch.float32 if a.float32 else None,
                                           load_in_4bit = a.four_bit, attn_implementation = a.attn)
    model = FastModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"], lora_alpha = 4,
                                     lora_dropout = 0, bias = "none", use_gradient_checkpointing = "unsloth", random_state = 3407)
    # what really reaches the compiled flex_attention: the length after our wrapper
    import transformers.integrations.flex_attention as fm
    inner = fm.compile_friendly_flex_attention

    def seen(query, *x, **k):
        res["flex_lengths"].append(int(query.shape[2]))
        return inner(query, *x, **k)
    fm.compile_friendly_flex_attention = seen
    lora = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    res["lora"], res["attn"] = len(lora), getattr(model.config, "_attn_implementation", None)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():  # B starts at zero, which would leave A without a gradient
        for n, p in lora:
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.01)
    model.train()
    text = tok.tokenizer if hasattr(tok, "tokenizer") else tok
    para = ("The harbour opened before sunrise and the boats left one after another, each with its lamps still lit. "
            "By noon the market had sold {} crates of fish, {} baskets of bread and one very old clock. ")
    ids = text("".join(para.format(7 * i % 91, 13 * i % 57) for i in range(200)), add_special_tokens = False)["input_ids"]
    pad = text.pad_token_id if text.pad_token_id is not None else 0
    grads = []
    for i, spec in enumerate(a.batches.split(",")):
        kind, n = spec.split(":")
        n = int(n)
        if kind == "packed":     # three rows joined into one, as the padding-free collator does
            cut = [n // 4, n // 3]
            sizes = [*cut, n - sum(cut)]
            row = torch.tensor([t for j, s in enumerate(sizes) for t in ids[i * 37 + 11 * j:][:s]])[None]
            pos = torch.cat([torch.arange(s) for s in sizes])[None]
            batch = {"input_ids": row, "position_ids": pos, "labels": row.clone()}
        else:
            short = n * 3 // 5
            row, mask = torch.full((2, n), pad), torch.zeros((2, n), dtype = torch.long)
            for b, s in enumerate((n, short)):
                sl = slice(0, s) if kind == "right" else slice(n - s, n)
                row[b, sl], mask[b, sl] = torch.tensor(ids[i * 37 + b * 101:][:s]), 1
            batch = {"input_ids": row, "attention_mask": mask, "labels": row.masked_fill(mask == 0, -100)}
        assert batch["input_ids"].shape[1] == n
        if "4b" in a.model.lower():   # the vision classes ask for it in training: 0 = text
            batch["token_type_ids"] = torch.zeros_like(batch["input_ids"])
        batch = {k: v.to(dev) for k, v in batch.items()}
        model.zero_grad(set_to_none = True)
        t, before = time.perf_counter(), len(res["flex_lengths"])
        with torch.autocast(dev, dtype = torch.bfloat16, enabled = not a.float32):
            loss = model(**batch).loss
        loss.backward()
        vec = torch.cat([p.grad.detach().float().flatten().cpu() if p.grad is not None else torch.zeros(p.numel()) for _, p in lora])
        res["rows"].append({"batch": spec, "loss": float(loss.detach()), "gnorm": float(vec.norm()), "finite": bool(torch.isfinite(vec).all()),
                            "s": round(time.perf_counter() - t, 2), "flex": sorted(set(res["flex_lengths"][before:])),
                            "flex_calls": len(res["flex_lengths"]) - before})
        grads.append(vec)
        print(res["rows"][-1], flush = True)
        dump()
    res["flex_lengths"] = sorted(set(res["flex_lengths"]))
    try:
        from unsloth_zoo.rocm_flex_static import ROCM_FLEX_STATIC_STATS
        res["static_stats"] = dict(ROCM_FLEX_STATIC_STATS)
        from torch._dynamo.utils import counters
        res["graphs"] = dict(counters.get("stats", {})).get("unique_graphs", 0)
    except Exception as e:  # noqa: BLE001
        res["static_stats"] = repr(e)
    torch.save(torch.stack(grads), a.out + ".pt")
    res["ok"] = True
except Exception as e:  # noqa: BLE001
    res["error"], res["traceback"] = f"{type(e).__name__}: {str(e)[:800]}", traceback.format_exc()[-5000:]
    traceback.print_exc()
dump()
sys.stdout.flush()
sys.exit(0 if res["ok"] else 1)
