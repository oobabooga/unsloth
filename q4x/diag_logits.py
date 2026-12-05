"""Whole-model logits: stock transformers CPU fp32 reference vs Unsloth GPU (eval after load, and
train mode after get_peft_model with zero LoRA B, which is the training forward).

usage: diag_logits.py ref MODEL_DIR OUT.pt
       diag_logits.py arm NAME MODEL_DIR REF.pt OUT.json
"""
import json
import os
import sys

import torch

torch.set_num_threads(8)


def ids_for(model_dir):
    from transformers import AutoTokenizer
    tdir = os.path.join(model_dir, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tdir if os.path.isdir(tdir) else model_dir)
    text = ("The quick brown fox jumps over the lazy dog. " * 6) + "In 1905 Einstein published four papers that"
    return tok(text, return_tensors = "pt").input_ids[:, :96]


def load_stock(model_dir, dtype):
    import transformers
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    arch = cfg.get("architectures", ["AutoModelForCausalLM"])[0]
    cls = getattr(transformers, arch, None) or transformers.AutoModelForCausalLM
    return cls.from_pretrained(model_dir, dtype = dtype)


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def main():
    mode = sys.argv[1]
    if mode == "ref":
        model_dir, out = sys.argv[2], sys.argv[3]
        ids = ids_for(model_dir)
        m = load_stock(model_dir, torch.float32).eval()
        with torch.no_grad():
            lg = m(input_ids = ids).logits.float()
        torch.save({"ids": ids, "logits": lg}, out)
        print("REF", tuple(lg.shape))
        return
    name, model_dir, ref_path, out = sys.argv[2:6]
    import unsloth  # noqa: F401
    from unsloth import FastModel
    import unsloth_zoo
    R = torch.load(ref_path)
    ids = R["ids"].cuda()
    model, tok = FastModel.from_pretrained(model_dir, load_in_4bit = False, max_seq_length = 256)
    res = {"zoo": unsloth_zoo.__file__, "unsloth": unsloth.__file__,
           "block_compile": os.environ.get("UNSLOTH_BLOCK_COMPILE"), "class": type(model).__name__}
    model.eval()
    with torch.no_grad():
        lg = model(input_ids = ids).logits
    try:
        res["eval_rel"] = rel(lg, R["logits"])
        res["eval_top1_agree"] = float((lg.float().cpu().argmax(-1) == R["logits"].argmax(-1)).float().mean())
    except Exception as e:
        res["eval_rel"] = f"lazy logits: {type(lg).__name__} {e}"
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 8, lora_dropout = 0.0,
                                     target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
    model.train()
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    with torch.no_grad():
        out_t = model(input_ids = ids)
    lg = out_t.logits
    try:
        res["train_rel"] = rel(lg, R["logits"])
        res["train_top1_agree"] = float((lg.float().cpu().argmax(-1) == R["logits"].argmax(-1)).float().mean())
    except Exception as e:
        res["train_rel"] = f"lazy logits: {type(lg).__name__} {e}"
    # Grad-enabled training forward + backward: the path compiled blocks take during training.
    try:
        out_g = model(input_ids = ids, labels = ids)
        out_g.loss.backward()
        res["grad_loss"] = float(out_g.loss)
        lg = out_g.logits
        res["grad_rel"] = rel(lg.detach(), R["logits"])
        res["grad_top1_agree"] = float((lg.detach().float().cpu().argmax(-1) == R["logits"].argmax(-1)).float().mean())
    except Exception as e:
        res["grad_rel"] = f"{type(e).__name__}: {str(e)[:300]}"
    try:
        import torch.nn.functional as F
        lr = R["logits"][0, :-1].float()
        res["ref_loss"] = float(F.cross_entropy(lr, R["ids"][0, 1:]))
    except Exception as e:
        res["ref_loss"] = str(e)
    try:
        from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc
        res["conv_stats"] = dict(gcc.GDN_CAUSAL_CONV1D_STATS)
    except Exception as e:
        res["conv_stats"] = str(e)
    try:
        from unsloth.models import _block_compile as bc
        res["block_stats"] = dict(bc._GDN_STATS)
    except Exception as e:
        res["block_stats"] = str(e)
    json.dump(res, open(out, "w"), indent = 1, default = str)
    print(name, "RESULT", json.dumps(res, default = str))


if __name__ == "__main__":
    main()
