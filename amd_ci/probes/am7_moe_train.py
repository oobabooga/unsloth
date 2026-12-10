#!/usr/bin/env python3
"""One tiny gpt-oss training arm at the zoo state on PYTHONPATH (zoo PR 3549 check: bf16 residual of bnb 4-bit experts).
Cases: gptoss:4bit | gptoss:16bit (full model, Unsloth LoRA + gradient checkpointing) and direct:4bit (the bnb 4-bit
experts module alone, torch_native_forward). A third field `fp32res` sets UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL=1.
Records losses, step-0 grad norm, and every experts forward seen in training: class module, input and output dtypes.
usage: am7_moe_train.py --case gptoss:4bit --out X.json [--steps 6]"""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--case", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 6)
args = ap.parse_args()
parts = args.case.split(":")
if "fp32res" in parts:
    os.environ["UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL"] = "1"
else:
    os.environ.pop("UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL", None)
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
rec = {"case": args.case, "stage": "start", "fp32res_env": os.environ.get("UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL")}


def dump():
    with open(args.out, "w", encoding = "utf-8") as f:
        json.dump(rec, f, indent = 1, default = str)


seen = {}


def hook(mod, inp, out):
    if not mod.training:
        return
    x = inp[0] if inp else None
    bnb = "bnb" if isinstance(getattr(mod, "gate_up_projs", None), __import__("torch").nn.ModuleList) else "dense"
    key = f"{type(mod).__module__}.{type(mod).__qualname__}:{bnb}|in={getattr(x, 'dtype', None)}|out={getattr(out, 'dtype', None)}"
    seen[key] = seen.get(key, 0) + 1


MODELS = {"gptoss": "trl-internal-testing/tiny-GptOssForCausalLM"}
try:
    name, load = parts[0], parts[1]
    if name != "direct":
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel
    import torch, unsloth_zoo, transformers
    rec["unsloth_zoo_file"] = unsloth_zoo.__file__
    rec["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                       "transformers": transformers.__version__}
    rec["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    rec["stage"] = "imported"; dump()
    torch.manual_seed(0)
    t0 = time.time()
    g = torch.Generator().manual_seed(1)
    losses, gnorm = [], None
    if name == "direct":
        import bitsandbytes as bnb, peft
        rec["versions"]["bitsandbytes"] = bnb.__version__
        from unsloth_zoo.temporary_patches.gpt_oss import GptOssExpertsBnb4bit, torch_native_forward
        DT, E, TOP_K, H, I = torch.bfloat16, 8, 4, 256, 192

        def lin4(i, o, seed):
            gg = torch.Generator().manual_seed(seed)
            lin = bnb.nn.Linear4bit(i, o, bias = True, compute_dtype = DT, quant_type = "nf4", quant_storage = torch.uint8)
            lin.weight = bnb.nn.Params4bit((torch.randn(o, i, generator = gg) * 0.02 * (1 + seed % 5)).to(DT),
                                           requires_grad = False, quant_type = "nf4", blocksize = 64)
            lin.bias = torch.nn.Parameter((torch.randn(o, generator = gg) * 0.1).to(DT), requires_grad = False)
            return lin.cuda()

        class _Experts(torch.nn.Module):
            _grouped_bnb4bit_ready = GptOssExpertsBnb4bit._grouped_bnb4bit_ready
            _forward_grouped_bnb4bit = GptOssExpertsBnb4bit._forward_grouped_bnb4bit
            forward = torch_native_forward

            def __init__(self):
                super().__init__()
                self.gate_up_projs = torch.nn.ModuleList([lin4(H, 2 * I, e) for e in range(E)])
                self.down_projs = torch.nn.ModuleList([lin4(I, H, 100 + e) for e in range(E)])
                self.hidden_size, self.alpha, self.limit = H, 1.702, 7.0

        ex = _Experts()
        ex = peft.inject_adapter_in_model(peft.LoraConfig(r = 16, lora_alpha = 32, lora_dropout = 0.0,
                                                          target_modules = r".*(gate_up_projs|down_projs)\.\d+"), ex)
        for n, p in ex.named_parameters():
            if "lora_" in n:
                p.data = (torch.randn(p.shape, generator = g) * 0.05).to(p.device, p.dtype)
        ex.train()
        ex.register_forward_hook(hook)
        params = [p for p in ex.parameters() if p.requires_grad]
        T = 96
        x = torch.randn(1, T, H, generator = g).to("cuda", DT)
        logits = torch.randn(T, E, generator = g)
        vals, idx = logits.topk(TOP_K, dim = -1)
        w = torch.zeros(T, E).scatter_(1, idx, vals.softmax(-1)).cuda().to(DT)
        idx = idx.cuda()
        target = torch.randn(1, T, H, generator = g).cuda() * 0.1
        opt = torch.optim.SGD(params, lr = 0.05)
        for step in range(args.steps):
            out = ex(x, idx, w)
            loss = (out.float() - target).square().mean()
            loss.backward()
            if step == 0:
                gnorm = float(torch.sqrt(sum((p.grad.float() ** 2).sum().cpu() for p in params if p.grad is not None)))
            opt.step(); opt.zero_grad(set_to_none = True)
            losses.append(float(loss))
    else:
        model, tok = FastLanguageModel.from_pretrained(MODELS[name], max_seq_length = 256, load_in_4bit = load == "4bit",
                                                       dtype = torch.bfloat16)
        model = FastLanguageModel.get_peft_model(
            model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = "unsloth", random_state = 0)
        n_hooks = 0
        for m in model.modules():
            if type(m).__name__ == "GptOssExperts" or type(m).__qualname__ == "GptOssExperts":
                m.register_forward_hook(hook); n_hooks += 1
        rec["experts_hooked"] = n_hooks
        rec["stage"] = "loaded"; dump()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
        vocab = getattr(model.config, "vocab_size", 1000) or 1000
        dev = model.get_input_embeddings().weight.device
        model.train()
        for step in range(args.steps):
            ids = torch.randint(3, min(vocab, 30000), (2, 128), generator = g).to(dev)
            out = model(input_ids = ids, labels = ids)
            out.loss.backward()
            if step == 0:
                gnorm = float(torch.sqrt(sum((p.grad.float() ** 2).sum().cpu() for p in model.parameters()
                                             if p.grad is not None)))
            opt.step(); opt.zero_grad(set_to_none = True)
            losses.append(float(out.loss))
    rec.update(losses = losses, grad_norm_step0 = gnorm, secs = round(time.time() - t0, 1), experts_seen = seen,
               finite = all(x == x and abs(x) < 1e6 for x in losses) and gnorm == gnorm, ok = True, stage = "done")
except Exception as e:  # noqa: BLE001
    rec.update(ok = False, error = f"{type(e).__name__}: {e}"[:800], where = traceback.format_exc()[-3000:], experts_seen = seen)
dump()
sys.exit(0 if rec.get("ok") else 1)
