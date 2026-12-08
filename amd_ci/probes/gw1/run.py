"""G949 arm: packed GGUF LoRA, frozen base on the packed (dequant + 16-bit GEMM) path or the rotated int8 W8A8 path.

--arm packed: UNSLOTH_GGUF_LORA_INT8=0; int8: =1; auto: unset (the shipped default rule).
--acc: accuracy pass instead of training: per-ggml-type weight error of the int8 codes vs the GGUF dequantized
16-bit weight, then logits of the same batches with the packed path and with int8 (KLD, top-1 agreement, NLL).
Training records per-step time (synchronised), losses, peak memory and the int8 kernel call counters."""
import argparse, json, math, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required = True, choices = ["packed", "int8", "auto"])
ap.add_argument("--model", default = "unsloth/gemma-4-E2B-it-GGUF")
ap.add_argument("--file", default = "gemma-4-E2B-it-Q4_K_M.gguf")
ap.add_argument("--steps", type = int, default = 30)
ap.add_argument("--bs", type = int, default = 2)
ap.add_argument("--seq", type = int, default = 2048)
ap.add_argument("--acc", action = "store_true")
ap.add_argument("--out", required = True)
a = ap.parse_args()
if a.arm == "auto":
    os.environ.pop("UNSLOTH_GGUF_LORA_INT8", None)
else:
    os.environ["UNSLOTH_GGUF_LORA_INT8"] = "1" if a.arm == "int8" else "0"
os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import unsloth.models.gguf_packed as gp  # noqa: E402
from unsloth.kernels import int8_lora as IL  # noqa: E402

if os.environ.get("G949_FORCE_INT8_SUPPORTED") == "1":
    # Measurement only (AMD gfx1151, where Unsloth refuses the int8 base for users): skip the device gate.
    _orig_supported = IL.int8_lora_supported
    IL.int8_lora_supported = lambda device: None
res = {"arm": a.arm, "model": a.model, "file": a.file, "device": torch.cuda.get_device_name(),
       "cap": list(torch.cuda.get_device_capability()), "torch": torch.__version__, "bs": a.bs, "seq": a.seq}
fp16 = not torch.cuda.is_bf16_supported()
dtype = torch.float16 if fp16 else torch.bfloat16
torch.manual_seed(0)
t0 = time.time()
model, tok = FastLanguageModel.from_pretrained(a.model, gguf_file = a.file, gguf_packed = True,
                                               max_seq_length = a.seq, dtype = dtype)
res["load_s"] = time.time() - t0
model = FastLanguageModel.get_peft_model(
    model, r = 16, lora_alpha = 16, lora_dropout = 0,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing = "unsloth", random_state = 3407)
torch.cuda.synchronize()
res["alloc_after_peft_gb"] = torch.cuda.memory_allocated() / 1e9
bases = [m for m in model.modules() if isinstance(m, gp.UnslothGGUFLinear)]
res["n_packed"] = len(bases)
res["n_int8"] = sum(1 for m in bases if m.__dict__.get("_unsloth_gguf_int8_ok") is True)
res["types"] = {}
for m in bases:
    res["types"][m.ggml_type_name] = res["types"].get(m.ggml_type_name, 0) + 1
print("SETUP", json.dumps(res), flush = True)
if a.arm == "int8" and res["n_int8"] == 0:
    json.dump(res, open(a.out, "w"), indent = 1)
    raise SystemExit("VOID: int8 arm has no int8 layer")
if a.arm == "packed" and res["n_int8"]:
    raise SystemExit("VOID: packed arm has int8 layers")

from datasets import load_dataset  # noqa: E402
ds = load_dataset("yahma/alpaca-cleaned", split = "train")
nseq = (a.steps * a.bs + 8) if not a.acc else 4
need = nseq * a.seq
ids = []
for r in ds:
    ids.extend(tok(r["instruction"] + "\n" + r["input"] + "\n" + r["output"] + tok.eos_token)["input_ids"])
    if len(ids) >= need:
        break
data = torch.tensor(ids[:need]).view(-1, a.seq)


def logits_of(batch):
    out = model(input_ids = batch.cuda(), attention_mask = torch.ones_like(batch).cuda())
    return out.logits


if a.acc:
    # 1) weight error per ggml type: int8 codes vs the GGUF dequantized weight (what the packed path multiplies).
    per = {}
    with torch.no_grad():
        for m in bases:
            if m.__dict__.get("_unsloth_gguf_int8_ok") is not True:
                continue
            w = m.dequantize_weight(torch.float32)
            codes = m.__dict__.get("_unsloth_gguf_int8_codes")
            wq, ws = (codes[2], codes[3]) if codes is not None else IL.quantize_weight(w)
            wr = IL.dequantize_weight(wq, ws, torch.float32)
            err = (wr - w)
            d = per.setdefault(m.ggml_type_name, {"n": 0, "se": 0.0, "ss": 0.0, "max_rel_row": 0.0})
            d["n"] += 1
            d["se"] += float(err.double().pow(2).sum())
            d["ss"] += float(w.double().pow(2).sum())
            row_rel = (err.abs().amax(1) / w.abs().amax(1).clamp_min(1e-30)).max()
            d["max_rel_row"] = max(d["max_rel_row"], float(row_rel))
            del w, wr, err
    res["weight_err"] = {k: {"layers": v["n"], "rel_rms": math.sqrt(v["se"] / max(v["ss"], 1e-30)),
                             "max_abs_over_row_absmax": v["max_rel_row"]} for k, v in per.items()}
    print("WEIGHT_ERR", json.dumps(res["weight_err"]), flush = True)
    # 2) logits: packed vs int8 on the same batches, eval of a model in training mode (the int8 path is a training
    # path), one seq of >= 2048 rows per call (the eager int8 row floor).
    model.train()
    batches = [data[i:i + 1] for i in range(data.shape[0])]
    ref = []
    os.environ["UNSLOTH_GGUF_LORA_INT8"] = "0"
    gp.prepare_gguf_int8(model)
    IL.reset_int8_lora_stats()
    with torch.no_grad():
        for b in batches:
            ref.append(logits_of(b).float().log_softmax(-1).to(torch.float16).cpu())
    res["packed_pass_int8_fwd"] = IL.INT8_LORA_STATS["fwd"]
    os.environ["UNSLOTH_GGUF_LORA_INT8"] = "1"
    n_again = gp.prepare_gguf_int8(model)
    IL.reset_int8_lora_stats()
    kl, top1, nll_p, nll_i, ntok, klmax = 0.0, 0, 0.0, 0.0, 0, 0.0
    with torch.no_grad():
        for b, lp_ref in zip(batches, ref):
            lp = logits_of(b).float().log_softmax(-1)
            lr = lp_ref.cuda().float()
            k = (lr.exp() * (lr - lp)).sum(-1)[:, :-1]
            kl += float(k.sum()); klmax = max(klmax, float(k.max()))
            top1 += int((lr.argmax(-1) == lp.argmax(-1))[:, :-1].sum())
            tgt = b[:, 1:].cuda()
            nll_p += float(-lr[:, :-1].gather(-1, tgt[..., None]).sum())
            nll_i += float(-lp[:, :-1].gather(-1, tgt[..., None]).sum())
            ntok += tgt.numel()
            del lp, lr
    res["int8_pass_int8_fwd"] = IL.INT8_LORA_STATS["fwd"]
    res["int8_layers_second_prepare"] = n_again
    res["kld_mean"] = kl / ntok
    res["kld_max_token"] = klmax
    res["top1_agree"] = top1 / ntok
    res["nll_packed"] = nll_p / ntok
    res["nll_int8"] = nll_i / ntok
    res["tokens"] = ntok
    res["ok"] = res["packed_pass_int8_fwd"] == 0 and res["int8_pass_int8_fwd"] > 0
    print("ACC", json.dumps({k: res[k] for k in ("kld_mean", "kld_max_token", "top1_agree", "nll_packed", "nll_int8",
                                                 "tokens", "packed_pass_int8_fwd", "int8_pass_int8_fwd")}), flush = True)
    json.dump(res, open(a.out, "w"), indent = 1)
    sys.exit(0)

from transformers import Trainer, TrainingArguments, TrainerCallback  # noqa: E402
train_ds = [{"input_ids": r, "labels": r, "attention_mask": torch.ones_like(r)} for r in data]


class Timer(TrainerCallback):
    def __init__(self):
        self.steps, self.t = [], None

    def on_step_begin(self, *x, **k):
        torch.cuda.synchronize(); self.t = time.perf_counter()

    def on_step_end(self, *x, **k):
        torch.cuda.synchronize(); self.steps.append(time.perf_counter() - self.t)


timer = Timer()
targs = TrainingArguments(output_dir = f"tr_{a.arm}_{os.getpid()}", per_device_train_batch_size = a.bs,
                          max_steps = a.steps, learning_rate = 2e-4, lr_scheduler_type = "constant", warmup_steps = 0,
                          logging_steps = 1, optim = "adamw_torch", max_grad_norm = 1.0, fp16 = fp16, bf16 = not fp16,
                          seed = 0, report_to = "none", save_strategy = "no", dataloader_num_workers = 0,
                          remove_unused_columns = False)
IL.reset_int8_lora_stats()
trainer = Trainer(model = model, args = targs, train_dataset = train_ds, callbacks = [timer])
torch.cuda.reset_peak_memory_stats()
trainer.train()
res["loss"] = [h["loss"] for h in trainer.state.log_history if "loss" in h]
st = sorted(timer.steps[3:]) or sorted(timer.steps)
res["step_s_median"] = st[len(st) // 2]
res["step_s_all"] = timer.steps
res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
res["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
res["int8_stats"] = dict(IL.INT8_LORA_STATS)
res["n_int8_after"] = sum(1 for m in bases if m.__dict__.get("_unsloth_gguf_int8_ok") is True)
res["ok"] = True
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "step_s_all"}), flush = True)
json.dump(res, open(a.out, "w"), indent = 1)
