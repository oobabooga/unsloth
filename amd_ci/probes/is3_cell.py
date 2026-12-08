#!/usr/bin/env python3
"""unsloth#22051 repro / bisect cell. One process = one variant.

--mode train  : Qwen3-0.6B bf16 LoRA SFT like the report (bsz 4, GA 8, synthetic 200-450 token chats).
                Per micro-batch, without any host sync inside backward: amax |grad| of every LoRA grad hook
                and of the layer-27 gate_proj lora_A grad; per step: bad micro-batches (non-finite or > BAD_AMAX),
                logged grad_norm. Writes JSON to --out after every step (a page fault kills the process).
--mode stress : the loss path alone. Random hidden [B, L, 1024] + a frozen [151936, 1024] head, labels with
                -100 padding, L varying 200..450; after every iteration the caching allocator's free blocks are
                refilled with NaN (sentinel), then unsloth_fused_ce_loss forward + backward; grad vs an fp32
                torch reference. Any read of uninitialized / freed memory shows as NaN or a large error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default = "train", choices = ("train", "stress", "sdpa"))
ap.add_argument("--out", required = True)
ap.add_argument("--drop", type = float, default = 0.05)
ap.add_argument("--steps", type = int, default = 30)
ap.add_argument("--iters", type = int, default = 200)
ap.add_argument("--gc", default = "unsloth")
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--max-length", type = int, default = 2048)
ap.add_argument("--sentinel", type = int, default = 1)
ap.add_argument("--plain", type = int, default = 0)
a = ap.parse_args()

BAD_AMAX = 1e4
if os.environ.get("IS3_DEBUG_AGENT") == "1":
    import importlib.util as _iu
    _spec = _iu.find_spec("_rocm_sdk_core")
    if _spec and _spec.submodule_search_locations:
        _lib = os.path.join(list(_spec.submodule_search_locations)[0], "lib", "librocm-debug-agent.so.2")
        if os.path.exists(_lib):
            os.environ["HSA_TOOLS_LIB"] = _lib
            os.environ.setdefault("ROCM_DEBUG_AGENT_OPTIONS", "--all")
            print("IS3 debug agent", _lib, flush = True)
res = {"mode": a.mode, "argv": sys.argv[1:], "env": {k: v for k, v in os.environ.items()
       if k.startswith(("UNSLOTH_", "HIP_", "AMD_", "PYTORCH_", "TORCH_", "HSA_", "CUDA_LAUNCH"))}}


def save():
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent = 1, default = str)
    os.replace(tmp, a.out)


def versions():
    import torch
    v = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda}
    try:
        p = torch.cuda.get_device_properties(0)
        v["device"] = torch.cuda.get_device_name(0)
        v["arch"] = getattr(p, "gcnArchName", None) or f"sm{p.major}{p.minor}"
    except Exception as e:  # noqa: BLE001
        v["device_error"] = repr(e)
    for m in ("triton", "transformers", "trl", "peft", "unsloth", "unsloth_zoo"):
        try:
            mod = __import__(m)
            v[m] = getattr(mod, "__version__", "?")
            v[m + "_file"] = getattr(mod, "__file__", "?")
        except Exception as e:  # noqa: BLE001
            v[m] = f"ERR {e!r}"[:200]
    return v


def synth_texts(tok, n = 300, seed = 3407):
    rng = random.Random(seed)
    letters = [chr(c) for c in range(0x0621, 0x064B)]
    out = []
    for i in range(n):
        target = rng.randint(200, 450)
        words = []
        while True:
            words.append("".join(rng.choice(letters) for _ in range(rng.randint(2, 7))))
            if len(words) % 16 == 0:
                msgs = [{"role": "user", "content": " ".join(words[: len(words) // 4])},
                        {"role": "assistant", "content": " ".join(words[len(words) // 4:])}]
                text = tok.apply_chat_template(msgs, tokenize = False)
                if len(tok(text)["input_ids"]) >= target:
                    break
        out.append(text)
    return out


def _install_side_stream_delay():
    """IS3_SIDE_SLEEP=<cycles>: before every copy issued on a non-default stream, spin that stream for <cycles>
    (torch.cuda._sleep). Widens any missing cross-stream ordering (reuse of a block a side-stream copy still
    reads or writes) so it shows on any GPU, not only where the hardware happens to lose the race."""
    import torch
    cycles = int(os.environ.get("IS3_SIDE_SLEEP", "0") or 0)
    if cycles <= 0 or not torch.cuda.is_available():
        return
    res["side_sleep"] = {"cycles": cycles, "hits": 0}

    def on_side():
        try:
            return torch.cuda.current_stream() != torch.cuda.default_stream()
        except Exception:  # noqa: BLE001
            return False
    orig_copy, orig_to = torch.Tensor.copy_, torch.Tensor.to

    def copy_(self, src, non_blocking = False):
        if on_side() and (self.is_cuda or getattr(src, "is_cuda", False)):
            torch.cuda._sleep(cycles)
            res["side_sleep"]["hits"] += 1
        return orig_copy(self, src, non_blocking)

    def to(self, *args, **kw):
        if self.is_cuda and on_side():
            torch.cuda._sleep(cycles)
            res["side_sleep"]["hits"] += 1
        return orig_to(self, *args, **kw)
    torch.Tensor.copy_, torch.Tensor.to = copy_, to


def train():
    if not a.plain:
        from unsloth import FastLanguageModel
    import torch
    _install_side_stream_delay()
    sdp = os.environ.get("IS3_SDP", "")
    if sdp:
        torch.backends.cuda.enable_flash_sdp(sdp == "flash")
        torch.backends.cuda.enable_mem_efficient_sdp(sdp == "efficient")
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(False)
        res["sdp"] = sdp
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback

    res["versions"] = versions()
    save()
    tms = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if a.plain:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype = torch.bfloat16).to("cuda")
        if a.gc != "false":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r = 16, lora_alpha = 32, lora_dropout = a.drop, target_modules = tms,
                                                 task_type = "CAUSAL_LM"))
    else:
        model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = 2048, load_in_4bit = False)
        ugc = {"unsloth": "unsloth", "true": True, "false": False}[a.gc]
        model = FastLanguageModel.get_peft_model(
            model, r = 16, lora_alpha = 32, lora_dropout = a.drop, target_modules = tms,
            use_gradient_checkpointing = ugc, random_state = 3407,
        )
    texts = synth_texts(tok)
    lens = [len(tok(t)["input_ids"]) for t in texts]
    res["data"] = {"n": len(texts), "min_tokens": min(lens), "max_tokens": max(lens), "mean": sum(lens) / len(lens)}
    ds = Dataset.from_dict({"text": texts})

    # Async per-micro-batch records: amax of every LoRA grad as it arrives (no host sync in backward).
    cur = {"vals": [], "l27": []}
    micro = []
    names = []
    for name, p in model.named_parameters():
        if p.requires_grad and "lora_" in name:
            names.append(name)
            is27 = "layers.27.mlp.gate_proj.lora_A" in name

            def hook(g, _is27 = is27):
                m = g.detach().abs().amax().float()
                cur["vals"].append(m)
                if _is27:
                    cur["l27"].append(m)
                return None
            p.register_hook(hook)
    res["n_lora_params"] = len(names)

    steps = []
    res["steps"] = steps

    class CB(TrainerCallback):
        def on_log(self, args, state, control, logs = None, **kw):
            if logs and "grad_norm" in logs and steps:
                steps[-1]["grad_norm"] = float(logs["grad_norm"])
                steps[-1]["loss_logged"] = float(logs.get("loss", float("nan")))
                save()

    args = SFTConfig(
        per_device_train_batch_size = 4, gradient_accumulation_steps = 8, max_steps = a.steps,
        learning_rate = 2e-4, bf16 = True, logging_steps = 1, dataset_text_field = "text",
        output_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "trainer_out"), report_to = "none",
        optim = "adamw_torch", save_strategy = "no", packing = False, max_length = a.max_length, seed = 3407,
        **({"gradient_checkpointing": a.gc != "false", "gradient_checkpointing_kwargs": {"use_reentrant": False}} if a.plain else {}),
    )
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = args, callbacks = [CB()])
    orig = tr.training_step

    def training_step(*args_, **kw):
        cur["vals"], cur["l27"] = [], []
        inputs = args_[1] if len(args_) > 1 else kw.get("inputs")
        shape = list(inputs["input_ids"].shape) if isinstance(inputs, dict) and "input_ids" in inputs else None
        loss = orig(*args_, **kw)
        vals = torch.stack(cur["vals"]).max() if cur["vals"] else None
        l27 = cur["l27"][0] if cur["l27"] else None
        micro.append((shape, loss.detach().float().reshape(()), vals, l27))
        return loss
    tr.training_step = training_step

    class StepCB(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            rows = []
            for shape, loss, vals, l27 in micro:
                rows.append({"shape": shape, "loss": float(loss),
                             "lora_amax": float(vals) if vals is not None else None,
                             "l27_amax": float(l27) if l27 is not None else None})
            micro.clear()
            bad = [i for i, r in enumerate(rows)
                   if r["lora_amax"] is None or not math.isfinite(r["lora_amax"]) or r["lora_amax"] > BAD_AMAX
                   or not math.isfinite(r["loss"])]
            steps.append({"step": state.global_step, "micro": rows, "bad_micro": bad, "t": time.time()})
            print(f"STEP {state.global_step} bad={bad} maxamax={max((r['lora_amax'] or 0) for r in rows):.3e}",
                  flush = True)
            save()
    tr.add_callback(StepCB())
    t0 = time.time()
    tr.train()
    res["train_s"] = time.time() - t0
    res["finished"] = True
    res["n_bad_steps"] = sum(1 for s in steps if s["bad_micro"] or not math.isfinite(s.get("grad_norm", 0.0))
                             or s.get("grad_norm", 0.0) > BAD_AMAX)
    try:
        import unsloth_zoo.fused_losses.fused_linear as fl
        res["fused_linear_calls"] = dict(fl.CALLS)
    except Exception as e:  # noqa: BLE001
        res["fused_linear_calls"] = repr(e)
    save()


def stress():
    import unsloth  # noqa: F401  (patches; also what the training path imports)
    import torch
    from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss

    res["versions"] = versions()
    dev = torch.device("cuda", 0)
    g = torch.Generator(device = "cpu").manual_seed(0)
    V, H = 151936, 1024
    W = (torch.randn(V, H, generator = g) * 0.02).to(dev, torch.bfloat16)
    rng = random.Random(0)
    rows = []
    res["iters"] = rows
    worst = 0.0
    for it in range(a.iters):
        B = 4
        L = rng.randint(200, 450)
        lens = [rng.randint(150, L) for _ in range(B)]
        lens[rng.randrange(B)] = L
        if a.sentinel:
            # Refill the allocator's free blocks with NaN so a read of freed / never-written memory is visible.
            free_b = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            chunks = []
            try:
                for sz in (1 << 28, 1 << 26, 1 << 24, 1 << 22, 1 << 20, 1 << 18):
                    while free_b > sz * 2:
                        chunks.append(torch.full((sz // 4,), float("nan"), device = dev, dtype = torch.float32))
                        free_b -= sz
            except torch.OutOfMemoryError:
                pass
            del chunks
        hs = (torch.randn(B, L, H, generator = g) * 1.0).to(dev, torch.bfloat16).requires_grad_(True)
        labels = torch.randint(0, V, (B, L), generator = g).to(dev)
        for b, n in enumerate(lens):
            labels[b, n:] = -100
        labels[:, : rng.randint(5, 40)] = -100
        n_items = (labels[:, 1:] != -100).sum()
        loss = unsloth_fused_ce_loss(trainer = None, hidden_states = hs, lm_head_weight = W, lm_head_bias = None,
                                     labels = labels, mask = None, n_items = n_items, scaling = None,
                                     target_gb = None, torch_compile = True, shift_labels = True)
        loss.backward()
        gh = hs.grad.float()
        # fp32 reference on the same bf16 inputs
        h32 = hs.detach().float().requires_grad_(True)
        t = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], 1)
        ref = torch.nn.functional.cross_entropy((h32 @ W.float().t()).view(-1, V), t.view(-1), ignore_index = -100,
                                                reduction = "sum") / n_items.float()
        ref.backward()
        gr = h32.grad
        err = float((gh - gr).abs().max() / gr.abs().max().clamp_min(1e-30))
        lerr = abs(float(loss) - float(ref)) / max(abs(float(ref)), 1e-30)
        finite = bool(torch.isfinite(gh).all())
        worst = max(worst, err if math.isfinite(err) else float("inf"))
        rows.append({"it": it, "L": L, "lens": lens, "n_items": int(n_items), "grad_rel_err": err, "loss_rel_err": lerr,
                     "finite": finite, "gh_amax": float(gh.abs().max())})
        if it % 20 == 0 or not finite or err > 0.05:
            print(f"IT {it} L={L} err={err:.3e} lerr={lerr:.3e} finite={finite}", flush = True)
            save()
        del hs, gh, h32, gr, loss, ref
    res["worst_grad_rel_err"] = worst
    res["n_bad"] = sum(1 for r in rows if not r["finite"] or r["grad_rel_err"] > 0.05 or r["loss_rel_err"] > 1e-2)
    try:
        import unsloth_zoo.fused_losses.fused_linear as fl
        res["fused_linear_calls"] = dict(fl.CALLS)
    except Exception as e:  # noqa: BLE001
        res["fused_linear_calls"] = repr(e)
    res["finished"] = True
    save()


def sdpa():
    """Per-segment causal SDPA (the packed-row path on ROCm) with Qwen3-0.6B shapes, forward + backward, no
    serialization; NaN sentinel in free blocks; checked against fp32 math per segment. IS3_SDP picks backend."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    res["versions"] = versions()
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cpu":
        a.sentinel = 0
    be = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "math": SDPBackend.MATH}[os.environ.get("IS3_SDP", "flash") or "flash"]
    H, KV, D = 16, 8, 128
    rng = random.Random(0)
    g = torch.Generator().manual_seed(0)
    rows = []
    res["iters"] = rows
    for it in range(a.iters):
        lens = [rng.randint(150, 520) for _ in range(rng.randint(3, 5))]
        T = sum(lens)
        if a.sentinel:
            free_b = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            chunks = []
            try:
                for sz in (1 << 26, 1 << 24, 1 << 22, 1 << 20, 1 << 18):
                    while free_b > sz * 2:
                        chunks.append(torch.full((sz // 2,), float("nan"), device = dev, dtype = torch.bfloat16))
                        free_b -= sz
            except torch.OutOfMemoryError:
                pass
            del chunks
        q = torch.randn(1, T, H, D, generator = g).to(dev, torch.bfloat16).transpose(1, 2).requires_grad_()
        k = torch.randn(1, T, KV, D, generator = g).to(dev, torch.bfloat16).transpose(1, 2).requires_grad_()
        v = torch.randn(1, T, KV, D, generator = g).to(dev, torch.bfloat16).transpose(1, 2).requires_grad_()
        go = torch.randn(1, H, T, D, generator = g).to(dev, torch.bfloat16)
        outs, s = [], 0
        with sdpa_kernel([be]):
            for n in lens:
                qs, ks, vs = (x[:, :, s:s + n] for x in (q, k, v))
                outs.append(F.scaled_dot_product_attention(qs, ks, vs, is_causal = True, enable_gqa = True))
                s += n
            out = torch.cat(outs, 2)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), go)
        # fp32 reference
        q32, k32, v32 = (x.detach().float().requires_grad_() for x in (q, k, v))
        ro, s = [], 0
        for n in lens:
            qs, ks, vs = (x[:, :, s:s + n] for x in (q32, k32, v32))
            ro.append(F.scaled_dot_product_attention(qs, ks.repeat_interleave(H // KV, 1), vs.repeat_interleave(H // KV, 1),
                                                     is_causal = True))
            s += n
        rout = torch.cat(ro, 2)
        rq, rk, rv = torch.autograd.grad(rout, (q32, k32, v32), go.float())
        errs = {}
        for name, got, want in (("out", out, rout), ("dq", dq, rq), ("dk", dk, rk), ("dv", dv, rv)):
            got = got.float()
            errs[name] = float((got - want).abs().max() / want.abs().max().clamp_min(1e-6)) \
                if bool(torch.isfinite(got).all()) else float("inf")
        rows.append({"it": it, "lens": lens, **errs})
        if it % 20 == 0 or max(errs.values()) > 0.1:
            print(f"IT {it} lens={lens} {errs}", flush = True)
            save()
        del q, k, v, go, out, dq, dk, dv, q32, k32, v32, rout, rq, rk, rv, outs, ro
    res["n_bad"] = sum(1 for r in rows if max(r[x] for x in ("out", "dq", "dk", "dv")) > 0.1)
    res["worst_grad_rel_err"] = max(max(r[x] for x in ("out", "dq", "dk", "dv")) for r in rows)
    res["finished"] = True
    save()


try:
    {"train": train, "stress": stress, "sdpa": sdpa}[a.mode]()
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {e}"[:2000]
    res["traceback"] = traceback.format_exc()[-6000:]
    save()
    raise
