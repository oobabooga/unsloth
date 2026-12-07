#!/usr/bin/env python3
"""AW12 G917 / G918 diagnostics. Observes only; JSON via --out.

G917 cases (greedy decode, use_cache True vs False, logits per step):
  tiny_gguf        tiny random Qwen4-exp GGUF (built from the checkout's tests helpers), unsloth packed load
  tiny_gguf_train  same + LoRA 6 steps lr 1e-2 (the AW11 ggufauto cell), offload_layers=auto
  tiny_hf          the same weights (dequantized) in transformers' Qwen4ExpForCausalLM, --dtype bf16/fp16/fp32
  q3_gguf / q35_gguf   unsloth/Qwen3-0.6B-GGUF / unsloth/Qwen3.5-0.8B-GGUF Q8_0 via FastLanguageModel
  q3_hf / q35_hf       unsloth/Qwen3-0.6B / unsloth/Qwen3.5-0.8B safetensors via FastLanguageModel (--dtype)
For each: nocache greedy sequence S + its logits; cached decode forced along S (raw logits); full-sequence forward
over S without cache; free cached greedy tokens. Gap = max |logit diff| per step.
G918 case moe: tiny Qwen3-MoE LoRA SFT under compile, --variant default|dense|customop|nocompile, --seq, --steps.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback

p = argparse.ArgumentParser()
p.add_argument("--case", required = True)
p.add_argument("--out", required = True)
p.add_argument("--checkout", default = None)
p.add_argument("--workdir", default = None)
p.add_argument("--dtype", default = "auto")
p.add_argument("--new", type = int, default = 24)
p.add_argument("--variant", default = "default")
p.add_argument("--seq", type = int, default = 512)
p.add_argument("--steps", type = int, default = 12)
p.add_argument("--model", default = "unsloth/Qwen3-0.6B")
args = p.parse_args()
res: dict = {"case": args.case, "argv": sys.argv[1:], "stage": "import"}
WORK = args.workdir or os.path.dirname(os.path.abspath(args.out))


def dump():
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok = True)
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1, default = str)


def stage(n):
    res["stage"] = n
    dump()


def versions():
    import torch, transformers
    v = dict(torch = torch.__version__, hip = torch.version.hip, transformers = transformers.__version__, platform = sys.platform)
    try:
        import unsloth, unsloth_zoo
        v.update(unsloth = unsloth.__version__, unsloth_file = unsloth.__file__, zoo_file = unsloth_zoo.__file__)
    except Exception as e:  # noqa: BLE001
        v["unsloth_error"] = repr(e)[:300]
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        v["gpu"], v["arch"] = pr.name, getattr(pr, "gcnArchName", None)
        v["bf16"] = torch.cuda.is_bf16_supported()
    res["versions"] = v


def pick_dtype():
    import torch
    if args.dtype == "fp32":
        return torch.float32
    if args.dtype == "fp16":
        return torch.float16
    if args.dtype == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def compare(model, ids, n, label):
    """Gap between cached and uncached decode, logits per step."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    L = ids.shape[1]
    am = torch.ones_like(ids)
    out = {"prompt_len": L}

    def gen(uc, force = None):
        kw = dict(input_ids = ids, attention_mask = am, max_new_tokens = n, min_new_tokens = n, do_sample = False,
                  use_cache = uc, output_logits = True, return_dict_in_generate = True)
        if force is not None:
            class Force(LogitsProcessor):
                def __call__(self, input_ids, scores):
                    t = input_ids.shape[1] - L
                    s = torch.full_like(scores, -float("inf"))
                    s[:, force[t]] = 0
                    return s
            kw["logits_processor"] = LogitsProcessorList([Force()])
        with torch.no_grad():
            g = model.generate(**kw)
        return g.sequences[0, L:].tolist(), torch.stack([x[0].float() for x in g.logits])

    seq_nc, lg_nc = gen(False)
    out["tokens_nocache"] = seq_nc
    try:
        seq_c, lg_cf = gen(True, force = seq_nc)
        out["forced_ok"] = seq_c == seq_nc
    except Exception as e:  # noqa: BLE001
        out["forced_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        lg_cf = None
    free_c, lg_cfree = gen(True)
    out["tokens_cache"] = free_c
    out["first_mismatch"] = next((i for i, (x, y) in enumerate(zip(seq_nc, free_c)) if x != y), None)
    # Manual teacher-forced cached loop (independent of generate's processors).
    try:
        full = torch.cat([ids, torch.tensor([seq_nc], device = ids.device)], 1)
        with torch.no_grad():
            lg_full = model(input_ids = full, use_cache = False).logits[0, L - 1:-1].float()
            o = model(input_ids = ids, use_cache = True)
            pkv = o.past_key_values
            man = [o.logits[0, -1].float()]
            for t in range(n - 1):
                o = model(input_ids = full[:, L + t:L + t + 1], past_key_values = pkv, use_cache = True,
                          attention_mask = torch.ones(1, L + t + 1, dtype = am.dtype, device = am.device))
                pkv = o.past_key_values
                man.append(o.logits[0, -1].float())
            lg_man = torch.stack(man)
    except Exception as e:  # noqa: BLE001
        out["manual_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        lg_full = lg_man = None
    top2 = lg_nc.topk(2, -1).values
    margin = (top2[:, 0] - top2[:, 1])
    out["margin"] = [round(float(x), 5) for x in margin]
    out["scale"] = round(float(lg_nc.abs().max()), 4)

    def gap(a, b):
        if a is None or b is None:
            return None
        d = (a - b).abs().amax(-1)
        return {"per_step": [round(float(x), 5) for x in d], "max": round(float(d.max()), 5),
                "median": round(float(d.median()), 5),
                "argmax_agree": [bool(x) for x in (a.argmax(-1) == b.argmax(-1))]}
    out["gap_cache_forced_vs_nocache"] = gap(lg_cf, lg_nc)
    out["gap_manual_cache_vs_nocache"] = gap(lg_man, lg_nc)
    out["gap_full_vs_nocache"] = gap(lg_full, lg_nc)
    out["gap_manual_cache_vs_full"] = gap(lg_man, lg_full)
    if out["first_mismatch"] is not None:
        i = out["first_mismatch"]
        out["margin_at_mismatch"] = out["margin"][i]
    res.setdefault("compare", {})[label] = out
    dump()
    return out


def tiny_build():
    import torch
    sys.path.insert(0, os.path.join(args.checkout, "tests"))
    import test_gguf_packed_qwen4exp as T
    from pathlib import Path
    work = Path(WORK) / "q4x_gguf"
    work.mkdir(parents = True, exist_ok = True)
    config, model0, state, tensors = T._build()
    kv, _ = T._metadata(config, model0)
    kv = dict(kv)
    tokens = list(kv["tokenizer.ggml.tokens"][1])
    tokens[3:6] = ["a", "b", "ab"]
    kv["tokenizer.ggml.tokens"] = ("astr", tokens)
    kv["tokenizer.ggml.merges"] = ("astr", ["a b"])
    paths = T._write_split(work, kv, tensors)
    return T, config, model0, state, work, paths


def case_tiny_hf():
    import torch
    import unsloth  # noqa: F401  (same patches as the GGUF arm)
    versions()
    stage("build")
    T, config, model0, state, work, paths = tiny_build()
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    m = Qwen4ExpForCausalLM(config)
    missing = m.load_state_dict(state, strict = False)
    res["load_missing"] = [list(missing.missing_keys)[:10], list(missing.unexpected_keys)[:10]]
    dt = pick_dtype()
    res["dtype"] = str(dt)
    m = m.to("cuda", dt).eval()
    m.generation_config.pad_token_id = 2
    ids = T._ids()[1:2, :12].to("cuda")
    stage("compare")
    compare(m, ids, args.new, "hf_" + str(dt).split(".")[-1])
    res["ok"] = True


def case_tiny_gguf(train):
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    versions()
    stage("build")
    T, config, model0, state, work, paths = tiny_build()
    stage("load")
    okw = {"offload_layers": "auto", "gguf_packed": True} if train else {}
    model, tok = FastLanguageModel.from_pretrained(str(work), gguf_file = os.path.basename(paths[0]), max_seq_length = 64, **okw)
    res["model_dtype"] = str(getattr(model, "dtype", None))
    ids = T._ids().to("cuda")
    if train:
        model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8,
                                                 target_modules = ["q_proj", "o_proj", "in_proj_qkv", "out_proj", "down_proj"],
                                                 random_state = 3407)
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr = 1e-2)
        model.train()
        losses = []
        for _ in range(6):
            loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(loss))
        res["losses"] = losses
    FastLanguageModel.for_inference(model)
    try:
        model.generation_config.pad_token_id = 2
    except Exception:  # noqa: BLE001
        pass
    stage("compare")
    compare(model, ids[1:2, :12], args.new, "gguf" + ("_trained" if train else ""))
    if not train:
        # The same loaded model in fp32 compute is not available for packed GGUF; also compare the dequantized HF reference
        # in fp32 on the same prompt (true answer) against this model's nocache logits.
        try:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
            ref = Qwen4ExpForCausalLM(config)
            ref.load_state_dict(state, strict = False)
            ref = ref.to("cuda", torch.float32).eval()
            prompt = ids[1:2, :12]
            seq = res["compare"]["gguf"]["tokens_nocache"]
            full = torch.cat([prompt, torch.tensor([seq], device = prompt.device)], 1)
            with torch.no_grad():
                a = ref(input_ids = full, use_cache = False).logits[0, 11:-1].float()
                b = model(input_ids = full, use_cache = False).logits[0, 11:-1].float()
            d = (a - b).abs().amax(-1)
            res["gguf_vs_fp32_ref_full"] = {"per_step": [round(float(x), 5) for x in d], "max": round(float(d.max()), 5)}
        except Exception as e:  # noqa: BLE001
            res["fp32_ref_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    res["ok"] = True


REAL = {"q3": ("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", "unsloth/Qwen3-0.6B"),
        "q35": ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf", "unsloth/Qwen3.5-0.8B")}
PROMPT = "The history of the Roman Empire began when"


def case_real(key, gguf):
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    versions()
    repo, fname, hf_repo = REAL[key]
    stage("load")
    if gguf:
        from huggingface_hub import hf_hub_download
        d = os.path.join(WORK, key + "_gguf")
        path = hf_hub_download(repo, fname, local_dir = d)
        model, tok = FastLanguageModel.from_pretrained(d, gguf_file = os.path.basename(path), max_seq_length = 256)
    else:
        dt = pick_dtype()
        model, tok = FastLanguageModel.from_pretrained(hf_repo, max_seq_length = 256, dtype = dt, load_in_4bit = False)
    res["model_dtype"] = str(getattr(model, "dtype", None))
    FastLanguageModel.for_inference(model)
    tk = getattr(tok, "tokenizer", tok)
    ids = tk(PROMPT, return_tensors = "pt").input_ids.to("cuda")
    try:
        model.generation_config.pad_token_id = tk.pad_token_id or tk.eos_token_id
    except Exception:  # noqa: BLE001
        pass
    stage("compare")
    compare(model, ids, args.new, key + ("_gguf" if gguf else "_hf_" + res["model_dtype"].split(".")[-1]))
    res["ok"] = True


def install_customop2():
    """In-graph varlen through a custom op whose fake kernel promises ROCm's logsumexp shape
    (num_seqs, heads, max_seqlen); the backward reuses the saved logsumexp (no recompute)."""
    import torch
    from torch import Tensor
    from unsloth.utils import hf_packed_attention as H
    aten = torch.ops.aten
    lse_rocm = torch.version.hip is not None

    @torch.library.custom_op("aw12::fav2", mutates_args = ())
    def fav2(q: Tensor, k: Tensor, v: Tensor, cu: Tensor, ms: int, scale: float, wl: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out, lse, rng, unused, _ = aten._flash_attention_forward(q, k, v, cu, cu, ms, ms, 0.0, False, False, scale = scale,
                                                                 window_size_left = wl, window_size_right = 0)
        return out, lse, rng.reshape(()).to(torch.int64).clone(), unused.reshape(()).to(torch.int64).clone() if unused.numel() == 1 else unused.new_zeros((), dtype = torch.int64)

    @fav2.register_fake
    def _(q, k, v, cu, ms, scale, wl):
        n = cu.shape[0] - 1
        lse = q.new_empty((n, q.shape[1], ms) if lse_rocm else (q.shape[1], q.shape[0]), dtype = torch.float32)
        return torch.empty_like(q), lse, q.new_empty((), dtype = torch.int64), q.new_empty((), dtype = torch.int64)

    @torch.library.custom_op("aw12::fav2_bwd", mutates_args = ())
    def fav2_bwd(g: Tensor, q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor, cu: Tensor, ms: int, scale: float,
                 wl: int, rng: Tensor, unused: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        dq, dk, dv = aten._flash_attention_backward(g.contiguous(), q, k, v, out, lse, cu, cu, ms, ms, 0.0, False, rng, unused,
                                                    scale = scale, window_size_left = wl, window_size_right = 0)
        return dq, dk, dv

    @fav2_bwd.register_fake
    def _(g, q, k, v, out, lse, cu, ms, scale, wl, rng, unused):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def setup(ctx, inputs, output):
        q, k, v, cu, ms, scale, wl = inputs
        out, lse, rng, unused = output
        ctx.save_for_backward(q, k, v, out, lse, cu, rng, unused)
        ctx.ms, ctx.scale, ctx.wl = ms, scale, wl

    def bwd(ctx, g, *_):
        q, k, v, out, lse, cu, rng, unused = ctx.saved_tensors
        dq, dk, dv = fav2_bwd(g, q, k, v, out, lse, cu, ctx.ms, ctx.scale, ctx.wl, rng, unused)
        return dq, dk, dv, None, None, None, None

    fav2.register_autograd(bwd, setup_context = setup)

    def flash_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window):
        q, k, v = (x[0].transpose(0, 1).contiguous() for x in (query, key, value))
        return fav2(q, k, v, cu_seqlens, max_seqlen, float(scale), -1 if window is None else window - 1)[0].unsqueeze(0)

    H._flash_varlen = flash_varlen
    H._varlen_in_graph_probe = lambda *a, **k: True
    # Eager dtype record for the fake (rng / unused dtypes on this build).
    try:
        q = torch.randn(16, 4, 64, device = "cuda", dtype = torch.bfloat16)
        kk = torch.randn(16, 2, 64, device = "cuda", dtype = torch.bfloat16)
        cu = torch.tensor([0, 7, 16], dtype = torch.int32, device = "cuda")
        r = aten._flash_attention_forward(q, kk, kk, cu, cu, 9, 9, 0.0, False, False, scale = 1.0, window_size_left = -1, window_size_right = 0)
        res["flash_varlen_dtypes"] = [str(x.dtype) for x in r] + [list(x.shape) for x in r]
    except Exception as e:  # noqa: BLE001
        res["flash_varlen_dtypes"] = repr(e)[:300]
    res["customop_installed"] = "v2"


def install_customop():
    import torch
    from torch import Tensor
    from unsloth.utils import hf_packed_attention as H
    aten = torch.ops.aten

    @torch.library.custom_op("aw12::fav", mutates_args = ())
    def fav(q: Tensor, k: Tensor, v: Tensor, cu: Tensor, ms: int, scale: float, wl: int) -> Tensor:
        return aten._flash_attention_forward(q, k, v, cu, cu, ms, ms, 0.0, False, False, scale = scale,
                                             window_size_left = wl, window_size_right = 0)[0]

    @fav.register_fake
    def _(q, k, v, cu, ms, scale, wl):
        return torch.empty_like(q)

    @torch.library.custom_op("aw12::fav_bwd", mutates_args = ())
    def fav_bwd(g: Tensor, q: Tensor, k: Tensor, v: Tensor, cu: Tensor, ms: int, scale: float, wl: int) -> tuple[Tensor, Tensor, Tensor]:
        out, lse, rng, unused, _ = aten._flash_attention_forward(q, k, v, cu, cu, ms, ms, 0.0, False, False, scale = scale,
                                                                 window_size_left = wl, window_size_right = 0)
        dq, dk, dv = aten._flash_attention_backward(g.contiguous(), q, k, v, out, lse, cu, cu, ms, ms, 0.0, False, rng, unused,
                                                    scale = scale, window_size_left = wl, window_size_right = 0)
        return dq, dk, dv

    @fav_bwd.register_fake
    def _(g, q, k, v, cu, ms, scale, wl):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def setup(ctx, inputs, output):
        q, k, v, cu, ms, scale, wl = inputs
        ctx.save_for_backward(q, k, v, cu)
        ctx.ms, ctx.scale, ctx.wl = ms, scale, wl

    def bwd(ctx, g):
        q, k, v, cu = ctx.saved_tensors
        dq, dk, dv = fav_bwd(g, q, k, v, cu, ctx.ms, ctx.scale, ctx.wl)
        return dq, dk, dv, None, None, None, None

    fav.register_autograd(bwd, setup_context = setup)

    def flash_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window):
        q, k, v = (x[0].transpose(0, 1).contiguous() for x in (query, key, value))
        return fav(q, k, v, cu_seqlens, max_seqlen, float(scale), -1 if window is None else window - 1).unsqueeze(0)

    H._flash_varlen = flash_varlen
    H._varlen_in_graph_probe = lambda *a, **k: True
    res["customop_installed"] = True


def meta_shapes():
    """Real vs fake output shapes of aten's flash varlen on this device (why the in-graph path is refused)."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    try:
        q = torch.randn(16, 4, 64, device = "cuda", dtype = pick_dtype())
        k = torch.randn(16, 2, 64, device = "cuda", dtype = pick_dtype())
        cu = torch.tensor([0, 7, 16], dtype = torch.int32, device = "cuda")
        a = (q, k, k, cu, cu, 9, 9, 0.0, False, False)
        kw = {"scale": 1.0, "window_size_left": -1, "window_size_right": 0}
        with torch.no_grad():
            real = torch.ops.aten._flash_attention_forward(*a, **kw)
            with FakeTensorMode() as mode:
                fake = torch.ops.aten._flash_attention_forward(*(mode.from_tensor(x) if torch.is_tensor(x) else x for x in a), **kw)
        res["flash_varlen_shapes"] = {"real": [list(x.shape) for x in real], "fake": [list(x.shape) for x in fake]}
    except Exception as e:  # noqa: BLE001
        res["flash_varlen_shapes"] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}


def case_moe():
    if args.variant == "nocompile":
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    import torch
    from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    from unsloth.utils import hf_packed_attention as H
    versions()
    meta_shapes()
    if args.variant == "dense":
        H._eager_varlen_rejects = lambda *a, **k: True
    elif args.variant == "customop":
        install_customop()
    elif args.variant == "customop2":
        install_customop2()
    dt = pick_dtype()
    stage("build")
    d = os.path.join(WORK, "tiny_moe")
    if not os.path.isfile(os.path.join(d, "config.json")):
        cfg = Qwen3MoeConfig(vocab_size = 151936, hidden_size = 256, intermediate_size = 512, moe_intermediate_size = 128,
                             num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64,
                             num_experts = 64, num_experts_per_tok = 4, max_position_embeddings = 8192,
                             tie_word_embeddings = True, decoder_sparse_step = 1, mlp_only_layers = [])
        torch.manual_seed(0)
        Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d)
        AutoTokenizer.from_pretrained(args.model).save_pretrained(d)
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(d, max_seq_length = args.seq, dtype = dt, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                             use_gradient_checkpointing = "unsloth", random_state = 3407)
    try:
        from unsloth_zoo.temporary_patches import moe_utils as mu
        res["moe_backend"] = mu.select_moe_backend()
    except Exception as e:  # noqa: BLE001
        res["moe_backend"] = "error: " + repr(e)[:200]
    import random
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    rng = random.Random(0)
    scale = max(1, args.seq // 512)
    texts = []
    for _ in range(256):
        lines = [f"Q: {a} plus {b}? A: {a + b}." for a, b in ((rng.randint(10, 99), rng.randint(10, 99))
                                                             for _ in range(rng.randint(6, 16) * scale))]
        texts.append(" ".join(lines) + (tok.eos_token or ""))
    marks = []

    class Timer(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            torch.cuda.synchronize()
            marks.append(time.perf_counter())

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize()
            marks[-1] = time.perf_counter() - marks[-1]

    cfgs = SFTConfig(dataset_text_field = "text", max_length = args.seq, per_device_train_batch_size = 4,
                     gradient_accumulation_steps = 1, warmup_steps = 2, max_steps = args.steps, learning_rate = 1e-3,
                     logging_steps = 1, optim = "adamw_torch", weight_decay = 0.0, lr_scheduler_type = "linear", seed = 3407,
                     output_dir = os.path.join(WORK, f"tr_{os.getpid()}"), report_to = "none", save_strategy = "no",
                     bf16 = dt == torch.bfloat16, fp16 = dt == torch.float16, dataset_num_proc = 1)
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_list([{"text": t} for t in texts]),
                    args = cfgs, callbacks = [Timer()])
    res["padding_free"] = getattr(cfgs, "padding_free", None)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    tr.train()
    losses = [float(h["loss"]) for h in tr.state.log_history if "loss" in h]
    res["losses"] = losses
    res["step_s"] = [round(x, 4) for x in marks]
    tail = marks[3:] if len(marks) > 4 else marks
    res["s_per_step"] = round(statistics.median(tail), 4) if tail else None
    res["finite"] = all(math.isfinite(x) for x in losses)
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["packed_stats"] = dict(getattr(H, "HF_PACKED_ATTENTION_STATS", {}))
    try:
        import torch._dynamo.utils as du
        res["graph_breaks"] = {k[:400]: v for k, v in du.counters["graph_break"].items()}
        res["graph_break_count"] = sum(du.counters["graph_break"].values())
        res["dynamo_stats"] = dict(du.counters["stats"])
    except Exception as e:  # noqa: BLE001
        res["graph_breaks"] = {"error": repr(e)[:200]}
    res["ok"] = res["finite"]


try:
    c = args.case
    if c == "tiny_hf":
        case_tiny_hf()
    elif c in ("tiny_gguf", "tiny_gguf_train"):
        case_tiny_gguf(c.endswith("train"))
    elif c in ("q3_gguf", "q35_gguf", "q3_hf", "q35_hf"):
        case_real(c.split("_")[0], c.endswith("gguf"))
    elif c == "moe":
        case_moe()
    else:
        raise SystemExit("unknown case " + c)
    res["stage"] = "done"
except Exception as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
print("G9DIAG", json.dumps({k: res.get(k) for k in ("case", "stage", "error")}), flush = True)
