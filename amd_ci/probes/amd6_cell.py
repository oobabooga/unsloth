#!/usr/bin/env python3
"""One cell of the AMD6 check (derived from the AMR cell script) (unsloth 2f0fff27a4 + zoo da1f21eb1 vs main, base vs head). Observes only.

AMR additions: --packing, --label-smoothing, --dora, --no-random-state, --model (Hub id: real Qwen3-0.6B /
Llama-3.2-1B), --arch mistral_odd (intermediate 500: DoRA pad_mm-misaligned columns), Dynamo counters and
block-compile / CUDA graph bucket state per training cell; modes vram, lora_init, moe.

Modes (JSON to --out, never stdout):
  sft        tiny Mistral FastModel LoRA SFT (--quant 16|4), --optim, 12 steps; losses, grad norms, per-step
             wall times, peak memory, own 8-bit routing counters
  resume     adamw_8bit: 8 straight steps vs 4 steps + checkpoint + resume to 8 (portable resume path)
  gdn        tiny Qwen3.5 (gated delta net) FastModel float16 LoRA SFT, 6 steps; the opt-in float16 gated norm
             engagement counter (head zoo only), loss / grad finiteness
  multilora  tiny Mistral (plain transformers) with inject_multi_lora, 3 adapters, mixed batch, 5 AdamW steps,
             Triton path and the PyTorch fallback
  save       16-bit LoRA SFT 3 steps, save_pretrained_merged (merged_16bit) + reload logits vs PEFT logits,
             then save_pretrained_ggml (LoRA GGUF) and read the GGUF back
  infer      for_inference greedy generate, token ids + logits digest
  flm        tiny Llama (llama3 rope_scaling, window 256) FastLanguageModel at max_seq_length 512: LoRA 3 steps,
             save adapter, reload with FastLanguageModel, logits diff, greedy ids
  grpo       tiny Mistral FastModel LoRA GRPO without vLLM, 3 steps, length reward
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

TOKENIZER = "trl-internal-testing/tiny-MistralForCausalLM-0.1"
QWEN_TOKENIZER = "Qwen/Qwen3-0.6B"
WORDS = ("the of and to in is was for on as with by he at from his an were are which this be "
         "or has had not but first one their its new after who they have two also been other more all "
         "she time year can city world river music house water light green small large north south").split()
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_mistral(model_dir: Path, intermediate = 512) -> None:
    if (model_dir / "config.json").is_file():
        return
    import torch
    import transformers
    tmp = model_dir.with_name(model_dir.name + f".tmp{os.getpid()}")
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    torch.manual_seed(0)
    cfg = transformers.MistralConfig(
        vocab_size = len(tok), hidden_size = 256, intermediate_size = intermediate, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, sliding_window = None,
        max_position_embeddings = 4096, bos_token_id = tok.bos_token_id, eos_token_id = tok.eos_token_id,
        tie_word_embeddings = False,
    )
    model = transformers.MistralForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    tmp.rename(model_dir)


def build_qwen35(model_dir: Path, cfg_json: Path) -> None:
    if (model_dir / "config.json").is_file():
        return
    import torch
    import transformers
    tmp = model_dir.with_name(model_dir.name + f".tmp{os.getpid()}")
    tok = transformers.AutoTokenizer.from_pretrained(QWEN_TOKENIZER)
    d = json.loads(cfg_json.read_text(encoding = "utf-8"))
    d["vocab_size"] = len(tok)
    d["bos_token_id"], d["eos_token_id"], d["pad_token_id"] = None, tok.eos_token_id, tok.pad_token_id
    d.pop("transformers_version", None)
    d.pop("architectures", None)
    cfg = transformers.AutoConfig.for_model(d.pop("model_type"), **d)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    tmp.rename(model_dir)


def make_docs(n = 64, seed = 0):
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.choice([8, 15, 25, 40, 60]))) + "." for _ in range(n)]


def digest(t) -> str:
    import torch
    return hashlib.sha256(t.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def versions(res):
    import torch
    import transformers
    import unsloth
    import unsloth_zoo
    res["unsloth_file"] = unsloth.__file__
    res["unsloth_zoo_file"] = unsloth_zoo.__file__
    v = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
         "transformers": transformers.__version__, "unsloth": getattr(unsloth, "__version__", None),
         "unsloth_zoo": getattr(unsloth_zoo, "__version__", None)}
    for m in ("trl", "peft", "bitsandbytes", "triton", "torchao"):
        try:
            v[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            v[m] = f"ERR {type(e).__name__}: {str(e)[:200]}"
    p = torch.cuda.get_device_properties(0)
    v["device"], v["arch"] = p.name, getattr(p, "gcnArchName", None)
    res["versions"] = v


def _step_timer():
    from transformers import TrainerCallback
    import torch

    class T(TrainerCallback):
        def __init__(self):
            self.times, self._t = [], None

        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self._t = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self._t)
    return T()


def _dynamo_snapshot():
    try:
        from torch._dynamo.utils import counters
        return {k: dict(v) for k, v in counters.items()}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def _dynamo_delta(before):
    after = _dynamo_snapshot()
    out = {}
    for k, v in after.items():
        if not isinstance(v, dict):
            continue
        b = (before or {}).get(k) or {}
        d = {kk: vv - b.get(kk, 0) for kk, vv in v.items() if isinstance(vv, (int, float)) and vv - b.get(kk, 0)}
        if d:
            out[k] = d
    gb = out.get("graph_break") or {}
    rc = out.get("recompiles") or {}
    summary = {"graph_breaks": sum(gb.values()), "graph_break_reasons": sorted(gb, key = gb.get, reverse = True)[:8],
               "recompiles": sum(rc.values()), "unique_graphs": (out.get("stats") or {}).get("unique_graphs"),
               "calls_captured": (out.get("stats") or {}).get("calls_captured")}
    return summary, {k: dict(list(v.items())[:12]) for k, v in out.items()}


def _block_state():
    m = sys.modules.get("unsloth.models._block_compile")
    if m is None:
        return {"loaded": False}
    st = {"loaded": True}
    for name in ("_CUDAGRAPH_STATE", "BUCKET_STATS", "_BUCKETS_PER_OCTAVE", "_CUDAGRAPH_MAX_SHAPES"):
        v = getattr(m, name, "<absent>")
        try:
            st[name] = v if isinstance(v, (int, float, str)) else {str(k): str(x)[:200] for k, x in dict(v).items()}
        except Exception:  # noqa: BLE001
            st[name] = str(v)[:300]
    st["wrapped_classes"] = sorted(str(getattr(c, "__name__", c)) for c in (getattr(m, "_WRAPPED_CLASSES", None) or ()))
    for fn in ("_auto_platform_reason", "graph_buckets_wanted", "_enabled"):
        f = getattr(m, fn, None)
        try:
            st[fn] = f() if f else "<absent>"
        except Exception as e:  # noqa: BLE001
            st[fn] = f"ERR {e!r}"[:200]
    return st


_DORA_HITS = {"pad_mm_true": 0, "pad_mm_calls": 0}


def _count_dora():
    try:
        import unsloth.kernels.dora as dk
    except Exception:  # noqa: BLE001
        return False
    f = getattr(dk, "_pad_mm_slices", None)
    if f is None or getattr(f, "_amr", False):
        return f is not None

    def wrapped(base_result):
        r = f(base_result)
        _DORA_HITS["pad_mm_calls"] += 1
        _DORA_HITS["pad_mm_true"] += int(bool(r))
        return r
    wrapped._amr = True
    dk._pad_mm_slices = wrapped
    return True


def _own8():
    m = sys.modules.get("unsloth.optimizers.own_8bit")
    return dict(getattr(m, "ROUTED", {}) or {}) if m else None


def _ds(tt, n = 64):
    from datasets import Dataset
    return Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in make_docs(n)]})


def _load(model_dir, quant, dtype):
    from unsloth import FastModel
    src = ARGS.model if (ARGS is not None and ARGS.model) else str(model_dir)
    return FastModel.from_pretrained(src, max_seq_length = 512, dtype = dtype,
                                     load_in_4bit = quant == 4, load_in_16bit = quant == 16, full_finetuning = False)


ARGS = None


def _peft(model, targets = TARGETS):
    from unsloth import FastModel
    kw = dict(r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = targets,
              use_gradient_checkpointing = "unsloth")
    if ARGS is None or not ARGS.no_random_state:
        kw["random_state"] = 0
    if ARGS is not None and ARGS.dora:
        kw["use_dora"] = True
    return FastModel.get_peft_model(model, **kw)


def _trainer(model, tt, out_dir, steps, optim, fp16 = False, optim_args = None, save_steps = None, ds = None):
    from trl import SFTConfig, SFTTrainer
    kw = dict(output_dir = str(out_dir), per_device_train_batch_size = 4, gradient_accumulation_steps = 1,
              max_steps = steps, learning_rate = 1e-3, logging_steps = 1, bf16 = not fp16, fp16 = fp16,
              report_to = "none", seed = 0, dataset_text_field = "text", max_length = 128,
              dataset_num_proc = 1, warmup_steps = 0, optim = optim, lr_scheduler_type = "constant")
    if ARGS is not None:
        kw["max_length"] = ARGS.max_len
        if ARGS.packing:
            kw["packing"] = True
        if ARGS.label_smoothing:
            kw["label_smoothing_factor"] = ARGS.label_smoothing
        if ARGS.model:
            kw["learning_rate"] = 2e-4
    if optim_args:
        kw["optim_args"] = optim_args
    if save_steps:
        kw.update(save_strategy = "steps", save_steps = save_steps, save_only_model = False)
    else:
        kw["save_strategy"] = "no"
    timer = _step_timer()
    tr = SFTTrainer(model = model, train_dataset = ds if ds is not None else _ds(tt), processing_class = tt,
                    args = SFTConfig(**kw), callbacks = [timer])
    return tr, timer


def _hist(trainer):
    logs = [h for h in trainer.state.log_history if "loss" in h]
    return ([float(h["loss"]) for h in logs],
            [float(h["grad_norm"]) if h.get("grad_norm") is not None else None for h in logs])


def mode_sft(res, args):
    import torch
    versions(res)
    dtype = torch.bfloat16
    fp16 = False
    if args.auto_dtype:
        # The notebook recipe: dtype None (Unsloth picks), bf16 = is_bfloat16_supported().
        from unsloth import is_bfloat16_supported
        dtype = None
        res["is_bfloat16_supported"] = bool(is_bfloat16_supported())
        fp16 = not res["is_bfloat16_supported"]
    res["trainer_bf16"], res["trainer_fp16"] = not fp16, fp16
    model, tok = _load(args.model_dir, args.quant, dtype)
    res["model_dtype"] = str(getattr(model, "dtype", None))
    res["param_dtypes_frozen"] = sorted({str(p.dtype) for p in model.parameters() if p.dtype.is_floating_point})
    res["n_linear4bit"] = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
    model = _peft(model)
    res["n_dora_layers"] = sum(1 for n, m in model.named_modules() if n.endswith("lora_magnitude_vector"))
    if args.dora:
        # Layers whose 16-bit output columns Inductor's pad_mm would pad (the #24007 eager route); engagement under
        # compile shows up as a torch.compiler.disable graph break in the Dynamo reasons.
        res["dora_misaligned_layers"] = sum(1 for n, m in model.named_modules()
                                            if hasattr(m, "lora_magnitude_vector") and hasattr(m, "out_features")
                                            and int(m.out_features) % 8 != 0)
        try:
            import unsloth.kernels.dora as dk
            res["dora_has_pad_mm_route"] = hasattr(dk, "_pad_mm_slices")
        except Exception as e:  # noqa: BLE001
            res["dora_has_pad_mm_route"] = f"ERR {e!r}"[:200]
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    torch.cuda.reset_peak_memory_stats()
    tr, timer = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), args.steps, args.optim,
                         fp16 = fp16, optim_args = args.optim_args or None, ds = _ds(tt, n = max(64, 4 * args.steps)))
    res["stage"] = "train"
    d0 = _dynamo_snapshot()
    tr.train()
    res["dynamo"], res["dynamo_raw"] = _dynamo_delta(d0)
    res["block_compile"] = _block_state()
    try:
        _ad = sys.modules.get("unsloth.utils.attention_dispatch")
        res["packed_block_stats"] = dict(getattr(_ad, "PACKED_BLOCK_STATS", {}) or {})
    except Exception as e:  # noqa: BLE001
        res["packed_block_stats"] = repr(e)
    res["label_smoothing_factor"] = getattr(tr.args, "label_smoothing_factor", None)
    res["packing"] = getattr(tr.args, "packing", None)
    res["tokens_seen"] = getattr(tr.state, "num_input_tokens_seen", None)
    res["losses"], res["grad_norms"] = _hist(tr)
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    res["optimizer_class"] = type(getattr(tr.optimizer, "optimizer", tr.optimizer)).__name__
    res["optimizer_module"] = type(getattr(tr.optimizer, "optimizer", tr.optimizer)).__module__
    res["own_8bit_routed"] = _own8()


def mode_resume(res, args):
    import torch
    versions(res)
    out = {}
    for tag in ("straight", "resumed"):
        model, tok = _load(args.model_dir, 16, torch.bfloat16)
        model = _peft(model)
        tt = getattr(tok, "tokenizer", tok)
        if tt.pad_token is None:
            tt.pad_token = tt.eos_token
        ckdir = args.out.parent / (args.out.stem + f"_{tag}")
        if tag == "straight":
            tr, _ = _trainer(model, tt, ckdir, 8, args.optim)
            tr.train()
            out[tag] = _hist(tr)[0]
        else:
            tr, _ = _trainer(model, tt, ckdir, 4, args.optim, save_steps = 4)
            tr.train()
            first = _hist(tr)[0]
            del tr, model
            torch.cuda.empty_cache()
            model, tok = _load(args.model_dir, 16, torch.bfloat16)
            model = _peft(model)
            tr, _ = _trainer(model, tt, ckdir, 8, args.optim, save_steps = 4)
            tr.train(resume_from_checkpoint = str(ckdir / "checkpoint-4"))
            full = _hist(tr)[0]
            # The resumed trainer's log_history already carries the checkpoint's first 4 steps.
            out[tag] = full if len(full) == 8 else first + full
            res["resumed_optimizer_state_dtypes"] = sorted({str(v.dtype) for s in tr.optimizer.state.values()
                                                            for v in s.values() if torch.is_tensor(v)})
        del tr, model
        torch.cuda.empty_cache()
    res["losses"] = out
    a, b = out.get("straight") or [], out.get("resumed") or []
    res["max_abs_loss_diff"] = max((abs(x - y) for x, y in zip(a, b)), default = None) if len(a) == len(b) else None
    res["own_8bit_routed"] = _own8()


def mode_gdn(res, args):
    import torch
    versions(res)
    try:
        import unsloth_zoo.temporary_patches.gated_norm_fp16 as g
    except Exception as e:  # noqa: BLE001
        g = None
        res["gated_norm_module"] = f"absent: {type(e).__name__}"
    model, tok = _load(args.model_dir, 16, torch.float16)
    res["model_class"] = type(model).__name__
    names = {type(m).__name__ for m in model.modules()}
    res["has_gated_delta_net"] = any(n.endswith("GatedDeltaNet") for n in names)
    res["gdn_norm_forward_marked"] = sorted({type(m).__name__ for m in model.modules()
                                             if type(m).__name__.endswith("RMSNormGated")
                                             and getattr(type(m).forward, "_unsloth_gated_norm_fp16", False)})
    model = _peft(model, TARGETS + ["in_proj_qkv", "in_proj_z", "out_proj"])
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    torch.cuda.reset_peak_memory_stats()
    tr, timer = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), 6, "adamw_torch", fp16 = True)
    res["stage"] = "train"
    tr.train()
    res["losses"], res["grad_norms"] = _hist(tr)
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["all_finite"] = all(x == x and abs(x) != float("inf") for x in res["losses"] + [v for v in res["grad_norms"] if v is not None])
    res["gated_norm_engaged"] = dict(g._STATS) if g is not None else None
    res["env_UNSLOTH_GATED_NORM_FP16"] = os.environ.get("UNSLOTH_GATED_NORM_FP16")


def mode_multilora(res, args):
    import torch
    import transformers
    versions(res)
    import unsloth.kernels.multi_lora as ml
    out = {}
    for path in ("triton", "torch"):
        ml.set_multi_lora_triton(path == "triton")
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_pretrained(str(args.model_dir), dtype = torch.bfloat16).cuda()
        ml.inject_multi_lora(model, TARGETS, num_adapters = 3, r = 8, lora_alpha = 16)
        for n, p in model.named_parameters():
            if p.requires_grad and "lora_B" in n:
                torch.nn.init.normal_(p, std = 0.02)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr = 1e-3)
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(10, 1000, (6, 64), generator = g).cuda()
        adapters = torch.tensor([0, 1, 2, 0, -1, 2], device = "cuda")
        losses, times = [], []
        calls = {"seg_mm": 0}
        orig = ml._launch_seg_mm

        def spy(*a, **k):
            calls["seg_mm"] += 1
            return orig(*a, **k)
        ml._launch_seg_mm = spy
        try:
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                ml.set_multi_lora_batch(model, adapters, seq_len = ids.shape[1])
                loss = model(input_ids = ids, labels = ids).loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none = True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
                losses.append(float(loss))
        finally:
            ml._launch_seg_mm = orig
        out[path] = {"losses": losses, "step_times": times, "seg_mm_launches": calls["seg_mm"],
                     "use_triton_flag": bool(ml._TRITON_ENABLED)}
        del model, opt
        torch.cuda.empty_cache()
    res["paths"] = out
    a, b = out["triton"]["losses"], out["torch"]["losses"]
    res["max_abs_loss_diff_triton_vs_torch"] = max(abs(x - y) for x, y in zip(a, b))


def mode_save(res, args):
    import torch
    import transformers
    versions(res)
    model, tok = _load(args.model_dir, args.quant, torch.bfloat16)
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tr, _ = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), 3, "adamw_torch")
    tr.train()
    res["losses"] = _hist(tr)[0]
    ids = tt("the river music house water light green", return_tensors = "pt").input_ids.cuda()
    model.eval()
    with torch.no_grad():
        ref = model(input_ids = ids).logits.float().cpu()
    mdir = args.out.parent / (args.out.stem + "_merged")
    t = time.perf_counter()
    res["stage"] = "merge"
    model.save_pretrained_merged(str(mdir), tok, save_method = "merged_16bit")
    res["merge_s"] = time.perf_counter() - t
    res["merged_files"] = sorted(p.name for p in mdir.iterdir())
    m2 = transformers.AutoModelForCausalLM.from_pretrained(str(mdir), dtype = torch.bfloat16).cuda().eval()
    with torch.no_grad():
        got = m2(input_ids = ids).logits.float().cpu()
    res["merged_max_abs_logit_diff"] = float((got - ref).abs().max())
    res["merged_ref_logit_absmax"] = float(ref.abs().max())
    del m2
    res["stage"] = "lora_gguf"
    gdir = args.out.parent / (args.out.stem + "_lora_gguf")
    t = time.perf_counter()
    try:
        if hasattr(model, "save_pretrained_ggml"):
            path = model.save_pretrained_ggml(str(gdir), tok)
            res["lora_gguf_via"] = "save_pretrained_ggml"
        else:
            import unsloth.save as S
            path = S.unsloth_convert_lora_to_ggml_and_save_locally(model, str(gdir), tok)
            res["lora_gguf_via"] = "unsloth_convert_lora_to_ggml_and_save_locally"
        res["lora_gguf_s"] = time.perf_counter() - t
        found = sorted(Path(gdir).rglob("*.gguf"))
        if not (path and Path(str(path)).is_file()) and found:
            path = found[0]
        res["lora_gguf_path"] = str(path)
        res["lora_gguf_files"] = [f.name for f in found]
        p = Path(str(path))
        res["lora_gguf_bytes"] = p.stat().st_size if p.is_file() else None
        try:
            sys.path.insert(0, str(Path(p).parent))
            import gguf  # noqa: F401
        except Exception:
            pass
        try:
            from gguf import GGUFReader
            r = GGUFReader(str(p))
            names = [t.name for t in r.tensors]
            res["lora_gguf_tensors"] = len(names)
            res["lora_gguf_tensor_sample"] = sorted(names)[:6]
            res["lora_gguf_arch"] = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8") \
                if "general.architecture" in r.fields else None
            res["lora_gguf_alpha"] = float(r.fields["adapter.lora.alpha"].parts[-1][0]) \
                if "adapter.lora.alpha" in r.fields else None
        except Exception as e:  # noqa: BLE001
            res["lora_gguf_read_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    except Exception as e:  # noqa: BLE001
        res["lora_gguf_error"] = f"{type(e).__name__}: {str(e)[:1200]}"
        res["lora_gguf_traceback"] = traceback.format_exc()[-3000:]


def mode_fullft(res, args):
    """Full finetuning, 6 steps, --optim (adamw_8bit: own 8-bit embedding state; muon: split fused / 8-bit
    momentum). --arch mistral|qwen35."""
    import torch
    from unsloth import FastModel
    versions(res)
    model, tok = FastModel.from_pretrained(args.model or str(args.model_dir), max_seq_length = 512,
                                           dtype = torch.bfloat16, load_in_4bit = False, full_finetuning = True)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    res["param_dtypes"] = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    torch.cuda.reset_peak_memory_stats()
    tr, timer = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), 6, args.optim,
                         optim_args = args.optim_args or None)
    res["stage"] = "train"
    d0 = _dynamo_snapshot()
    tr.train()
    res["dynamo"], res["dynamo_raw"] = _dynamo_delta(d0)
    res["losses"], res["grad_norms"] = _hist(tr)
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    inner = getattr(tr.optimizer, "optimizer", tr.optimizer)
    res["optimizer_class"] = type(inner).__name__
    res["optimizer_module"] = type(inner).__module__
    res["own_8bit_routed"] = _own8()
    res["muon_momentum_8bit"] = inner.__dict__.get("momentum_8bit")
    import hashlib as _hl
    h = _hl.sha256()
    for n_, p_ in sorted(model.named_parameters()):
        h.update(p_.detach().float().cpu().contiguous().numpy().tobytes())
    res["param_digest"] = h.hexdigest()[:16]
    try:
        import unsloth.optimizers.muon as _mu
        res["muon_fused_apply_calls"] = dict(getattr(_mu, "_FUSED_APPLY_CALLS", {}) or {}) if hasattr(_mu, "_FUSED_APPLY_CALLS") else "absent"
        res["muon_fused_apply_broken"] = list(getattr(_mu, "_FUSED_APPLY_BROKEN", []) or [])
        if hasattr(_mu, "_fused_apply_ok"):
            big = [pp for pp in model.parameters() if pp.ndim == 2 and pp.numel() >= (1 << 18)][:1]
            res["muon_fused_apply_ok_here"] = bool(_mu._fused_apply_ok(big[0].device, big)) if big else "no big param"
        res["muon_module_file"] = _mu.__file__
    except Exception as e:  # noqa: BLE001
        res["muon_fused_apply_calls"] = f"ERR {e!r}"[:200]
    fb = inner.__dict__.get("fused_blocks")
    res["muon_fused_blocks"] = len(fb) if isinstance(fb, dict) else None
    res["all_finite"] = all(x == x and abs(x) != float("inf") for x in res["losses"])
    res["optimizer_state_keys"] = sorted({str(k) for st in getattr(inner, "state", {}).values()
                                          if isinstance(st, dict) for k in st})
    res["v_floor_states"] = sum(1 for st in getattr(inner, "state", {}).values()
                                if isinstance(st, dict) and any("floor" in str(k) for k in st))


def _dpo_ds(n = 48):
    from datasets import Dataset
    docs = make_docs(3 * n, seed = 1)
    return Dataset.from_dict({"prompt": docs[:n], "chosen": [" " + d for d in docs[n:2 * n]],
                              "rejected": [" " + d for d in docs[2 * n:]]})


def _dpo_trainer(model, tt, out_dir, steps, save_steps = None):
    from trl import DPOConfig, DPOTrainer
    kw = dict(output_dir = str(out_dir), per_device_train_batch_size = 2, gradient_accumulation_steps = 1,
              max_steps = steps, learning_rate = 5e-4, logging_steps = 1, bf16 = True, report_to = "none",
              seed = 0, max_length = 128, beta = 0.1, warmup_steps = 0, lr_scheduler_type = "constant",
              dataset_num_proc = 1, optim = "adamw_torch")
    if save_steps:
        kw.update(save_strategy = "steps", save_steps = save_steps)
    else:
        kw["save_strategy"] = "no"
    return DPOTrainer(model = model, ref_model = None, args = DPOConfig(**kw), train_dataset = _dpo_ds(),
                      processing_class = tt)


def mode_dpo(res, args):
    """LoRA DPO with the implicit (adapter-disabled) reference: 6 straight steps vs 3 + checkpoint + resume to 6."""
    import torch
    versions(res)
    out, extra = {}, {}
    for tag in ("straight", "resumed"):
        model, tok = _load(args.model_dir, 16, torch.bfloat16)
        model = _peft(model)
        tt = getattr(tok, "tokenizer", tok)
        if tt.pad_token is None:
            tt.pad_token = tt.eos_token
        ckdir = args.out.parent / (args.out.stem + f"_{tag}")
        res["stage"] = f"dpo_{tag}"
        if tag == "straight":
            torch.cuda.reset_peak_memory_stats()
            tr = _dpo_trainer(model, tt, ckdir, 6)
            tr.train()
            res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
            out[tag] = _hist(tr)[0]
            extra["rewards_chosen"] = [h.get("rewards/chosen") for h in tr.state.log_history if "loss" in h]
            res["trainer_class"] = type(tr).__name__
            res["ref_model_is_none"] = getattr(tr, "ref_model", None) is None
        else:
            tr = _dpo_trainer(model, tt, ckdir, 3, save_steps = 3)
            tr.train()
            first = _hist(tr)[0]
            del tr, model
            torch.cuda.empty_cache()
            model, tok = _load(args.model_dir, 16, torch.bfloat16)
            model = _peft(model)
            tr = _dpo_trainer(model, tt, ckdir, 6, save_steps = 3)
            tr.train(resume_from_checkpoint = str(ckdir / "checkpoint-3"))
            full = _hist(tr)[0]
            out[tag] = full if len(full) == 6 else first + full
        del tr, model
        torch.cuda.empty_cache()
    res["losses"] = out
    res.update(extra)
    a, b = out.get("straight") or [], out.get("resumed") or []
    res["max_abs_loss_diff"] = max((abs(x - y) for x, y in zip(a, b)), default = None) if len(a) == len(b) else None


def mode_infer(res, args):
    import torch
    from unsloth import FastModel
    versions(res)
    model, tok = _load(args.model_dir, 16, torch.bfloat16)
    FastModel.for_inference(model)
    tt = getattr(tok, "tokenizer", tok)
    ids = tt("the river music house water", return_tensors = "pt").input_ids.to("cuda")
    with torch.no_grad():
        logits = model(input_ids = ids).logits
        out = model.generate(input_ids = ids, max_new_tokens = 16, do_sample = False, use_cache = True)
    res["logits_digest"] = digest(logits[0, -1])
    res["logits_last_head"] = [round(float(x), 4) for x in logits[0, -1, :8]]
    res["generated_ids"] = out[0, ids.shape[1]:].tolist()


def mode_bf16det(res, args):
    """#19342: what Unsloth answers for bf16 on this host, at import and after set_device to each card."""
    res["visible_env"] = {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                                          "CUDA_VISIBLE_DEVICES")}
    import torch
    import unsloth  # noqa: F401
    versions(res)
    import unsloth.models._utils as U
    from unsloth import is_bfloat16_supported
    n = torch.cuda.device_count()
    res["device_count"] = n
    res["archs"] = [str(getattr(torch.cuda.get_device_properties(i), "gcnArchName", "")) for i in range(n)]
    res["names"] = [torch.cuda.get_device_name(i) for i in range(n)]

    def snap():
        return {"current": torch.cuda.current_device(), "unsloth.is_bfloat16_supported": bool(is_bfloat16_supported()),
                "torch.cuda.is_bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "_utils.SUPPORTS_BFLOAT16": getattr(U, "SUPPORTS_BFLOAT16", None)}
    res["at_import"] = snap()
    res["_BF16_LACKING_DEVICES"] = sorted(U._BF16_LACKING_DEVICES) if hasattr(U, "_BF16_LACKING_DEVICES") else "absent"
    res["has_UnsupportedBf16PlacementError"] = hasattr(U, "UnsupportedBf16PlacementError")
    try:
        import unsloth._gpu_init as G
        res["_gpu_init.SUPPORTS_BFLOAT16"] = getattr(G, "SUPPORTS_BFLOAT16", None)
    except Exception as e:  # noqa: BLE001
        res["_gpu_init.SUPPORTS_BFLOAT16"] = f"ERR {e!r}"[:200]
    for i in range(n):
        torch.cuda.set_device(i)
        res[f"after_set_device_{i}"] = snap()
        a = torch.randn(256, 256, device = f"cuda:{i}")
        out = a.bfloat16() @ a.bfloat16()
        torch.cuda.synchronize(i)
        res[f"bf16_matmul_{i}"] = {"finite": bool(torch.isfinite(out).all()),
                                   "rel_err": float((out.float() - a @ a).norm() / (a @ a).norm())}
    torch.cuda.set_device(0)


class _Q:
    def __init__(self):
        self.items = []

    def put(self, x, *a, **k):
        self.items.append(x)


def mode_ssm(res, args):
    """#21050: the Studio training worker's kernel step for a Mamba-2 hybrid (no hipcc on PATH), then the load and
    a few LoRA steps."""
    import shutil
    import importlib
    import subprocess
    res["hipcc_on_path"] = shutil.which("hipcc")
    res["cc_on_path"] = [shutil.which(c) for c in ("cc", "gcc", "clang")]
    res["pre_mamba_ssm"] = importlib.util.find_spec("mamba_ssm") is not None
    res["pre_causal_conv1d"] = importlib.util.find_spec("causal_conv1d") is not None
    backend = Path(args.checkout_root) / "studio" / "backend"
    sys.path.insert(0, str(backend))
    import core.training.worker as W
    res["worker_file"] = W.__file__
    res["transformers_preloaded"] = "transformers" in sys.modules
    # As run_training_process does before any ML import: the model's transformers tier (a sidecar venv
    # prepended to sys.path), so the kernel decision sees the transformers the load will use.
    try:
        from utils.transformers_version import get_transformers_activation_tier
        res["transformers_tier"] = str(get_transformers_activation_tier(args.model, None))
    except Exception as e:  # noqa: BLE001
        res["transformers_tier"] = f"ERR {e!r}"[:300]
    try:
        W._activate_transformers_version(args.model, None)
        res["transformers_activation"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["transformers_activation"] = f"ERR {type(e).__name__}: {e}"[:600]
    import torch
    import unsloth  # noqa: F401  (as the worker does: Unsloth before transformers)
    versions(res)
    import transformers
    res["transformers_file"] = transformers.__file__
    from utils.ssm_runtime import resolve_ssm_kernels, mamba2_runs_on_triton
    q = _Q()
    name = args.model
    t0 = time.perf_counter()
    studio_error = None
    try:
        kernels = resolve_ssm_kernels(name, name, None, adapter_base = None, trust_remote_code = args.trust_remote_code)
        kd = kernels._asdict() if hasattr(kernels, "_asdict") else dict(getattr(kernels, "__dict__", {}))
        res["kernels"] = {k: (sorted(map(str, v)) if isinstance(v, (set, frozenset)) else v) for k, v in kd.items()}
        is_ssm = kernels.mamba_ssm
        wants_cc = kernels.causal_conv1d
        triton_only = mamba2_runs_on_triton(kernels)
        res["mamba2_runs_on_triton"] = bool(triton_only)
        if triton_only:
            triton_only = bool(W._ensure_mamba_ssm(q, name, required = is_ssm, essential = kernels.mamba_ssm_required,
                                                   triton_only = True))
            res["triton_wheel_ok"] = triton_only
            if triton_only:
                wants_cc = False
        W._ensure_causal_conv1d_fast_path(q, name, required = wants_cc)
        W._install_fast_path_hooks(q, name, install_causal_conv1d = wants_cc)
        if not triton_only:
            W._ensure_mamba_ssm(q, name, required = is_ssm, essential = kernels.mamba_ssm_required)
    except Exception as e:  # noqa: BLE001
        # The worker turns this into "Please choose another model to train" and stops.
        studio_error = f"{type(e).__name__}: {e}"[:1500]
    res["studio_kernel_step_s"] = time.perf_counter() - t0
    res["studio_kernel_error"] = studio_error
    res["studio_events"] = [str(x)[:400] for x in q.items][-30:]
    res["post_mamba_ssm"] = importlib.util.find_spec("mamba_ssm") is not None
    res["post_causal_conv1d"] = importlib.util.find_spec("causal_conv1d") is not None
    fr = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output = True, text = True)
    res["pip_kernels"] = [l for l in fr.stdout.splitlines() if l.lower().startswith(("mamba", "causal"))]
    res["stage"] = "load"
    from unsloth import FastModel
    res["studio_would_stop"] = bool(studio_error)
    model, tok = FastModel.from_pretrained(name, max_seq_length = 512, dtype = torch.bfloat16, load_in_4bit = False,
                                           trust_remote_code = args.trust_remote_code)
    try:
        import transformers.models.falcon_h1.modeling_falcon_h1 as fh
        res["falcon_is_fast_path_available"] = bool(getattr(fh, "is_fast_path_available", None))
        res["falcon_fast_path_names"] = {k: (getattr(fh, k, None) is not None) for k in
                                         ("mamba_chunk_scan_combined", "mamba_split_conv1d_scan_combined",
                                          "selective_state_update", "causal_conv1d_fn", "causal_conv1d_update")}
    except Exception as e:  # noqa: BLE001
        res["falcon_is_fast_path_available"] = f"ERR {e!r}"[:200]
    import sys as _s
    res["mamba_ssm_loaded"] = sorted(m for m in _s.modules if m.startswith("mamba_ssm"))[:10]
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    torch.cuda.reset_peak_memory_stats()
    tr, timer = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), args.steps, "adamw_torch",
                         ds = _ds(tt, n = max(64, 4 * args.steps)))
    res["stage"] = "train"
    tr.train()
    res["losses"], res["grad_norms"] = _hist(tr)
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["mamba_ssm_loaded_after_train"] = sorted(m for m in _s.modules if m.startswith("mamba_ssm"))[:10]


def mode_mamba_import(res, args):
    """Why the extension-free mamba_ssm wheel does not import here: install it into a private dir, import it in a
    child with stderr kept (Studio's probe drops stderr)."""
    import subprocess
    import tempfile
    backend = Path(args.checkout_root) / "studio" / "backend"
    sys.path.insert(0, str(backend))
    import core.training.worker as W
    try:
        W._activate_transformers_version(args.model, None)
        res["transformers_activation"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["transformers_activation"] = f"ERR {e!r}"[:300]
    from utils.wheel_utils import mamba_ssm_pure_wheel_url
    url = mamba_ssm_pure_wheel_url()
    res["url"] = url
    import shutil
    res["hipcc_on_path"] = shutil.which("hipcc")
    res["cc_on_path"] = [shutil.which(c) for c in ("cc", "gcc", "clang")]
    d = Path(tempfile.mkdtemp(prefix = "mamba_pure_", dir = str(args.out.parent)))
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(d), url],
                       capture_output = True, text = True)
    res["pip_rc"], res["pip_tail"] = r.returncode, (r.stdout + r.stderr)[-1500:]
    res["files"] = sorted(str(x.relative_to(d)) for x in d.rglob("*.py"))[:60]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(d) + os.pathsep + env.get("PYTHONPATH", "")
    for code in ("import mamba_ssm", "import torch, mamba_ssm",
                 "from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined",
                 "from mamba_ssm.ops.triton.selective_state_update import selective_state_update",
                 "import triton, torch; print(triton.__version__, torch.__version__)"):
        q = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 600)
        res.setdefault("imports", {})[code] = {"rc": q.returncode, "out": q.stdout[-300:], "err": q.stderr[-2500:]}


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_llama3(model_dir: Path) -> None:
    if (model_dir / "config.json").is_file():
        return
    import torch
    import transformers
    tmp = model_dir.with_name(model_dir.name + f".tmp{os.getpid()}")
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size = len(tok), hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, max_position_embeddings = 256,
        rope_scaling = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                        "original_max_position_embeddings": 128},
        bos_token_id = tok.bos_token_id, eos_token_id = tok.eos_token_id, tie_word_embeddings = False,
    )
    model = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    tmp.rename(model_dir)


def mode_flm(res, args):
    """FastLanguageModel LoRA smoke: load (window extended past max_position_embeddings), 3 steps, save, reload."""
    import torch
    from unsloth import FastLanguageModel
    versions(res)
    model, tok = FastLanguageModel.from_pretrained(str(args.model_dir), max_seq_length = 512, dtype = torch.bfloat16,
                                                   load_in_4bit = args.quant == 4)
    res["model_class"] = type(model).__name__
    rs = getattr(model.config, "rope_scaling", None)
    res["rope_scaling_after_load"] = dict(rs) if isinstance(rs, dict) else str(rs)
    res["max_position_embeddings_after_load"] = getattr(model.config, "max_position_embeddings", None)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, random_state = 0,
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth")
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tr, _ = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), 3, "adamw_torch")
    res["stage"] = "train"
    tr.train()
    res["losses"] = _hist(tr)[0]
    ids = tt(" ".join(make_docs(8, seed = 3)), return_tensors = "pt").input_ids[:, :300].to(_dev())
    res["eval_len"] = int(ids.shape[1])
    model.eval()
    with torch.no_grad():
        ref = model(input_ids = ids).logits.float().cpu()
    adir = args.out.parent / (args.out.stem + "_adapter")
    res["stage"] = "save"
    model.save_pretrained(str(adir))
    tok.save_pretrained(str(adir))
    res["adapter_files"] = sorted(p.name for p in adir.iterdir())
    del tr, model
    torch.cuda.empty_cache()
    res["stage"] = "reload"
    m2, tok2 = FastLanguageModel.from_pretrained(str(adir), max_seq_length = 512, dtype = torch.bfloat16,
                                                 load_in_4bit = args.quant == 4)
    m2.eval()
    with torch.no_grad():
        got = m2(input_ids = ids).logits.float().cpu()
    res["reload_max_abs_logit_diff"] = float((got - ref).abs().max())
    res["ref_logit_absmax"] = float(ref.abs().max())
    res["logits_digest"] = digest(got[0, -1])
    FastLanguageModel.for_inference(m2)
    short = ids[:, :12].to(_dev())
    with torch.no_grad():
        out = m2.generate(input_ids = short, max_new_tokens = 12, do_sample = False, use_cache = True)
    res["generated_ids"] = out[0, short.shape[1]:].tolist()


def mode_grpo(res, args):
    """LoRA GRPO without vLLM: 3 steps, 4 generations, a length reward; beta > 0 so the reference path runs."""
    import torch
    versions(res)
    model, tok = _load(args.model_dir, args.quant, torch.bfloat16)
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    ds = Dataset.from_dict({"prompt": [" ".join(d.split()[:8]) for d in make_docs(16, seed = 5)]})

    def reward_len(completions, **kw):
        return [-abs(10 - len(str(c).split())) / 10.0 for c in completions]

    kw = dict(output_dir = str(args.out.parent / (args.out.stem + "_tr")), per_device_train_batch_size = 4,
              gradient_accumulation_steps = 1, num_generations = 4, max_completion_length = 16, max_steps = 3,
              learning_rate = 5e-4, logging_steps = 1, bf16 = True, report_to = "none", seed = 0, beta = 0.04,
              use_vllm = False, save_strategy = "no", warmup_steps = 0, lr_scheduler_type = "constant",
              optim = "adamw_torch", temperature = 1.0)
    try:
        cfg = GRPOConfig(max_prompt_length = 32, **kw)
    except TypeError:
        cfg = GRPOConfig(**kw)
    tr = GRPOTrainer(model = model, reward_funcs = [reward_len], args = cfg, train_dataset = ds,
                     processing_class = tt)
    res["trainer_class"] = type(tr).__name__
    res["trainer_mro"] = [c.__module__ + "." + c.__name__ for c in type(tr).__mro__[:4]]
    res["stage"] = "train"
    torch.cuda.reset_peak_memory_stats()
    d0 = _dynamo_snapshot()
    t0 = time.perf_counter()
    tr.train()
    res["train_s"] = time.perf_counter() - t0
    res["dynamo"], res["dynamo_raw"] = _dynamo_delta(d0)
    logs = [h for h in tr.state.log_history if "loss" in h]
    res["losses"] = [float(h["loss"]) for h in logs]
    res["rewards"] = [h.get("reward") for h in logs]
    res["completion_len"] = [h.get("completions/mean_length", h.get("completion_length")) for h in logs]
    res["kl"] = [h.get("kl") for h in logs]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    res["all_finite"] = all(x == x and abs(x) < 1e30 for x in res["losses"]) and len(res["losses"]) == 3
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20


def mode_vram(res, args):
    """Process VRAM budget helpers (#23959 core, #3870 zoo) under set_per_process_memory_fraction on this GPU."""
    import torch
    versions(res)
    import unsloth  # noqa: F401
    from unsloth.models import _utils as U
    from unsloth.models import loader_utils as LU
    import unsloth_zoo.memory_budget as MB
    total = torch.cuda.get_device_properties(0).total_memory
    res["total_mib"] = total / 2**20
    res["mem_get_info_mib"] = [x / 2**20 for x in torch.cuda.mem_get_info(0)]
    res["has_capped_cuda_free_bytes"] = hasattr(U, "capped_cuda_free_bytes")
    res["zoo_memory_budget_funcs"] = sorted(n for n in dir(MB) if not n.startswith("__") and callable(getattr(MB, n)))
    hold = torch.empty(256 * 2**20, dtype = torch.uint8, device = "cuda")  # 256 MiB allocated by this process
    out = {}
    for frac in (None, 0.25):
        if frac is not None:
            torch.cuda.set_per_process_memory_fraction(frac, 0)
        tag = f"frac_{frac}"
        o = {"fraction_cap_mib": (frac * total / 2**20) if frac else None,
             "allocated_mib": torch.cuda.memory_allocated(0) / 2**20}
        if hasattr(U, "capped_cuda_free_bytes"):
            o["capped_cuda_free_mib"] = U.capped_cuda_free_bytes(0) / 2**20
        for fn in ("usable_cuda_bytes", "_memory_fraction"):
            f = getattr(U, fn, None)
            if f is not None:
                try:
                    v = f(0)
                    o[fn] = v / 2**20 if fn == "usable_cuda_bytes" else v
                except Exception as e:  # noqa: BLE001
                    o[fn] = f"ERR {e!r}"[:200]
        for fn in ("cuda_usable_bytes", "cuda_reusable_bytes", "process_vram_budget", "process_budget_bytes"):
            f = getattr(MB, fn, None)
            if f is not None:
                try:
                    o["zoo_" + fn + "_mib"] = f(0) / 2**20
                except Exception as e:  # noqa: BLE001
                    o["zoo_" + fn + "_mib"] = f"ERR {e!r}"[:200]
        try:
            build_mistral(args.model_dir)
            r = LU.resolve_unsloth_device_map("unsloth", str(args.model_dir))
            o["resolve_unsloth_device_map"] = str(r)[:600]
        except Exception as e:  # noqa: BLE001
            o["resolve_unsloth_device_map"] = f"ERR {type(e).__name__}: {e}"[:600]
        out[tag] = o
    del hold
    res["budgets"] = out


def mode_lora_init(res, args):
    """get_peft_model without random_state: LoRA A digest (reproducible across processes at head) and the caller's
    torch / python RNG untouched (#23977 core, #3872 zoo)."""
    import torch
    versions(res)
    from unsloth import FastModel
    model, tok = _load(args.model_dir, 16, torch.bfloat16)
    torch.manual_seed(1234)
    random.seed(1234)
    before_t, before_p = torch.random.get_rng_state().clone(), random.getstate()
    cuda_before = torch.cuda.get_rng_state().clone()
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = TARGETS,
                                     use_gradient_checkpointing = "unsloth")
    res["torch_rng_untouched"] = bool(torch.equal(before_t, torch.random.get_rng_state()))
    res["cuda_rng_untouched"] = bool(torch.equal(cuda_before, torch.cuda.get_rng_state()))
    res["python_rng_untouched"] = before_p == random.getstate()
    a = [p for n, p in sorted(model.named_parameters()) if "lora_A" in n]
    res["n_lora_A"] = len(a)
    res["lora_A_digest"] = digest(torch.cat([x.detach().float().flatten() for x in a]))
    res["lora_A_first"] = [round(float(x), 6) for x in a[0].detach().float().flatten()[:4]]
    import unsloth_zoo
    res["zoo_has_lora_init_seed"] = (Path(unsloth_zoo.__file__).parent / "lora_init_seed.py").is_file()


MOE_MODEL = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"


def mode_moe(res, args):
    """Tiny Qwen3-MoE LoRA SFT with gradient checkpointing (#3860 / #3877 MoE GC routing)."""
    import torch
    versions(res)
    from unsloth import FastModel
    model, tok = FastModel.from_pretrained(MOE_MODEL, max_seq_length = 512, dtype = torch.bfloat16,
                                           load_in_4bit = args.quant == 4, load_in_16bit = args.quant == 16,
                                           full_finetuning = False)
    res["n_linear4bit"] = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
    res["param_classes"] = sorted({type(p).__name__ for p in model.parameters()})
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, random_state = 0,
                                     target_modules = TARGETS, use_gradient_checkpointing = "unsloth")
    res["model_class"] = type(model).__name__
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    torch.cuda.reset_peak_memory_stats()
    tr, timer = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), args.steps, args.optim)
    res["stage"] = "train"
    d0 = _dynamo_snapshot()
    tr.train()
    res["dynamo"], res["dynamo_raw"] = _dynamo_delta(d0)
    res["losses"], res["grad_norms"] = _hist(tr)
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["all_finite"] = all(x == x and abs(x) != float("inf") for x in res["losses"] + [g for g in res["grad_norms"] if g is not None])
    res["moe_backend_env"] = os.environ.get("UNSLOTH_MOE_BACKEND")
    res["block_compile"] = _block_state()
    try:
        import unsloth_zoo.temporary_patches.moe_gc_keep_base as kb
        res["moe_keep_base_enabled"] = kb.keep_base_enabled()
        res["moe_kept_base_bytes"] = kb.kept_base_bytes()
    except Exception as e:  # noqa: BLE001
        res["moe_keep_base"] = f"ERR {e!r}"[:200]


def mode_offload(res, args):
    """#24218: accelerate cpu offload of decoder layers under Unsloth's fast paths (forward, generate, LoRA train)."""
    import torch
    versions(res)
    from unsloth import FastLanguageModel
    from transformers import AutoConfig
    name = args.model or "unsloth/Qwen3-0.6B"
    n = AutoConfig.from_pretrained(name).num_hidden_layers
    tag = args.offload_tag
    cpu = {"none": [], "last": [n - 1], "tail": [n - 2, n - 1], "train": [n - 1]}[tag]
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "lm_head": 0,
          "model.norm": "cpu" if tag == "tail" else 0}
    for i in range(n):
        dm[f"model.layers.{i}"] = "cpu" if i in cpu else 0
    res["device_map_cpu"] = sorted(k for k, v in dm.items() if v == "cpu")
    model, tok = FastLanguageModel.from_pretrained(name, max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, device_map = dm)
    res["stage"] = "loaded"
    res["meta_layers"] = [i for i in range(n) if next(model.model.layers[i].parameters()).device.type == "meta"]
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    if tag == "train":
        model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, random_state = 0,
                                                 target_modules = TARGETS, layers_to_transform = list(range(n - 1)),
                                                 use_gradient_checkpointing = "unsloth")
        tr, timer = _trainer(model, tt, args.out.parent / (args.out.stem + "_tr"), 6, "adamw_torch",
                             ds = _ds(tt, n = 32))
        res["stage"] = "train"
        tr.train()
        res["losses"], res["grad_norms"] = _hist(tr)
        res["step_times"] = timer.times
        return
    ids = tt("The capital of France is Paris. The capital of Germany is", return_tensors = "pt").input_ids.to("cuda")
    res["stage"] = "forward"
    with torch.no_grad():
        out = model(input_ids = ids, labels = ids)
    lg = out.logits.float()
    res["loss_fwd"] = float(out.loss) if out.loss is not None else None
    res["logits_finite"] = bool(torch.isfinite(lg).all())
    res["last_argmax"] = int(lg[0, -1].argmax())
    res["last_top5"] = [round(float(x), 4) for x in lg[0, -1].topk(5).values]
    res["logits_digest"] = digest(lg)
    res["stage"] = "generate"
    FastLanguageModel.for_inference(model)
    g = model.generate(input_ids = ids, max_new_tokens = 8, do_sample = False)
    res["gen_text"] = tt.decode(g[0, ids.shape[1]:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required = True, choices = ("sft", "resume", "gdn", "multilora", "save", "infer", "fullft", "dpo", "flm", "grpo", "vram", "lora_init", "moe", "bf16det", "ssm", "mamba_import", "offload"))
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--model-dir", type = Path, required = True)
    ap.add_argument("--qwen35-config", type = Path)
    ap.add_argument("--quant", type = int, default = 16, choices = (4, 16))
    ap.add_argument("--optim", default = "adamw_torch")
    ap.add_argument("--optim-args", default = "")
    ap.add_argument("--steps", type = int, default = 12)
    ap.add_argument("--arch", default = "mistral", choices = ("mistral", "mistral_odd", "qwen35"))
    ap.add_argument("--model", default = None, help = "Hub id: train this real model instead of the built tiny one")
    ap.add_argument("--packing", action = "store_true")
    ap.add_argument("--label-smoothing", type = float, default = 0.0)
    ap.add_argument("--dora", action = "store_true")
    ap.add_argument("--no-random-state", action = "store_true")
    ap.add_argument("--max-len", type = int, default = 128)
    ap.add_argument("--auto-dtype", action = "store_true")
    ap.add_argument("--checkout-root", default = "")
    ap.add_argument("--trust-remote-code", action = "store_true")
    ap.add_argument("--offload-tag", default = "none", choices = ("none", "last", "tail", "train"))
    args = ap.parse_args()
    global ARGS
    ARGS = args
    res: dict = {"mode": args.mode, "quant": args.quant, "optim": args.optim, "stage": "start", "model": args.model,
                 "argv": sys.argv[1:]}
    t0 = time.perf_counter()
    try:
        if args.mode == "flm":
            build_llama3(args.model_dir)
        elif args.mode == "gdn" or args.arch == "qwen35":
            build_qwen35(args.model_dir, args.qwen35_config)
        elif args.mode not in ("moe", "bf16det", "ssm", "mamba_import", "offload") and not args.model:
            build_mistral(args.model_dir, 500 if args.arch == "mistral_odd" else 512)
        fn = {"sft": mode_sft, "resume": mode_resume, "gdn": mode_gdn, "multilora": mode_multilora,
              "save": mode_save, "infer": mode_infer, "fullft": mode_fullft, "dpo": mode_dpo,
              "flm": mode_flm, "grpo": mode_grpo, "vram": mode_vram,
              "lora_init": mode_lora_init, "moe": mode_moe,
              "bf16det": mode_bf16det, "ssm": mode_ssm,
              "mamba_import": mode_mamba_import, "offload": mode_offload}[args.mode]
        fn(res, args)
        res["stage"] = "done"
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
    res["wall_s"] = time.perf_counter() - t0
    args.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
