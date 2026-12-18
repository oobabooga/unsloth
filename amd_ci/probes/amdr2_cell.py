#!/usr/bin/env python3
"""One cell of the 2026-12-18 AMD regression check (unsloth + unsloth-zoo main of 2026-12-16 vs now). Observes only.

Modes (JSON to --out, never stdout):
  sft    tiny Mistral FastModel LoRA SFT (--quant 16|4), --optim (adamw_torch | muon), --packing, --steps;
         losses, grad norms, per-step wall times, peak memory, the block compile / block CUDA graph state
  moe    tiny Qwen3-MoE FastModel QLoRA SFT; same records (MoE NF4 graph decision included)
  grpo   tiny Mistral GRPO (no vLLM), beta > 0, 4 generations, --steps; loss / kl / reward per step
  save   LoRA SFT 3 steps, save_pretrained_merged (merged_16bit) + reload logits vs PEFT logits,
         then save_pretrained_ggml (LoRA GGUF) read back with GGUFReader
  infer  for_inference greedy generate, token ids + logits digest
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


def build_mistral(model_dir: Path) -> None:
    if (model_dir / "config.json").is_file():
        return
    import torch
    import transformers
    tmp = model_dir.with_name(model_dir.name + f".tmp{os.getpid()}")
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    torch.manual_seed(0)
    cfg = transformers.MistralConfig(
        vocab_size = len(tok), hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2,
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


def _own8():
    m = sys.modules.get("unsloth.optimizers.own_8bit")
    return dict(getattr(m, "ROUTED", {}) or {}) if m else None


def _ds(tt, n = 64):
    from datasets import Dataset
    return Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in make_docs(n)]})


def _load(model_dir, quant, dtype):
    from unsloth import FastModel
    return FastModel.from_pretrained(str(model_dir), max_seq_length = 512, dtype = dtype,
                                     load_in_4bit = quant == 4, load_in_16bit = quant == 16, full_finetuning = False)


def _peft(model, targets = TARGETS):
    from unsloth import FastModel
    return FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, random_state = 0,
                                    target_modules = targets, use_gradient_checkpointing = "unsloth")


def _trainer(model, tt, out_dir, steps, optim, fp16 = False, optim_args = None, save_steps = None, ds = None):
    from trl import SFTConfig, SFTTrainer
    kw = dict(output_dir = str(out_dir), per_device_train_batch_size = 4, gradient_accumulation_steps = 1,
              max_steps = steps, learning_rate = 1e-3, logging_steps = 1, bf16 = not fp16, fp16 = fp16,
              report_to = "none", seed = 0, dataset_text_field = "text", max_length = 128,
              dataset_num_proc = 1, warmup_steps = 0, optim = optim, lr_scheduler_type = "constant")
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


MOE_REPO = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"


def graph_state(res):
    """Block compile / block CUDA graph decisions of this process (None when the module is absent)."""
    m = sys.modules.get("unsloth.models._block_compile")
    if m is None:
        res["block_graphs"] = None
        return
    st = getattr(m, "_CUDAGRAPH_STATE", None) or {}
    auto = dict(st.get("auto") or {})
    for k in ("host", "gpu"):
        if isinstance(auto.get(k), list):
            auto[k] = len(auto[k])
    for k in list(auto):
        if not isinstance(auto[k], (str, int, float, bool, type(None))):
            auto[k] = str(auto[k])[:120]
    g = {"mode": getattr(m, "_CUDAGRAPH_MODE", None), "off": st.get("off"), "auto": auto,
         "built": len(st.get("built") or ()), "managers": len(st.get("managers") or {}),
         "ours": len(st.get("ours") or ()), "shared_kv_writes": st.get("shared_kv_writes"),
         "bucket_stats": dict(getattr(m, "BUCKET_STATS", {}) or {}),
         "cpp_wrapper_stats": dict(getattr(m, "CPP_WRAPPER_STATS", {}) or {})}
    try:
        g["platform_reason"] = m._auto_platform_reason()
    except Exception as e:  # noqa: BLE001
        g["platform_reason"] = f"ERR {type(e).__name__}"
    try:
        stats = m.get_block_compile_stats()
        g["compile_stats"] = {k: {kk: vv for kk, vv in v.items() if kk != "causes"} for k, v in stats.items()}
        g["compile_causes"] = {k: v.get("causes") for k, v in stats.items()}
    except Exception as e:  # noqa: BLE001
        g["compile_stats"] = f"ERR {type(e).__name__}: {e}"[:200]
    try:
        import torch
        tree = getattr(torch._inductor, "cudagraph_trees", None)
        g["inductor_tree_managers"] = None if tree is None else len(getattr(tree, "local", None).__dict__)
    except Exception:
        pass
    res["block_graphs"] = g
    res["env_block"] = {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_BLOCK") or k.startswith("UNSLOTH_MUON")}


def _cfg_kw(out_dir, steps, optim, packing = False):
    return dict(output_dir = str(out_dir), per_device_train_batch_size = 4, gradient_accumulation_steps = 1,
                max_steps = steps, learning_rate = 1e-3, logging_steps = 1, bf16 = True, fp16 = False,
                report_to = "none", seed = 0, save_strategy = "no", dataset_num_proc = 1, warmup_steps = 0,
                optim = optim, lr_scheduler_type = "constant")


def _sft(model, tt, out_dir, steps, optim, packing = False):
    from trl import SFTConfig, SFTTrainer
    kw = _cfg_kw(out_dir, steps, optim)
    kw.update(dataset_text_field = "text", max_length = 128)
    if packing:
        kw.update(packing = True)
    timer = _step_timer()
    tr = SFTTrainer(model = model, train_dataset = _ds(tt, 128 if packing else 64), processing_class = tt,
                    args = SFTConfig(**kw), callbacks = [timer])
    return tr, timer


def _train_record(res, model, tt, args, optim, packing):
    import torch
    torch.cuda.reset_peak_memory_stats()
    tr, timer = _sft(model, tt, args.out.parent / (args.out.stem + "_tr"), args.steps, optim, packing)
    res["stage"] = "train"
    res["args_optim"] = str(tr.args.optim)
    res["padding_free"] = getattr(tr.args, "padding_free", None)
    tr.train()
    res["losses"], res["grad_norms"] = _hist(tr)
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    opt = getattr(tr.optimizer, "optimizer", tr.optimizer)
    res["optimizer_class"] = type(opt).__name__
    res["optimizer_module"] = type(opt).__module__
    graph_state(res)


def mode_sft(res, args):
    import torch
    versions(res)
    model, tok = _load(args.model_dir, args.quant, torch.bfloat16)
    res["n_linear4bit"] = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    _train_record(res, model, tt, args, args.optim, args.packing)


def mode_moe(res, args):
    import torch
    from unsloth import FastModel
    versions(res)
    model, tok = FastModel.from_pretrained(MOE_REPO, max_seq_length = 512, dtype = torch.bfloat16,
                                           load_in_4bit = True, full_finetuning = False)
    res["n_linear4bit"] = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
    res["moe_classes"] = sorted({type(m).__name__ for m in model.modules() if "Moe" in type(m).__name__
                                 or "Expert" in type(m).__name__})[:12]
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    _train_record(res, model, tt, args, "adamw_torch", False)


def mode_grpo(res, args):
    import importlib.metadata
    import importlib.util
    import torch
    from datasets import Dataset
    versions(res)
    # Harness: TRL 0.23 imports vllm in grpo_trainer whenever its availability probe says so; record why.
    diag = {}
    try:
        sp = importlib.util.find_spec("vllm")
        diag["find_spec"] = None if sp is None else str(sp.origin or list(sp.submodule_search_locations or []))[:300]
    except Exception as e:  # noqa: BLE001
        diag["find_spec"] = f"ERR {type(e).__name__}: {e}"[:200]
    try:
        diag["metadata_version"] = importlib.metadata.version("vllm")
        d = importlib.metadata.distribution("vllm")
        diag["dist_path"] = str(getattr(d, "_path", ""))[:300]
    except Exception as e:  # noqa: BLE001
        diag["metadata_version"] = f"ERR {type(e).__name__}"
    diag["in_sys_modules"] = repr(sys.modules.get("vllm"))[:200]
    import trl.import_utils as tiu
    diag["trl_vllm_available"] = getattr(tiu, "_vllm_available", None)
    try:
        import vllm  # noqa: F401
        diag["import_vllm"] = "ok"
    except Exception as e:  # noqa: BLE001
        diag["import_vllm"] = f"{type(e).__name__}: {e}"[:200]
        if getattr(tiu, "_vllm_available", False):
            tiu._vllm_available = False
            sys.modules.pop("vllm", None)
            diag["overridden"] = True
    res["vllm_diag"] = diag
    from trl import GRPOConfig, GRPOTrainer
    model, tok = _load(args.model_dir, 16, torch.bfloat16)
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"prompt": [" ".join(d.split()[:8]) for d in make_docs(32, seed = 1)]})

    def reward_len(completions, **kw):
        return [min(len(str(c)), 60) / 60.0 for c in completions]

    def reward_the(completions, **kw):
        return [float(str(c).count("the")) for c in completions]

    kw = _cfg_kw(args.out.parent / (args.out.stem + "_tr"), args.steps, "adamw_torch")
    kw.update(learning_rate = 5e-5, per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 16,
              beta = 0.04, temperature = 1.0)
    try:
        cfg = GRPOConfig(max_prompt_length = 32, **kw)
    except TypeError:
        cfg = GRPOConfig(**kw)
    timer = _step_timer()
    torch.cuda.reset_peak_memory_stats()
    tr = GRPOTrainer(model = model, processing_class = tt, reward_funcs = [reward_len, reward_the], args = cfg,
                     train_dataset = ds, callbacks = [timer])
    res["trainer_class"] = type(tr).__name__
    res["stage"] = "train"
    tr.train()
    logs = [h for h in tr.state.log_history if "loss" in h]
    res["losses"] = [float(h["loss"]) for h in logs]
    res["kl"] = [float(h["kl"]) if h.get("kl") is not None else None for h in logs]
    res["reward"] = [float(h["reward"]) if h.get("reward") is not None else None for h in logs]
    res["log_keys"] = sorted(logs[-1].keys()) if logs else []
    res["step_times"] = timer.times
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["all_finite"] = all(x == x and abs(x) != float("inf") for x in res["losses"] +
                            [v for v in res["kl"] + res["reward"] if v is not None])
    res["env_UNSLOTH_GRPO_KL_CAP"] = os.environ.get("UNSLOTH_GRPO_KL_CAP")
    graph_state(res)


def mode_save(res, args):
    import torch
    import transformers
    versions(res)
    model, tok = _load(args.model_dir, args.quant, torch.bfloat16)
    model = _peft(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tr, _ = _sft(model, tt, args.out.parent / (args.out.stem + "_tr"), 3, "adamw_torch")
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
        fn = getattr(model, "save_pretrained_ggml", None)
        if fn is None:
            from unsloth.save import unsloth_convert_lora_to_ggml_and_save_locally as fn2
            path = fn2(model, str(gdir), tok)
        else:
            path = fn(str(gdir), tok)
        res["lora_gguf_s"] = time.perf_counter() - t
        p = Path(str(path)) if path else None
        if p is None or not p.is_file():
            cands = sorted(gdir.rglob("*.gguf")) if gdir.exists() else []
            p = cands[0] if cands else p
        res["lora_gguf_path"] = str(p)
        res["lora_gguf_bytes"] = p.stat().st_size if p is not None and p.is_file() else None
        try:
            from gguf import GGUFReader
            r = GGUFReader(str(p))
            names = [t.name for t in r.tensors]
            res["lora_gguf_tensors"] = len(names)
            res["lora_gguf_tensor_sample"] = sorted(names)[:6]
            res["lora_gguf_alpha"] = float(r.fields["adapter.lora.alpha"].parts[-1][0]) \
                if "adapter.lora.alpha" in r.fields else None
        except Exception as e:  # noqa: BLE001
            res["lora_gguf_read_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    except Exception as e:  # noqa: BLE001
        res["lora_gguf_error"] = f"{type(e).__name__}: {str(e)[:1200]}"
        res["lora_gguf_traceback"] = traceback.format_exc()[-3000:]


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


MODES = {"sft": mode_sft, "moe": mode_moe, "grpo": mode_grpo, "save": mode_save, "infer": mode_infer}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required = True, choices = tuple(MODES))
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--model-dir", type = Path, required = True)
    ap.add_argument("--quant", type = int, default = 16, choices = (4, 16))
    ap.add_argument("--optim", default = "adamw_torch")
    ap.add_argument("--packing", action = "store_true")
    ap.add_argument("--steps", type = int, default = 20)
    args = ap.parse_args()
    res: dict = {"mode": args.mode, "quant": args.quant, "optim": args.optim, "packing": args.packing,
                 "stage": "start"}
    t0 = time.perf_counter()
    try:
        if args.mode != "moe":
            build_mistral(args.model_dir)
        MODES[args.mode](res, args)
        res["stage"] = "done"
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
        try:
            graph_state(res)
        except Exception:
            pass
    res["wall_s"] = time.perf_counter() - t0
    args.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
