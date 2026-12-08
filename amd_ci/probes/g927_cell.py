#!/usr/bin/env python3
"""G927 feature cells (one per process; JSON to --out, rewritten at every stage; observes only).

Cells (Qwen3 public models, LoRA r16 on q/k/v/o/gate/up/down unless noted, synthetic arithmetic text, seed 3407):
  lora06            Qwen3-0.6B 16-bit LoRA (reference)                     lora17   same on Qwen3-1.7B (offload ref)
  gguf_<Q>          unsloth/Qwen3-0.6B-GGUF <Q> with gguf_packed=True (Studio's path), cached generation check,
                    adapter save;  gguf_<Q>_dense: default (dense) GGUF load
  gguf_q8_0_off     packed Q8_0 + offload_layers=8 (GGUF layers streamed from host)
  off_n             Qwen3-1.7B offload_layers=8 (explicit N)
  off_auto          Qwen3-1.7B offload_layers="auto" with a VRAM ballast leaving --free-gb on the card
  off_moe           tiny Qwen3-MoE offload_layers=1
  disk              Qwen3-1.7B offload_layers=8, UNSLOTH_OFFLOAD_HOST_LIMIT small -> disk tier; spill files tracked
  int8_env          UNSLOTH_LORA_BASE_INT8=1 on Qwen3-0.6B 16-bit LoRA;  int8_name: float8_training="int8_lora"
  fp8_mm            raw torch._scaled_mm e4m3fn / e4m3fnuz tensorwise + rowwise vs bf16
  fp8_load_otf      load_in_fp8=True on Qwen3-0.6B (on the fly);  fp8_load_ckpt: load_in_fp8=True on Qwen3-0.6B-FP8
  fp8_lora          float8_training="fp8_lora" (LoRA, fp8 frozen base)
  full16 / fp8_full_named / fp8_full_cfg   full FT 16-bit / float8_training=True / Float8LinearConfig tensorwise
"""
from __future__ import annotations

import argparse
import faulthandler
import glob
import json
import math
import os
import statistics
import sys
import threading
import time
import traceback

p = argparse.ArgumentParser()
p.add_argument("--cell", required = True)
p.add_argument("--out", required = True)
p.add_argument("--workdir", required = True)
p.add_argument("--steps", type = int, default = 30)
p.add_argument("--free-gb", type = float, default = 4.0)
p.add_argument("--host-limit", default = "350MB")
args = p.parse_args()
faulthandler.enable(all_threads = True)
if os.environ.get("G927_DUMP_EVERY"):
    faulthandler.dump_traceback_later(int(os.environ["G927_DUMP_EVERY"]), repeat = True)
os.makedirs(args.workdir, exist_ok = True)
res: dict = {"cell": args.cell, "argv": sys.argv[1:], "stage": "import", "platform": sys.platform}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPT = "Q: 23 plus 45? A: 68. Q: 31 plus 17? A: 48. Q: 52 plus 36? A:"
EXPECT = "88"
_PEAK = {"rss": 0, "stop": False}


def dump():
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok = True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1, default = str)
    os.replace(tmp, args.out)


def stage(n):
    res["stage"] = n
    dump()


def _rss_sampler():
    try:
        import psutil
        pr = psutil.Process()
    except Exception:
        return
    while not _PEAK["stop"]:
        try:
            _PEAK["rss"] = max(_PEAK["rss"], pr.memory_info().rss)
        except Exception:
            pass
        time.sleep(0.2)


threading.Thread(target = _rss_sampler, daemon = True).start()


def versions():
    import torch, transformers, trl, peft
    import unsloth, unsloth_zoo
    v = dict(torch = torch.__version__, hip = torch.version.hip, cuda = torch.version.cuda,
             transformers = transformers.__version__, trl = trl.__version__, peft = peft.__version__,
             unsloth = unsloth.__version__, unsloth_zoo = unsloth_zoo.__version__,
             unsloth_file = unsloth.__file__, zoo_file = unsloth_zoo.__file__)
    try:
        import torchao
        v["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        v["torchao"] = f"missing ({type(e).__name__})"
    res["versions"] = v
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        res["gpu"], res["arch"] = pr.name, getattr(pr, "gcnArchName", None)
        res["vram_total_gb"] = round(pr.total_memory / 2**30, 2)
        res["is_integrated"] = bool(getattr(pr, "is_integrated", 0))
        res["capability"] = list(torch.cuda.get_device_capability(0))
    try:
        import psutil
        vm = psutil.virtual_memory()
        res["host_ram_total_gb"], res["host_ram_avail_gb_start"] = round(vm.total / 2**30, 1), round(vm.available / 2**30, 1)
    except Exception:
        pass


def mem():
    import torch
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    res["peak_host_rss_gb"] = round(_PEAK["rss"] / 2**30, 3)


def half_dtype():
    import torch
    from unsloth import is_bfloat16_supported
    return torch.bfloat16 if is_bfloat16_supported() else torch.float16


def texts(tok, n = 256):
    import random
    rng = random.Random(0)
    out = []
    for _ in range(n):
        lines = []
        for _ in range(rng.randint(6, 16)):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            lines.append(f"Q: {a} plus {b}? A: {a + b}.")
        out.append(" ".join(lines) + (tok.eos_token or ""))
    return out


def spill_fds(spill_dir):
    """Open files under the spill dir (Linux: /proc/self/fd, including unlinked ones)."""
    out = []
    if not spill_dir:
        return out
    real = os.path.realpath(spill_dir)
    if sys.platform.startswith("linux"):
        for fd in glob.glob("/proc/self/fd/*"):
            try:
                t = os.readlink(fd)
            except OSError:
                continue
            if t.startswith(real):
                out.append(t)
    else:
        try:
            out = [os.path.join(spill_dir, x) for x in os.listdir(spill_dir)]
        except OSError:
            pass
    return out


def swap_stats():
    try:
        from unsloth_zoo.block_swap import _LIVE_SWAPS
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    out = []
    for sw in list(_LIVE_SWAPS):
        try:
            s = sw.stats(reset = False)
        except Exception as e:  # noqa: BLE001
            out.append({"error": repr(e)[:300]})
            continue
        out.append({k: s.get(k) for k in ("total_layers", "prefetch_depth", "host_bytes", "ram_bytes", "pinned_bytes",
                                          "disk_layers", "disk_bytes", "disk_dir", "disk_inplace_bytes", "disk_spill_written",
                                          "disk_reads", "disk_read_bytes", "disk_read_ms", "disk_wait_ms", "disk_promoted")}
                   | {"swapped": len(s.get("swapped") or []), "state_counts": {v: list((s.get("state") or {}).values()).count(v)
                                                                             for v in set((s.get("state") or {}).values())}})
    return out


def train(model, tok, steps, lr, spill_dir = None, bf16 = True, optim = "adamw_torch", gc_probe_step = 5):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    ds = Dataset.from_list([{"text": t} for t in texts(tok)])
    marks: list = []

    class CB(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            torch.cuda.synchronize()
            marks.append(time.perf_counter())

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize()
            marks[-1] = time.perf_counter() - marks[-1]
            if s.global_step == gc_probe_step:
                res["swap_mid"] = swap_stats()
                if spill_dir:
                    res["spill_open_mid"] = spill_fds(spill_dir)
                    try:
                        res["spill_dir_list_mid"] = os.listdir(spill_dir)
                    except OSError as e:
                        res["spill_dir_list_mid"] = repr(e)
                dump()

    half = half_dtype()
    cfg = SFTConfig(dataset_text_field = "text", max_length = 512, per_device_train_batch_size = 4,
                    gradient_accumulation_steps = 1, warmup_steps = 2, max_steps = steps, learning_rate = lr,
                    logging_steps = 1, optim = optim, weight_decay = 0.0, lr_scheduler_type = "linear", seed = 3407,
                    output_dir = os.path.join(args.workdir, "trainer_out"), report_to = "none", save_strategy = "no",
                    bf16 = half == torch.bfloat16, fp16 = half == torch.float16, dataset_num_proc = 1)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    res["train_s"] = round(time.time() - t, 1)
    mem()
    losses = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]
    res["grad_norms_last"] = [None if h.get("grad_norm") is None else float(h["grad_norm"]) for h in trainer.state.log_history if "loss" in h][-3:]
    res["step_s"] = [round(x, 4) for x in marks]
    tail = marks[3:] if len(marks) > 5 else marks
    res["s_per_step"] = round(statistics.median(tail), 4) if tail else None
    res["losses"] = [round(x, 5) for x in losses]
    res["finite"] = bool(losses) and all(math.isfinite(x) for x in losses)
    if losses:
        k = max(1, len(losses) // 5)
        res["loss_first"], res["loss_last"] = round(sum(losses[:k]) / k, 5), round(sum(losses[-k:]) / k, 5)
        res["loss_decreased"] = res["loss_last"] < res["loss_first"]
    return trainer


def gen_check(model, tok, n = 12):
    import torch
    from unsloth import FastLanguageModel
    stage("generate")
    FastLanguageModel.for_inference(model)
    tk = getattr(tok, "tokenizer", tok)
    ids = tk(PROMPT, return_tensors = "pt").input_ids.to("cuda")
    out = {}
    for uc in (True, False):
        try:
            with torch.no_grad():
                g = model.generate(input_ids = ids, max_new_tokens = n, do_sample = False, use_cache = uc,
                                   pad_token_id = tk.pad_token_id or tk.eos_token_id)
            new = g[0, ids.shape[1]:].tolist()
            out["cache" if uc else "nocache"] = {"tokens": new, "text": tk.decode(new)}
        except Exception as e:  # noqa: BLE001
            out["cache" if uc else "nocache"] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
    a, b = out.get("cache", {}), out.get("nocache", {})
    out["match"] = a.get("tokens") is not None and a.get("tokens") == b.get("tokens")
    out["answer_ok"] = EXPECT in (a.get("text") or "")[:8]
    res["gen"] = out
    dump()


def peft(model, **kw):
    from unsloth import FastLanguageModel
    stage("peft")
    m = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, target_modules = TARGETS,
                                         use_gradient_checkpointing = "unsloth", random_state = 3407, **kw)
    lo = [mm for n, mm in m.named_modules() if hasattr(mm, "base_layer") and hasattr(mm, "lora_A")]
    res["lora_modules"] = len(lo)
    res["base_layer_types"] = sorted({type(mm.base_layer).__name__ for mm in lo})
    res["base_layer_marks"] = sorted({k for mm in lo for k in vars(mm.base_layer) if any(s in k.lower() for s in ("int8", "fp8", "float8"))})[:12]
    w = [getattr(mm.base_layer, "weight", None) for mm in lo[:4]]
    res["base_weight_types"] = sorted({f"{type(x).__name__}:{getattr(x, 'dtype', None)}" for x in w if x is not None})
    rec = None
    obj = m
    for _ in range(4):
        rec = rec or getattr(obj, "_unsloth_fp8_lora_recipe", None)
        obj = getattr(obj, "base_model", None) or getattr(obj, "model", None)
        if obj is None:
            break
    res["fp8_lora_recipe"] = rec
    res["trainable"] = sum(x.numel() for x in m.parameters() if x.requires_grad)
    dump()
    return m


def load(name, **kw):
    import torch
    from unsloth import FastLanguageModel
    stage("load")
    kw.setdefault("max_seq_length", 512)
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(name, **kw)
    res["load_s"] = round(time.time() - t, 1)
    res["load_alloc_gb"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    res["swap_after_load"] = swap_stats()
    dump()
    return model, tok


def gguf_path(quant):
    from huggingface_hub import hf_hub_download
    fname = f"Qwen3-0.6B-{quant}.gguf"
    d = os.path.join(os.environ.get("G927_MODELS", args.workdir), "gguf06")
    return hf_hub_download("unsloth/Qwen3-0.6B-GGUF", fname, local_dir = d), d


def force_open_rocm_gates():
    """G927 probe only: open every ROCm-refused precision gate and the int8 / fp8 LoRA device refusals, to see
    whether the kernels themselves run on this GPU. Never how Unsloth ships."""
    from unsloth.precision import recipes as R
    from unsloth.models import float8_training as F
    opened = []
    for name, rec in R.RECIPES.items():
        g = rec.gates.get("rocm") if hasattr(rec.gates, "get") else None
        if g is not None and g.status == "refused":
            try:
                rec.gates["rocm"] = R.Gate("unprobed", "G927 forced")
            except TypeError:
                gates = dict(rec.gates); gates["rocm"] = R.Gate("unprobed", "G927 forced")
                object.__setattr__(rec, "gates", gates)
            opened.append(name)
    F._is_rocm_torch = lambda t: False
    try:
        from unsloth.kernels import int8_lora as I
        I.int8_lora_supported = lambda d: None
        if hasattr(I, "_device_refusal"):
            I._device_refusal = lambda d: None
    except Exception as e:  # noqa: BLE001
        opened.append(f"int8 patch failed {e!r}"[:200])
    res["forced_open"] = opened
    dump()


def int8_mm_probe():
    import torch
    stage("int8_mm")
    out = {}
    torch.manual_seed(0)
    for (m, k, n) in ((64, 512, 384), (4096, 4096, 4096)):
        a = torch.randint(-127, 128, (m, k), device = "cuda", dtype = torch.int8)
        b = torch.randint(-127, 128, (k, n), device = "cuda", dtype = torch.int8)
        key = f"{m}x{k}x{n}"
        try:
            y = torch._int_mm(a, b)
            torch.cuda.synchronize()
            ref = (a.double() @ b.double())
            exact = bool((y.double() == ref).all())
            t = {}
            for nm, fn in (("int8", lambda: torch._int_mm(a, b)),
                           ("bf16", lambda: a.to(torch.bfloat16) @ b.to(torch.bfloat16))):
                if m < 1024:
                    continue
                x = a.to(torch.bfloat16), b.to(torch.bfloat16)
                f = (lambda: torch._int_mm(a, b)) if nm == "int8" else (lambda: x[0] @ x[1])
                for _ in range(3):
                    f()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    f()
                torch.cuda.synchronize()
                t[nm + "_ms"] = round((time.perf_counter() - t0) / 20 * 1e3, 3)
            out[key] = {"ok": True, "exact_int32": exact, "dtype": str(y.dtype), **t}
        except Exception as e:  # noqa: BLE001
            out[key] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    # Unsloth's own int8 Triton kernels, gates bypassed
    try:
        from unsloth.kernels import int8_lora as I
        out["unsloth_int8_supported_says"] = I.int8_lora_supported(torch.device("cuda"))
    except Exception as e:  # noqa: BLE001
        out["unsloth_int8_import"] = repr(e)[:300]
    res["int8_mm"] = out


def fp8_block_bench():
    """Block-fp8 GEMM routes at Qwen3-0.6B / 1.7B shapes: dequant + bf16 matmul, Unsloth's pointer Triton kernel,
    torchao's autotuned kernel (each in a thread with a deadline; first call includes compile / autotune)."""
    import torch
    import concurrent.futures as cf
    from unsloth.kernels import fp8 as F
    stage("fp8_block_bench")
    out = {"rocm_fp8e4nv_kernel_supported": F._rocm_fp8e4nv_kernel_supported(torch.device("cuda")) if hasattr(F, "_rocm_fp8e4nv_kernel_supported") else None,
           "device_lacks_kernel": F._fp8_device_lacks_kernel(torch.device("cuda")),
           "selected": getattr(F.fp8_block_matmul, "__name__", str(F.fp8_block_matmul))}
    torch.manual_seed(0)
    for (M, K, N) in ((2048, 1024, 3072), (2048, 2048, 6144)):
        x = torch.randn(M, K, device = "cuda", dtype = torch.bfloat16)
        w = torch.randn(N, K, device = "cuda", dtype = torch.bfloat16) * 0.05
        ws = (w.float().reshape(N // 128, 128, K // 128, 128).abs().amax((1, 3)) / 448.0).clamp(min = 1e-12)
        wq = (w.float().reshape(N // 128, 128, K // 128, 128) / ws[:, None, :, None]).clamp(-448, 448).reshape(N, K).to(torch.float8_e4m3fn)
        ref = x.float() @ (wq.float().reshape(N // 128, 128, K // 128, 128) * ws[:, None, :, None]).reshape(N, K).t()
        key = f"{M}x{K}x{N}"
        rec = {}

        def deq():
            W = F._blockwise_weight_dequant_any_shape(wq, ws, [128, 128], torch.bfloat16)
            return x @ W.t()

        def ptr():
            q, sc = F.act_quant(x, 128)
            return F.w8a8_block_fp8_matmul_triton(q, wq, sc, ws, [128, 128], output_dtype = torch.bfloat16)

        def tao():
            q, sc = F.act_quant(x, 128)
            return F.torchao_block_matmul(q, wq, sc, ws, [128, 128], output_dtype = torch.bfloat16)

        for nm, fn in (("dequant_bf16", deq), ("pointer_triton", ptr), ("torchao_autotune", tao)):
            ex = cf.ThreadPoolExecutor(1)
            try:
                t0 = time.perf_counter()
                fut = ex.submit(lambda: (fn(), torch.cuda.synchronize()))
                y = fut.result(timeout = 300)[0]
                first = time.perf_counter() - t0
                for _ in range(2):
                    fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    fn()
                torch.cuda.synchronize()
                rec[nm] = {"first_s": round(first, 2), "ms": round((time.perf_counter() - t0) / 10 * 1e3, 3),
                           "rel_err": round(((y.float() - ref).norm() / ref.norm()).item(), 5)}
            except cf.TimeoutError:
                rec[nm] = {"timeout_s": 300}
                res["fp8_bench"] = {**out, key: rec}
                dump()
                ex.shutdown(wait = False)
                res["fp8_bench"] = {**out, key: rec}
                res["stage"] = "done"
                dump()
                os._exit(0)
            except Exception as e:  # noqa: BLE001
                rec[nm] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            ex.shutdown(wait = False)
            out[key] = rec
            res["fp8_bench"] = out
            dump()


QUANT = {"q4km": "Q4_K_M", "q6k": "Q6_K", "q8_0": "Q8_0", "iq2xxs": "UD-IQ2_XXS", "q5km": "Q5_K_M"}


def run():
    import torch
    torch.manual_seed(3407)
    import unsloth  # noqa: F401
    versions()
    c = args.cell
    half = half_dtype()
    res["half_dtype"] = str(half)
    if c in ("lora06", "lora17"):
        model, tok = load("unsloth/Qwen3-0.6B" if c == "lora06" else "unsloth/Qwen3-1.7B", dtype = half, load_in_4bit = False)
        model = peft(model)
        train(model, tok, args.steps, 2e-4)
        gen_check(model, tok)
    elif c.startswith("gguf_"):
        parts = c.split("_")
        qk = "_".join(x for x in parts[1:] if x not in ("dense", "off"))
        dense, off = "dense" in parts, "off" in parts
        path, d = gguf_path(QUANT[qk])
        res["gguf_file"] = os.path.basename(path)
        kw = {} if dense else {"gguf_packed": True}
        if off:
            kw["offload_layers"] = 8
        model, tok = load(d, gguf_file = os.path.basename(path), **kw)
        try:
            from unsloth.models import gguf_packed as gp
            res["packed"] = bool(gp.is_gguf_packed_model(model))
        except Exception as e:  # noqa: BLE001
            res["packed"] = repr(e)[:200]
        res["model_dtype"] = str(getattr(model, "dtype", None))
        model = peft(model)
        train(model, tok, args.steps, 2e-4)
        res["swap_after_train"] = swap_stats()
        gen_check(model, tok)
        stage("save")
        ad = os.path.join(args.workdir, "adapter")
        model.save_pretrained(ad)
        tok.save_pretrained(ad)
        res["adapter_files"] = {f: os.path.getsize(os.path.join(ad, f)) for f in sorted(os.listdir(ad))}
        try:
            cfgj = json.load(open(os.path.join(ad, "adapter_config.json"), encoding = "utf-8"))
            res["adapter_cfg"] = {k: cfgj.get(k) for k in ("base_model_name_or_path", "r", "target_modules", "peft_type")}
        except Exception as e:  # noqa: BLE001
            res["adapter_cfg"] = repr(e)[:200]
        try:
            from safetensors import safe_open
            with safe_open(os.path.join(ad, "adapter_model.safetensors"), "pt") as f:
                keys = list(f.keys())
                t0 = f.get_tensor([k for k in keys if "lora_B" in k][0])
            res["adapter_tensors"] = len(keys)
            res["adapter_lora_b_nonzero"] = bool(t0.abs().sum() > 0)
        except Exception as e:  # noqa: BLE001
            res["adapter_tensors"] = repr(e)[:200]
    elif c in ("off_n", "off_auto", "disk"):
        kw = {"dtype": half, "load_in_4bit": False}
        spill = None
        if c == "off_auto":
            free, total = torch.cuda.mem_get_info()
            keep = int(args.free_gb * 2**30)
            if free > keep + (1 << 28):
                res["ballast_gb"] = round((free - keep) / 2**30, 2)
                globals()["_BALLAST"] = torch.empty(free - keep, dtype = torch.uint8, device = "cuda")
            res["free_gb_before_load"] = round(torch.cuda.mem_get_info()[0] / 2**30, 2)
            kw["offload_layers"] = "auto"
        else:
            kw["offload_layers"] = 8
        if c == "disk":
            spill = os.environ.get("UNSLOTH_OFFLOAD_DISK_DIR")
            res["spill_dir"] = spill
            res["host_limit"] = os.environ.get("UNSLOTH_OFFLOAD_HOST_LIMIT")
        model, tok = load("unsloth/Qwen3-1.7B", **kw)
        model = peft(model)
        res["swap_after_peft"] = swap_stats()
        train(model, tok, args.steps, 2e-4, spill_dir = spill)
        res["swap_after_train"] = swap_stats()
        gen_check(model, tok)
        if spill:
            res["spill_open_end"] = spill_fds(spill)
    elif c == "off_moe":
        model, tok = load("trl-internal-testing/tiny-Qwen3MoeForCausalLM", dtype = half, load_in_4bit = False, offload_layers = 1)
        res["num_layers"] = getattr(model.config, "num_hidden_layers", None)
        model = peft(model)
        train(model, tok, 12, 1e-3)
        res["swap_after_train"] = swap_stats()
    elif c in ("int8_env", "int8_name"):
        kw = {"dtype": half, "load_in_4bit": False}
        if c == "int8_name":
            kw["float8_training"] = "int8_lora"
        model, tok = load("unsloth/Qwen3-0.6B", **kw)
        model = peft(model)
        train(model, tok, args.steps, 2e-4)
        gen_check(model, tok)
    elif c == "int8_mm":
        int8_mm_probe()
    elif c in ("int8_force", "fp8_lora_force", "fp8_lora_force_notriton"):
        force_open_rocm_gates()
        if c.endswith("_notriton"):
            # probe the planned ROCm path: fp8 quantize through the plain torch cast instead of the PTX Triton kernel
            from unsloth.kernels import fp8_lora as FK
            FK.triton = None
            res["fp8_kernel_triton_off"] = True
        kw = {"dtype": half, "load_in_4bit": False,
              "float8_training": "int8_lora" if c == "int8_force" else "fp8_lora"}
        model, tok = load("unsloth/Qwen3-0.6B", **kw)
        model = peft(model)
        train(model, tok, args.steps, 2e-4)
        gen_check(model, tok)
    elif c == "fp8_mm":
        stage("scaled_mm")
        out = {}
        torch.manual_seed(0)
        a = torch.randn(256, 512, device = "cuda", dtype = torch.bfloat16)
        b = torch.randn(384, 512, device = "cuda", dtype = torch.bfloat16)
        ref = (a.float() @ b.float().t())
        for dn in ("float8_e4m3fn", "float8_e4m3fnuz"):
            dt = getattr(torch, dn, None)
            if dt is None:
                out[dn] = {"error": "dtype missing"}
                continue
            fmax = torch.finfo(dt).max
            for mode in ("tensorwise", "rowwise"):
                try:
                    if mode == "tensorwise":
                        sa = (a.abs().amax().float() / fmax).reshape(())
                        sb = (b.abs().amax().float() / fmax).reshape(())
                        qa, qb = (a.float() / sa).to(dt), (b.float() / sb).to(dt)
                    else:
                        sa = (a.abs().amax(1, keepdim = True).float() / fmax)
                        sb = (b.abs().amax(1, keepdim = True).float() / fmax)
                        qa, qb = (a.float() / sa).to(dt), (b.float() / sb).to(dt)
                        sb = sb.t()
                    y = torch._scaled_mm(qa, qb.t(), scale_a = sa, scale_b = sb, out_dtype = torch.bfloat16)
                    torch.cuda.synchronize()
                    err = ((y.float() - ref).norm() / ref.norm()).item()
                    out[f"{dn}/{mode}"] = {"ok": True, "rel_err": round(err, 5), "finite": bool(torch.isfinite(y).all())}
                except Exception as e:  # noqa: BLE001
                    out[f"{dn}/{mode}"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        res["scaled_mm"] = out
    elif c == "fp8_bench":
        fp8_block_bench()
    elif c in ("fp8_load_otf", "fp8_load_ckpt", "fp8_load_ckpt_deq", "fp8_load_ckpt_ptr"):
        name = "unsloth/Qwen3-0.6B" if c == "fp8_load_otf" else "unsloth/Qwen3-0.6B-FP8"
        from unsloth.kernels import fp8 as F
        if c.endswith("_deq"):
            # route: dequant + 16-bit matmul (what pre-sm89 CUDA gets)
            F._fp8_device_lacks_kernel = lambda d: True
            res["route"] = "dequant"
        elif c.endswith("_ptr"):
            F.fp8_block_matmul = F.w8a8_block_fp8_matmul_triton
            res["route"] = "pointer_triton"
        res["selected"] = getattr(F.fp8_block_matmul, "__name__", None)
        model, tok = load(name, load_in_fp8 = True, load_in_4bit = False)
        model = peft(model)
        train(model, tok, args.steps, 2e-4)
        gen_check(model, tok)
    elif c == "fp8_lora":
        model, tok = load("unsloth/Qwen3-0.6B", dtype = half, load_in_4bit = False, float8_training = "fp8_lora")
        model = peft(model)
        train(model, tok, args.steps, 2e-4)
        gen_check(model, tok)
    elif c in ("full16", "fp8_full_named", "fp8_full_cfg"):
        kw = {"dtype": half, "load_in_4bit": False, "full_finetuning": True}
        if c == "fp8_full_named":
            kw["float8_training"] = True
        elif c == "fp8_full_cfg":
            from torchao.float8 import Float8LinearConfig
            kw["float8_training"] = Float8LinearConfig.from_recipe_name("tensorwise")
        model, tok = load("unsloth/Qwen3-0.6B", **kw)
        try:
            res["linear_types"] = sorted({type(mm).__name__ for mm in model.modules() if "Linear" in type(mm).__name__})
        except Exception:
            pass
        train(model, tok, 20, 2e-5)
    else:
        raise SystemExit(f"unknown cell {c}")
    res["stage"] = "done"


try:
    run()
except BaseException as e:  # noqa: BLE001
    res["error_type"] = type(e).__name__
    res["error"] = str(e)[:1500]
    res["traceback"] = traceback.format_exc()[-4000:]
    res["unsloth_message"] = str(e).strip().startswith("Unsloth")
    try:
        mem()
    except Exception:
        pass
_PEAK["stop"] = True
dump()
