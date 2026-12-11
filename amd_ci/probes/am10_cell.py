#!/usr/bin/env python3
"""One arm: Qwen3.5-0.8B (packed GGUF Q4_K_M or bf16) LoRA SFT, offload_layers='auto', a few steps, with
Unsloth block compile on or off as the parent set UNSLOTH_BLOCK_COMPILE. Observes only: per-step seconds,
where the wall time of each step went (all-thread stack sampler), Dynamo / Inductor counters, compile_times,
Triton kernels built, the Inductor config in effect, block-compile stats."""
import argparse, collections, json, os, sys, threading, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--kind", choices = ["gguf", "hf"], default = "gguf")
ap.add_argument("--steps", type = int, default = 5)
ap.add_argument("--max-mem", default = "")
ap.add_argument("--no-autotune", action = "store_true")
ap.add_argument("--compile-threads", type = int, default = 0)
ap.add_argument("--optim", default = "adamw_8bit")
a = ap.parse_args()
res = {"stage": "start", "argv": sys.argv[1:], "UNSLOTH_BLOCK_COMPILE": os.environ.get("UNSLOTH_BLOCK_COMPILE"),
       "cpu_count": os.cpu_count()}
try:
    res["sched_cpus"] = len(os.sched_getaffinity(0))
except Exception:
    pass


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, default = str)


# ---- all-thread stack sampler: what is the process doing, per training step ----
CUR = ["load"]
SAMPLES = collections.defaultdict(collections.Counter)
TOPF = collections.defaultdict(collections.Counter)
_PRIO = ["autotune", "triton_compile", "kernel_wait", "inductor", "aot", "dynamo", "run"]


def _classify(frame):
    f = frame
    while f is not None:
        fn = f.f_code.co_filename.replace("\\", "/")
        name = f.f_code.co_name
        if name in ("benchmark_all_configs", "autotune_to_one_config", "coordinate_descent_tuning", "bench", "benchmark_gpu", "do_bench"):
            return "autotune", f"{fn.split('/')[-1]}:{name}"
        if "triton/compiler" in fn or "triton/backends" in fn or name in ("precompile", "_precompile_config", "_precompile_worker"):
            return "triton_compile", f"{fn.split('/')[-1]}:{name}"
        if "torch/_inductor/async_compile" in fn or "compile_worker" in fn or "codecache" in fn:
            return "kernel_wait", f"{fn.split('/')[-1]}:{name}"
        f = f.f_back
    f = frame
    while f is not None:
        fn = f.f_code.co_filename.replace("\\", "/")
        if "torch/_inductor" in fn:
            return "inductor", f"{fn.split('/')[-1]}:{f.f_code.co_name}"
        if "torch/_functorch" in fn:
            return "aot", f"{fn.split('/')[-1]}:{f.f_code.co_name}"
        if "torch/_dynamo" in fn:
            return "dynamo", f"{fn.split('/')[-1]}:{f.f_code.co_name}"
        f = f.f_back
    return "run", f"{frame.f_code.co_filename.replace(chr(92), '/').split('/')[-1]}:{frame.f_code.co_name}"


def _sampler():
    me = threading.get_ident()
    while True:
        time.sleep(0.5)
        best = None
        try:
            for tid, fr in sys._current_frames().items():
                if tid == me:
                    continue
                cat, top = _classify(fr)
                if cat == "run" and tid != threading.main_thread().ident:
                    continue  # idle helper threads
                if best is None or _PRIO.index(cat) < _PRIO.index(best[0]):
                    best = (cat, top)
        except Exception:
            continue
        if best:
            SAMPLES[CUR[0]][best[0]] += 1
            TOPF[CUR[0]][best[1]] += 1


threading.Thread(target = _sampler, daemon = True).start()

# ---- every in-process triton.compile: kernel, caller (inductor or a hand-written kernel), seconds ----
COMPILES = []


def _install_compile_hook():
    import triton, triton.compiler as tc, triton.compiler.compiler as tcc
    orig = tcc.compile

    def compile(src, *args, **kwargs):
        t0 = time.time()
        try:
            return orig(src, *args, **kwargs)
        finally:
            dt = time.time() - t0
            name = getattr(src, "name", None) or getattr(getattr(src, "fn", None), "__name__", None) or str(src)[:80]
            origin, f = "other", sys._getframe(1)
            while f is not None:
                fn = f.f_code.co_filename.replace("\\", "/")
                if "torch/_inductor" in fn:
                    origin = "inductor:" + fn.split("/")[-1] + ":" + f.f_code.co_name
                    break
                if "/unsloth_zoo/" in fn or "/unsloth/" in fn:
                    origin = "unsloth:" + fn.split("/")[-1] + ":" + f.f_code.co_name
                    break
                f = f.f_back
            spec = ""
            try:
                if any(t in str(name) for t in ("dhu", "prepare_wy", "causal_conv1d", "dqkwg", "dv_local")):
                    spec = (" CE " + str(getattr(src, "constexprs", ""))[:1500]
                            + " AT " + str(getattr(src, "attrs", ""))[:3000])
            except Exception as e:
                spec = repr(e)[:80]
            COMPILES.append((CUR[0], str(name)[:90], origin, round(dt, 3), threading.current_thread() is threading.main_thread(), spec[:4600]))
    tcc.compile = compile
    tc.compile = compile
    triton.compile = compile


LAUNCHES = []
_LCOUNT = collections.Counter()
_KOI = ("dhu", "prepare_wy", "dqkwg", "dv_local", "wy_fast", "chunk_bwd")


def _install_launch_hook():
    import triton.runtime.jit as tj
    orig = tj.JITFunction.run

    def run(self, *args, **kwargs):
        try:
            name = self.fn.__name__
            if any(t in name for t in _KOI):
                k = (CUR[0] if not CUR[0].startswith("step") or CUR[0] in ("step1", "step2") else "later", name)
                _LCOUNT[k] += 1
                if _LCOUNT[k] <= 2:
                    info = {}
                    for an, av in zip(self.arg_names, args):
                        if hasattr(av, "data_ptr"):
                            try:
                                info[an] = [av.data_ptr() % 16, av.untyped_storage().nbytes(), av.storage_offset(), str(av.dtype)[6:], list(av.shape)]
                            except Exception as e:
                                info[an] = repr(e)[:60]
                        elif isinstance(av, (int, bool)) and not isinstance(av, bool):
                            info[an] = av
                    LAUNCHES.append((k[0], name, info, {kk: (vv if isinstance(vv, (int, float, str, bool)) else type(vv).__name__) for kk, vv in kwargs.items() if kk != "grid"}))
        except Exception:
            pass
        return orig(self, *args, **kwargs)
    tj.JITFunction.run = run


def _dump_autotuners():
    import gc
    from triton.runtime.autotuner import Autotuner
    out = []
    for o in gc.get_objects():
        try:
            if not isinstance(o, Autotuner):
                continue
            base = getattr(o, "base_fn", None) or getattr(o.fn, "fn", o.fn)
            mod = getattr(base, "__module__", "?")
            if not str(mod).startswith("fla"):
                continue
            tim = getattr(o, "configs_timings", None) or {}
            out.append({"name": getattr(base, "__name__", "?"), "module": mod, "n_configs": len(o.configs),
                        "configs": [str(c) for c in o.configs][:40],
                        "cache": {str(k)[:200]: str(v) for k, v in list(dict.items(o.cache))[:6]},
                        "timings": {str(c): [round(float(x), 5) for x in (t if isinstance(t, (list, tuple)) else [t])] for c, t in tim.items()},
                        "bench_time": getattr(o, "bench_time", None),
                        "best": str(getattr(o, "best_config", None)),
                        "fixed": str(getattr(o, "_unsloth_fixed_config", None)),
                        "has_prune": getattr(o, "early_config_prune", None) is not None})
        except Exception as e:
            out.append({"error": repr(e)[:200]})
    return out


try:
    if os.environ.get("AM10_LAUNCH_HOOK") == "1":
        _install_launch_hook()
    res["launch_hook"] = os.environ.get("AM10_LAUNCH_HOOK") == "1"
except Exception as e:
    res["launch_hook"] = repr(e)[:200]

try:
    _install_compile_hook()
    res["compile_hook"] = True
except Exception as e:
    res["compile_hook"] = repr(e)[:200]


def _compile_summary():
    out = {}
    for phase, name, origin, dt, main, *_ in COMPILES:
        key = phase if phase in ("step1", "step2", "selfcheck") else ("load" if phase == "load" else "later")
        d = out.setdefault(key, {"n": 0, "s": 0.0, "slow_n": 0, "by_origin": {}})
        d["n"] += 1; d["s"] = round(d["s"] + dt, 2)
        d["slow_n"] += dt > 0.05
        o = d["by_origin"].setdefault(origin.split(":")[0] + ":" + origin.split(":")[1] if ":" in origin else origin, [0, 0.0])
        o[0] += 1; o[1] = round(o[1] + dt, 2)
    return out


try:
    import unsloth
    import torch
    from unsloth import FastLanguageModel
    import unsloth.models._gdn_op as _gop
    _orig_fla_ops, _orig_conv_sc = _gop._fla_ops, _gop.conv_self_check

    def _fla_ops_phase(*a_, **k_):
        prev = CUR[0]; CUR[0] = "selfcheck"
        try:
            return _orig_fla_ops(*a_, **k_)
        finally:
            CUR[0] = prev

    def _conv_phase(*a_, **k_):
        prev = CUR[0]; CUR[0] = "selfcheck"
        try:
            return _orig_conv_sc(*a_, **k_)
        finally:
            CUR[0] = prev
    _gop._fla_ops, _gop.conv_self_check = _fla_ops_phase, _conv_phase
    res["fla_autotune_env"] = os.environ.get("UNSLOTH_FLA_AUTOTUNE")
    if os.environ.get("AM9_NO_VARLEN_CHECK") == "1":
        import unsloth.models._gdn_op as _go
        _go._self_check_varlen = lambda *a, **k: False
        res["varlen_check_patched"] = True
    import torch._inductor.config as icfg
    if a.no_autotune:
        icfg.triton.autotune_pointwise = False
        icfg.max_autotune = False
        icfg.max_autotune_pointwise = False
        icfg.coordinate_descent_tuning = False
    if a.compile_threads:
        icfg.compile_threads = a.compile_threads
    res.update(unsloth_file = unsloth.__file__, torch = torch.__version__, hip = torch.version.hip,
               device = torch.cuda.get_device_name(0))
    try:
        import triton
        res["triton"] = getattr(triton, "__version__", "?")
    except Exception as e:
        res["triton"] = f"none: {e!r}"[:200]
    cfg_keys = ["compile_threads", "max_autotune", "max_autotune_pointwise", "coordinate_descent_tuning",
                "epilogue_fusion", "shape_padding", "emulate_precision_casts", "worker_start_method", "fx_graph_cache",
                "autotune_local_cache", "benchmark_kernel", "triton.autotune_pointwise", "triton.cudagraphs",
                "triton.autotune_at_compile_time", "triton.max_tiles", "triton.multi_kernel"]
    ic = {}
    for k in cfg_keys:
        o = icfg
        try:
            for part in k.split("."):
                o = getattr(o, part)
            ic[k] = o
        except Exception:
            ic[k] = "?"
    res["inductor_config"] = ic
    dc = torch._dynamo.config
    res["dynamo_config"] = {k: getattr(dc, k, "?") for k in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit",
                                                              "automatic_dynamic_shapes", "assume_static_by_default",
                                                              "force_parameter_static_shapes", "inline_inbuilt_nn_modules")}
    res["stage"] = "load"; save()
    t = time.time()
    kw = dict(max_seq_length = 1024, load_in_4bit = False, offload_layers = "auto")
    if a.kind == "gguf":
        kw.update(model_name = "unsloth/Qwen3.5-0.8B-GGUF", gguf_file = "Qwen3.5-0.8B-Q4_K_M.gguf", gguf_packed = True)
    else:
        kw.update(model_name = "unsloth/Qwen3.5-0.8B", dtype = torch.bfloat16)
    if a.max_mem:
        kw["max_memory"] = {0: a.max_mem}
    model, tok = FastLanguageModel.from_pretrained(**kw)
    if hasattr(tok, "tokenizer"):
        tok = tok.tokenizer
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth", random_state = 3407)
    res["load_s"] = round(time.time() - t, 1)
    sw = getattr(model, "_unsloth_block_swap", None) or getattr(getattr(model, "base_model", None), "_unsloth_block_swap", None)
    res["swap_indices"] = list(getattr(sw, "indices", []) or [])
    res["n_layers"] = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    try:
        lt = getattr(model.config, "layer_types", None) or getattr(getattr(model.config, "text_config", None), "layer_types", None)
        res["layer_types"] = dict(collections.Counter(lt)) if lt else None
    except Exception:
        pass
    from datasets import Dataset
    words = ("the quick brown fox jumps over the lazy dog while seven wizards quietly judge boxing matches "
             "under a pale moon and rivers carry stones toward distant valleys").split()
    texts = []
    for i in range(200):
        n = 150 + (i * 97) % 600
        texts.append(" ".join(words[(i * 7 + j * 3) % len(words)] for j in range(n)))
    ds = Dataset.from_dict({"text": texts})
    from trl import SFTTrainer, SFTConfig
    from transformers import TrainerCallback
    from torch._dynamo.utils import counters
    steps, snaps = [], {}

    def snap():
        out = {k: dict(v) for k, v in counters.items() if v}
        try:
            from torch._inductor import metrics
            out["generated_kernel_count"] = metrics.generated_kernel_count
        except Exception:
            pass
        tdir = os.environ.get("TRITON_CACHE_DIR")
        if tdir and os.path.isdir(tdir):
            n = 0
            for _r, _d, fs in os.walk(tdir):
                n += sum(1 for x in fs if x.endswith((".hsaco", ".cubin")))
            out["triton_binaries"] = n
        try:
            out["compile_times"] = torch._dynamo.utils.compile_times(repr = "str", aggregate = True)[:6000]
        except Exception as e:
            out["compile_times"] = repr(e)[:300]
        return out

    class CB(TrainerCallback):
        def on_step_begin(self, args, state, control, **k):
            torch.cuda.synchronize(); self.t = time.time(); CUR[0] = f"step{state.global_step + 1}"

        def on_step_end(self, args, state, control, **k):
            torch.cuda.synchronize(); steps.append(round(time.time() - self.t, 3))
            print(f"STEPTIME {state.global_step} {steps[-1]:.2f}", flush = True)
            if state.global_step in (1, 2):
                snaps[f"after_step{state.global_step}"] = snap()
            CUR[0] = "between"
            res["step_s"] = steps; res["snaps"] = snaps
            res["samples"] = {k: dict(v) for k, v in SAMPLES.items()}
            save()

    cfg = SFTConfig(dataset_text_field = "text", max_length = 1024, per_device_train_batch_size = 1,
                    gradient_accumulation_steps = 2, max_steps = a.steps, learning_rate = 2e-4, logging_steps = 1,
                    optim = a.optim, seed = 3407, output_dir = "outputs", report_to = "none",
                    lr_scheduler_type = "linear", warmup_steps = 1, bf16 = True, dataloader_num_workers = 0,
                    dataset_num_proc = 1, packing = False)
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    res["stage"] = "train"; save()
    t = time.time()
    tr.train()
    res["train_s"] = round(time.time() - t, 1)
    res["losses"] = [h["loss"] for h in tr.state.log_history if "loss" in h]
    res["step_s"] = steps
    res["snaps"] = snaps
    res["final"] = snap()
    try:
        from unsloth.models._block_compile import get_block_compile_stats
        res["block_stats"] = get_block_compile_stats()
    except Exception as e:
        res["block_stats"] = repr(e)[:300]
    import hashlib
    h = hashlib.sha256(); tot = 0.0
    for n_, p_ in sorted(model.named_parameters(), key = lambda kv: kv[0]):
        if p_.requires_grad:
            h.update(p_.detach().float().cpu().numpy().tobytes()); tot += float(p_.detach().double().abs().sum())
    res["lora_sha"] = h.hexdigest()[:16]; res["lora_abs_sum"] = tot
    res["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    res["stage"] = "done"
except BaseException as e:
    res["error"] = repr(e)[:1500]
    res["traceback"] = traceback.format_exc()[-4000:]
res["samples"] = {k: dict(v) for k, v in SAMPLES.items()}
res["top_frames"] = {k: dict(v.most_common(12)) for k, v in TOPF.items()}
res["compiles"] = _compile_summary()
res["slowest_compiles"] = sorted(COMPILES, key = lambda c: -c[3])[:60]
res["all_compiles"] = COMPILES[:400]
try:
    from unsloth.models._block_compile import get_gdn_stats
    res["gdn_stats"] = get_gdn_stats()
    import unsloth.models._gdn_op as _go2
    res["gdn_varlen_ok"] = _go2.varlen_ok()
except Exception as e:
    res["gdn_stats"] = repr(e)[:200]
try:
    res["autotuners"] = _dump_autotuners()
except Exception as e:
    res["autotuners"] = repr(e)[:300]
res["launches"] = LAUNCHES[:300]
res["compiled_names_step1"] = sorted({c[1] for c in COMPILES if c[0] == "step1"})[:300]
save()
