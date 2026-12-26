"""What piles up over a run. `python pile.py` = set-up + every phase in its own process; `--phase ours:sft` = one phase.
Phases: <arm>:<kind>, arm = ours | trl (plain TRL + PEFT + bnb, unsloth never imported),
kind = sft dpo kto orpo vsft (60 steps, eval every 5, save every 10, then 4 more trainers of 10 steps on the same model),
       gen (one trainer: train, generate, three times), reload (load + train, 4 times), quiet (300 steps, light counters only, no gc.collect)."""
import collections, functools, gc, json, os, statistics, subprocess, sys, time, traceback, types, weakref

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PILE_OUT", os.path.join(HERE, "pile_out"))
ZOO = os.environ.get("ZOO_SHA", "57bf023e32")
US = os.environ.get("US_SHA", "a44835c631")
STEPS = int(os.environ.get("PILE_STEPS", "60"))
SAMPLES = {1, 2, 10, 30, 60}
TEXT = "trl-internal-testing/tiny-Qwen3ForCausalLM"
VISION = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
PHASES = ["ours:sft", "trl:sft", "ours:dpo", "trl:dpo", "ours:kto", "trl:kto", "ours:orpo", "trl:orpo", "ours:gen", "trl:gen",
          "ours:quiet", "trl:quiet", "ours:reload", "trl:reload", "ours:vsft", "trl:vsft"]


def sh(cmd):
    print("$", cmd, flush = True)
    return subprocess.run(cmd, shell = True).returncode


def main():
    os.makedirs(OUT, exist_ok = True)
    if not os.environ.get("PILE_NO_SETUP"):
        import shutil
        uv = "uv" if shutil.which("uv") else f"{sys.executable} -m uv"
        if not shutil.which("uv"):
            sh(f"{sys.executable} -m pip install -q uv")
        src = (f'"unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@{ZOO}" '
               f'"unsloth @ git+https://github.com/unslothai/unsloth@{US}"')
        rc = sh(f"{uv} pip install -q --python {sys.executable} bitsandbytes psutil pillow {src}")
        if rc:
            sys.exit(f"install failed rc={rc}")
        sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    sh(f"{sys.executable} -c \"import importlib.metadata as m;print({{p:m.version(p) for p in "
       "('torch','transformers','trl','peft','accelerate','datasets','bitsandbytes','unsloth','unsloth_zoo')})\"")
    env = dict(os.environ, PYTHONUNBUFFERED = "1", PILE_OUT = OUT, TOKENIZERS_PARALLELISM = "false", WANDB_DISABLED = "true")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"].split(",")[0]
    failed = []
    for ph in (os.environ.get("PILE_PHASES") or ",".join(PHASES)).split(","):
        t = time.time()
        log = os.path.join(OUT, ph.replace(":", "_") + ".log")
        with open(log, "w") as f:
            try:
                rc = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--phase", ph], env = env, stdout = f,
                                    stderr = subprocess.STDOUT, timeout = 900).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        print(f"PHASE {ph} rc={rc} {time.time() - t:.0f}s", flush = True)
        if rc:
            failed.append(ph)
            print("".join(open(log, errors = "replace").readlines()[-25:]), flush = True)
        else:
            print("".join(x for x in open(log, errors = "replace") if x.startswith("##")), flush = True)
    print("FAILED:", failed, flush = True)
    sys.exit(1 if failed else 0)


# ---------------------------------------------------------------- counters
CONTAINERS = (dict, list, set, collections.deque, weakref.WeakKeyDictionary, weakref.WeakValueDictionary, weakref.WeakSet)
PACKAGES = ("unsloth", "unsloth_zoo", "trl", "transformers", "accelerate", "peft", "bitsandbytes", "torch")


def reach(fn, limit = 3000):
    """(depth, nodes) of the functions reachable through __wrapped__, partial, bound methods and closure cells."""
    seen, level, depth = set(), [fn], 0
    while level and len(seen) < limit:
        nxt = []
        for f in level:
            if id(f) in seen:
                continue
            seen.add(id(f))
            if isinstance(f, types.MethodType):
                nxt.append(f.__func__)
                continue
            if isinstance(f, functools.partial):
                nxt += [f.func] + [a for a in f.args if isinstance(a, (types.FunctionType, types.MethodType, functools.partial))]
                continue
            w = getattr(f, "__wrapped__", None) if isinstance(f, (types.FunctionType, functools.partial)) else None
            if w is not None:
                nxt.append(w)
            for c in getattr(f, "__closure__", None) or ():
                try:
                    v = c.cell_contents
                except ValueError:
                    continue
                if isinstance(v, (types.FunctionType, types.MethodType, functools.partial)):
                    nxt.append(v)
        nxt = [f for f in nxt if id(f) not in seen]
        if nxt:
            depth += 1
        level = nxt
    return depth, len(seen)


def walk_containers():
    out = {}
    for name, mod in list(sys.modules.items()):
        if mod is None or name.split(".")[0] not in PACKAGES or not isinstance(mod, types.ModuleType):
            continue
        for k, v in list(vars(mod).items()):
            try:
                if isinstance(v, CONTAINERS):
                    if not k.startswith("__"):
                        out[f"{name}.{k}"] = len(v)
                elif isinstance(v, functools._lru_cache_wrapper):     # no getattr on unknown objects: torch.utils.mkldnn keeps the traceback
                    out[f"{name}.{k}()lru"] = v.cache_info().currsize
                elif isinstance(v, type) and v.__module__ == name:
                    for kk, vv in list(vars(v).items()):
                        if isinstance(vv, CONTAINERS) and not kk.startswith("__"):
                            out[f"{name}.{k}.{kk}"] = len(vv)
                elif isinstance(v, types.FunctionType) and v.__module__ == name:
                    for kk, vv in list(vars(v).items()):
                        if isinstance(vv, CONTAINERS):
                            out[f"{name}.{k}.{kk}"] = len(vv)
                    if name.startswith("unsloth"):
                        for n, c in zip(v.__code__.co_freevars, v.__closure__ or ()):
                            try:
                                if isinstance(c.cell_contents, CONTAINERS):
                                    out[f"{name}.{k}<{n}>"] = len(c.cell_contents)
                            except ValueError:
                                pass
            except Exception:
                pass
    return out


HOOKS = ["_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
         "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"]
TRAINER_FNS = ["train", "_inner_training_loop", "training_step", "compute_loss", "evaluate", "evaluation_loop", "prediction_step",
               "get_batch_samples", "_save_checkpoint", "_save", "save_model", "log", "create_optimizer", "__init__", "_save_rng_state",
               "_save_optimizer_and_scheduler", "get_train_dataloader", "get_eval_dataloader", "_prepare_inputs", "store_metrics",
               "concatenated_forward", "get_batch_loss_metrics", "_prepare_dataset", "_compute_loss"]


def light():
    import psutil, torch
    p = psutil.Process()
    d = {"rss_mb": round(p.memory_info().rss / 2**20, 1), "fds": p.num_fds(), "threads": p.num_threads(), "children": len(p.children(recursive = True)),
         "gc_count": gc.get_count(), "frozen": gc.get_freeze_count(), "gc_on": gc.isenabled()}
    if torch.cuda.is_available():
        d["cuda_alloc_kb"] = torch.cuda.memory_allocated() // 1024
        d["cuda_reserved_kb"] = torch.cuda.memory_reserved() // 1024
        d["cuda_blocks"] = torch.cuda.memory_stats().get("active.all.current")
    return d


def full(model, trainer = None, tag = ""):
    import torch
    t0 = time.perf_counter()
    s = light()
    s["tag"], s["garbage_collected"] = tag, gc.collect()
    s["rss_after_collect"] = light()["rss_mb"]
    hooks = {}
    for h in HOOKS:
        sizes = {n: len(getattr(m, h, None) or ()) for n, m in model.named_modules()}
        top = max(sizes, key = sizes.get)
        hooks[h] = {"sum": sum(sizes.values()), "max": sizes[top], "at": top}
    ph = [len(p._backward_hooks or ()) + len(getattr(p, "_post_accumulate_grad_hooks", None) or ()) for p in model.parameters()]
    hooks["param_hooks"] = {"sum": sum(ph), "max": max(ph or [0])}
    s["hooks"] = hooks
    names = collections.Counter()
    for m in model.modules():
        for h in HOOKS:
            for f in (getattr(m, h, None) or {}).values():
                f = getattr(f, "hook", f)
                names[f"{h}:{getattr(f, '__module__', '')}.{getattr(f, '__qualname__', type(f).__name__)}"] += 1
    s["hook_names"] = dict(names)
    fns = {}
    for n, m in model.named_modules():
        cand = {k: v for k, v in vars(m).items() if isinstance(v, (types.FunctionType, types.MethodType, functools.partial))}
        cand["cls.forward"] = type(m).forward
        if n.count(".") <= 2:
            for k in ("generate", "save_pretrained", "state_dict", "for_training", "enable_input_require_grads", "gradient_checkpointing_enable"):
                f = getattr(type(m), k, None)
                if f is not None:
                    cand["cls." + k] = f
        for k, f in cand.items():
            fns[f"{n}|{k}"] = reach(f)
    holders = {"trl_sft": getattr(sys.modules.get("trl"), "SFTTrainer", None)}
    if trainer is not None:
        for k, v in vars(trainer).items():
            if isinstance(v, (types.FunctionType, types.MethodType, functools.partial)):
                fns[f"trainer|{k}"] = reach(v)
        holders["trainer_cls"] = type(trainer)
        for obj, k in ((trainer.optimizer, "step"), (trainer.lr_scheduler, "step"), (getattr(trainer.optimizer, "optimizer", None), "step"),
                       (trainer.accelerator, "backward"), (trainer.accelerator, "clip_grad_norm_"), (trainer.accelerator, "unwrap_model")):
            if obj is not None and hasattr(obj, k):
                fns[f"{type(obj).__name__}|{k}"] = reach(getattr(obj, k))
    for hn, cls in holders.items():
        for k in TRAINER_FNS if cls is not None else ():
            if hasattr(cls, k):
                fns[f"{hn}|{k}"] = reach(getattr(cls, k))
    s["fns"] = fns
    s["containers"] = walk_containers()
    inst = collections.Counter()
    for n, m in model.named_modules():
        for k, v in vars(m).items():
            if isinstance(v, CONTAINERS) and k not in HOOKS and k not in ("_parameters", "_modules", "_buffers"):
                inst[f"model.*.{k}"] += len(v)
    if trainer is not None:
        objs = {"trainer": trainer, "accelerator": trainer.accelerator, "state": trainer.state, "collator": trainer.data_collator,
                "optimizer": trainer.optimizer, "callbacks": trainer.callback_handler}
        for on, o in objs.items():
            for k, v in getattr(o, "__dict__", {}).items():
                if isinstance(v, CONTAINERS):
                    inst[f"{on}.{k}"] = len(v)
    s["instances"] = dict(inst)
    ty, fn, ten = collections.Counter(), collections.Counter(), collections.Counter()
    objs = gc.get_objects()
    s["gc_objects"] = len(objs)
    for o in objs:
        t = type(o)
        ty[f"{t.__module__}.{t.__qualname__}"] += 1
        if t is types.FunctionType:
            fn[f"{o.__module__}.{o.__qualname__}:{o.__code__.co_firstlineno}"] += 1
        elif t is types.CodeType:
            pass
        elif issubclass(t, torch.Tensor):
            ten[f"{o.device.type} {t.__name__} {tuple(o.shape)} {o.dtype}"] += 1
    del objs
    o = None
    s["types"], s["functions"] = dict(ty.most_common(400)), {k: v for k, v in fn.items() if v > 1}
    s["tensors"] = dict(ten.most_common(200))
    dyn = sys.modules.get("torch._dynamo.utils")
    if dyn is not None:
        s["dynamo"] = {k: (dict(v) if k in ("stats", "frames") else len(v)) for k, v in dyn.counters.items()}
    bc = sys.modules.get("unsloth.models._block_compile")
    st = getattr(bc, "_CUDAGRAPH_STATE", None)
    if st is not None:
        s["cudagraphs"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else (len(v) if hasattr(v, "__len__") else type(v).__name__))
                           for k, v in st.items()}
    s["sample_s"] = round(time.perf_counter() - t0, 2)
    return s


# ---------------------------------------------------------------- models, data, trainers
def load(arm, vision):
    import torch
    cuda = torch.cuda.is_available()
    name = VISION if vision else TEXT
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if arm == "ours":
        from unsloth import FastLanguageModel, FastVisionModel
        F = FastVisionModel if vision else FastLanguageModel
        model, tok = F.from_pretrained(name, max_seq_length = 256, load_in_4bit = cuda, dtype = None)
        kw = {} if vision else {"target_modules": targets}
        model = F.get_peft_model(model, r = 8, lora_alpha = 8, lora_dropout = 0, use_gradient_checkpointing = "unsloth", random_state = 0, **kw)
    else:
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        dt = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported(including_emulation = False) else (torch.float16 if cuda else torch.float32)
        kw = dict(quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = dt),
                  device_map = {"": 0}) if cuda else {}
        model = (AutoModelForImageTextToText if vision else AutoModelForCausalLM).from_pretrained(name, dtype = dt, **kw)
        tok = (AutoProcessor if vision else AutoTokenizer).from_pretrained(name)
        if cuda:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(r = 8, lora_alpha = 8, target_modules = targets, task_type = "CAUSAL_LM"))
        model.get_base_model().warnings_issued = {}     # TRL's DPO / ORPO write to it; transformers 5 dropped it
    t = getattr(tok, "tokenizer", tok)
    if t.pad_token is None:
        t.pad_token = t.eos_token
    return model, tok


def data(kind, n):
    from datasets import Dataset
    rows = []
    for i in range(n):
        q, good, bad = f"What is {i} + 2? ", f"The answer is {i + 2}. " * (1 + i % 3), f"It is {i}."
        if kind == "sft":
            rows.append({"text": q + good})
        elif kind == "kto":
            rows.append({"prompt": q, "completion": good if i % 2 else bad, "label": bool(i % 2)})
        elif kind == "vsft":
            from PIL import Image
            img = Image.new("RGB", (56, 56), (i * 7 % 255, 90, 120))
            rows.append({"images": [img], "messages": [
                {"role": "user", "content": [{"type": "image", "text": None}, {"type": "text", "text": q}]},
                {"role": "assistant", "content": [{"type": "text", "text": good}]}]})
        else:
            rows.append({"prompt": q, "chosen": good, "rejected": bad})
    return Dataset.from_list(rows)


def classes(kind):
    import importlib
    name = {"sft": "SFT", "vsft": "SFT", "dpo": "DPO", "kto": "KTO", "orpo": "ORPO"}[kind]
    for m in ("trl", f"trl.experimental.{name.lower()}"):
        try:
            mod = importlib.import_module(m)
            return getattr(mod, name + "Trainer"), getattr(mod, name + "Config")
        except (ImportError, AttributeError):
            continue
    raise ImportError(name)


def build(arm, kind, model, tok, steps, ev, sv, cb):
    import inspect, torch
    T, C = classes(kind)
    cuda = torch.cuda.is_available()
    bf = cuda and torch.cuda.is_bf16_supported(including_emulation = False)
    kw = dict(output_dir = os.path.join(OUT, "ck"), max_steps = steps, per_device_train_batch_size = 2, per_device_eval_batch_size = 2, learning_rate = 1e-4,
              logging_steps = 1, report_to = "none", optim = "adamw_torch", seed = 0, fp16 = cuda and not bf, bf16 = bf, use_cpu = not cuda,
              eval_strategy = "steps" if ev else "no", eval_steps = ev or None, save_strategy = "steps" if sv else "no", save_steps = sv or 500,
              save_total_limit = 2, gradient_checkpointing = True)
    pars = inspect.signature(C.__init__).parameters
    if kind == "sft":
        kw["dataset_text_field"] = "text"
    if "max_length" in pars:
        kw["max_length"] = None if kind == "vsft" else 256
    if kind in ("dpo", "kto", "orpo"):
        for k in ("max_prompt_length", "max_completion_length"):
            if k in pars:
                kw[k] = 128
    extra = {}
    if kind == "vsft" and arm == "ours":
        from unsloth.trainer import UnslothVisionDataCollator
        extra["data_collator"] = UnslothVisionDataCollator(model, tok)
        kw.update(remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True})
    if kind in ("dpo", "kto") and "ref_model" in inspect.signature(T.__init__).parameters:
        extra["ref_model"] = None
    tk = "processing_class" if "processing_class" in inspect.signature(T.__init__).parameters or arm == "ours" else "tokenizer"
    return T(model = model, args = C(**kw), train_dataset = data(kind, 64), eval_dataset = data(kind, 4) if ev else None, callbacks = [cb], **{tk: tok}, **extra)


def make_cb(rec, model, full_at):
    from transformers import TrainerCallback

    class CB(TrainerCallback):
        trainer = None
        def __init__(self):
            self.steps, self.evals, self.t = [], [], None
        def on_step_begin(self, args, state, control, **k):
            self.t = time.perf_counter(); self.c = time.process_time()
        def on_step_end(self, args, state, control, **k):
            self.steps.append((state.global_step, round(time.perf_counter() - self.t, 5), round(time.process_time() - self.c, 5)))
            tr = self.trainer() if self.trainer else None
            if state.global_step in full_at:
                rec["samples"].append(full(model, tr, f"step{state.global_step}"))
            rec["light"].append(("step", state.global_step, light()))
            self.e = time.perf_counter()
        def on_evaluate(self, args, state, control, **k):
            self.evals.append((state.global_step, round(time.perf_counter() - self.e, 4)))
            rec["light"].append(("eval", state.global_step, light()))
        def on_save(self, args, state, control, **k):
            rec["light"].append(("save", state.global_step, light()))
    return CB()


def med(steps, a, b):
    v = [s[1] for s in steps if a <= s[0] <= b]
    return round(statistics.median(v) * 1000, 2) if v else None


def referrers(ref, levels = 5):
    """Who holds it: a few levels of referrers, frames included (a kept traceback holds its frames), our own running frames not."""
    root, out, seen = ref(), [], set()
    if root is None:
        return out
    running, f = set(), sys._getframe()
    while f is not None:
        running.add(id(f)); f = f.f_back
    level = [(root, "trainer")]
    keep = [level, seen, running, out]
    for depth in range(levels):
        nxt = []
        skip = {id(x) for x in keep} | {id(level), id(nxt), id(keep)} | {id(t) for t in level}
        for o, chain in level:
            rs = gc.get_referrers(o)
            skip.add(id(rs))
            for r in rs:
                if id(r) in skip or id(r) in running or id(r) in seen:
                    continue
                seen.add(id(r))
                d = type(r).__qualname__
                if isinstance(r, types.FrameType):
                    d = f"frame {r.f_code.co_filename.split('site-packages/')[-1]}:{r.f_lineno} {r.f_code.co_name}"
                elif isinstance(r, types.TracebackType):
                    d = f"traceback line {r.tb_lineno}"
                elif isinstance(r, (types.FunctionType, types.MethodType)):
                    d += " " + r.__qualname__
                elif isinstance(r, types.GeneratorType):
                    d += " " + r.gi_code.co_qualname
                elif isinstance(r, BaseException):
                    d += " " + repr(r)[:80]
                elif isinstance(r, dict):
                    d += " {" + ",".join(str(k)[:30] for k, v in list(r.items()) if v is o)[:90] + "}"
                    if "__name__" in r:
                        d += f" module {r['__name__']}"
                out.append(f"{depth}: {chain} <- {d}"[:600])
                nxt.append((r, f"{chain} <- {d}"[-300:]))
        rs = r = o = None
        level = nxt[:40]
    return out[:120]


def phase(name):
    arm, kind = name.split(":")
    import torch
    rec = {"phase": name, "samples": [], "light": [], "runs": []}
    path = os.path.join(OUT, name.replace(":", "_") + ".json")
    base = {"gen": "sft", "quiet": "sft", "reload": "sft"}.get(kind, kind)
    if arm == "ours":
        import unsloth  # noqa: F401
        if base == "dpo":
            from unsloth import PatchDPOTrainer
            PatchDPOTrainer()
    try:
        model, tok = load(arm, kind == "vsft")
        if kind != "quiet":
            rec["samples"].append(full(model, None, "loaded"))
        if kind == "reload":
            plan = [(10, 5, 10)] * 4
        elif kind == "gen":
            plan = [(10, 5, 0)]
        elif kind == "quiet":
            plan = [(int(os.environ.get("PILE_QUIET", "300")), 25, 50)]
        else:
            plan = [(STEPS, 5, 10)] + [(10, 5, 10)] * 4
        trainer, old = None, []
        for i, (steps, ev, sv) in enumerate(plan):
            if kind == "reload" and i:
                del trainer, model, tok
                trainer = None
                gc.collect()
                torch.cuda.empty_cache()
                rec["light"].append(("freed", i, light()))
                model, tok = load(arm, False)
            cb = make_cb(rec, model, SAMPLES if i == 0 and kind not in ("gen", "quiet", "reload") else set())
            t0 = time.perf_counter()
            new = build(arm, base, model, tok, steps, ev, sv, cb)
            built = time.perf_counter() - t0
            cb.trainer = weakref.ref(new)
            old.append(weakref.ref(new))
            trainer = new     # the notebook case: the name is bound again, the old trainer should go
            del new
            for r in range(3 if kind == "gen" else 1):
                t0 = time.perf_counter()
                n0 = len(cb.steps)
                trainer.train()
                st = cb.steps[n0:]
                run = {"i": i, "round": r, "build_s": round(built, 3), "train_s": round(time.perf_counter() - t0, 2), "steps": st, "evals": list(cb.evals),
                       "ms_5_15": med(st, 5, 15), "ms_50_60": med(st, 50, 60), "ms_4_10": med(st, 4, 10)}
                cb.evals.clear()
                if kind == "gen":
                    if arm == "ours":
                        from unsloth import FastLanguageModel
                        FastLanguageModel.for_inference(model)
                    else:
                        model.eval()
                    ids = getattr(tok, "tokenizer", tok)("Hello there", return_tensors = "pt").to(model.device)
                    t0 = time.perf_counter()
                    for _ in range(3):
                        with torch.no_grad():
                            model.generate(**ids, max_new_tokens = 16, do_sample = False)
                    run["gen3_s"] = round(time.perf_counter() - t0, 3)
                    if arm == "ours":
                        FastLanguageModel.for_training(model)
                    else:
                        model.train()
                rec["runs"].append(run)
                if kind != "quiet":
                    rec["samples"].append(full(model, trainer, f"trainer{i + 1}.{r + 1} done"))
                run["alive"] = [w() is not None for w in old]
                print("##", name, {k: v for k, v in run.items() if k != "steps"}, rec["samples"][-1]["rss_mb"] if rec["samples"] else "", flush = True)
                json.dump(rec, open(path, "w"), default = str)
        cb = None
        rec["samples"].append(full(model, trainer, "end"))
        del trainer
        rec["old_alive"] = [w() is not None for w in old]
        gc.collect()
        rec["old_alive_after_collect"] = [w() is not None for w in old]
        rec["referrers"] = [referrers(w) for w in old]
        gc.unfreeze()
        gc.collect()
        rec["old_alive_after_unfreeze"] = [w() is not None for w in old]
        torch.cuda.empty_cache()
        rec["samples"].append(full(model, None, "deleted"))
        print("## alive", rec["old_alive"], rec["old_alive_after_collect"], rec["old_alive_after_unfreeze"])
    except BaseException:
        rec["error"] = traceback.format_exc()
        raise
    finally:
        json.dump(rec, open(path, "w"), default = str)


if __name__ == "__main__":
    phase(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--phase" else main()
