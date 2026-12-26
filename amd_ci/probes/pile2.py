"""DPO step time and vision SFT host memory over 400 steps. Phase = arm:kind:mode:rep.
kind dpo: mode fix | var (quiet, GA 1), orig (pile.py data, eval 5, save 10, GA 1), origga (same, each arm's own GA default), prof (var + cProfile windows)
kind vsft: mode quiet | orig | trace (orig + tracemalloc)."""
import ctypes, gc, inspect, json, os, random, statistics, subprocess, sys, time, traceback
import pile
OUT = pile.OUT
STEPS = int(os.environ.get("P2_STEPS", "400"))
DPO = ["ours:dpo:var:1", "trl:dpo:var:1", "ours:dpo:fix:1", "trl:dpo:fix:1", "ours:dpo:orig:1", "trl:dpo:orig:1",
       "trl:dpo:var:2", "ours:dpo:var:2", "trl:dpo:fix:2", "ours:dpo:fix:2", "trl:dpo:orig:2", "ours:dpo:orig:2"]
VS = ["ours:vsft:quiet:1", "trl:vsft:quiet:1", "ours:vsft:orig:1", "trl:vsft:orig:1", "ours:vsft:orig:2", "ours:vsft:quiet:2", "ours:vsft:trace:1"]
pile.PHASES = DPO[:6] + VS[:4] + DPO[6:] + ["ours:dpo:prof:1", "trl:dpo:prof:1", "ours:dpo:origga:1"] + VS[4:]
libc = ctypes.CDLL("libc.so.6")
class MI(ctypes.Structure):
    _fields_ = [(k, ctypes.c_size_t) for k in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]
try:
    libc.mallinfo2.restype = MI
except AttributeError:
    libc = None

def mem():
    st = dict(l.split(":", 1) for l in open("/proc/self/status") if ":" in l)
    d = {k: int(st[k].split()[0]) // 1024 for k in ("VmRSS", "RssAnon", "RssFile", "RssShmem")}
    if libc:
        m = libc.mallinfo2()
        d.update(used = (m.uordblks + m.hblkhd) >> 20, free = m.fordblks >> 20)
    return d

def calib():
    c = time.process_time(); s = 0
    for i in range(60000): s += i * i % 7
    return round((time.process_time() - c) * 1e3, 3)

def data(kind, mode, n):
    from datasets import Dataset
    if kind == "vsft" or mode.startswith("orig"): return pile.data(kind, 64 if n > 8 else n)
    r = random.Random(0); rows = []
    for _ in range(n):
        a, b = r.randint(1000, 4999), r.randint(1000, 4999)
        g, w = (r.randint(1, 30), r.randint(1, 30)) if mode != "fix" else (4, 4)
        rows.append({"prompt": f"What is {a} + {b}? ", "chosen": f"The answer is {a + b}. " * g, "rejected": f"I think it is {b}. " * w})
    return Dataset.from_list(rows)

def load(arm, vision):
    """P2_4BIT=0: both arms in 16 bit (a card without bitsandbytes kernels)."""
    if os.environ.get("P2_4BIT", "1") != "0": return pile.load(arm, vision)
    import torch
    name = pile.VISION if vision else pile.TEXT
    tg = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if arm == "ours":
        from unsloth import FastLanguageModel, FastVisionModel
        F = FastVisionModel if vision else FastLanguageModel
        model, tok = F.from_pretrained(name, max_seq_length = 256, load_in_4bit = False, dtype = None)
        model = F.get_peft_model(model, r = 8, lora_alpha = 8, lora_dropout = 0, use_gradient_checkpointing = "unsloth", random_state = 0, **({} if vision else {"target_modules": tg}))
    else:
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        model = (AutoModelForImageTextToText if vision else AutoModelForCausalLM).from_pretrained(name, dtype = torch.bfloat16, device_map = {"": 0})
        tok = (AutoProcessor if vision else AutoTokenizer).from_pretrained(name)
        model = get_peft_model(model, LoraConfig(r = 8, lora_alpha = 8, target_modules = tg, task_type = "CAUSAL_LM"))
        model.get_base_model().warnings_issued = {}
    t = getattr(tok, "tokenizer", tok)
    if t.pad_token is None: t.pad_token = t.eos_token
    return model, tok

def proof(tr):
    """Which code really runs: file and line of the trainer class and of each function of a step, through the wrappers."""
    out = {"mro": [f"{c.__module__}.{c.__name__}" for c in type(tr).__mro__[:5]], "class_file": getattr(sys.modules.get(type(tr).__module__), "__file__", None)}
    for k in ("training_step", "compute_loss", "_compute_loss", "concatenated_forward", "get_batch_loss_metrics"):
        f, chain = getattr(tr, k, None), []
        while f is not None and len(chain) < 6:
            f = getattr(f, "__func__", f); c = getattr(f, "__code__", None)
            if c: chain.append(f"{c.co_filename.split('site-packages/')[-1]}:{c.co_firstlineno} {c.co_name}")
            f = getattr(f, "__wrapped__", None)
        out[k] = chain
    return out

def phase(name):
    arm, kind, mode, rep = name.split(":")
    import torch
    from transformers import TrainerCallback
    rec = {"phase": name, "steps": [], "mem": [], "evals": 0}
    path = os.path.join(OUT, name.replace(":", "_") + ".json")
    try:
        if arm == "ours":
            import unsloth
            if kind == "dpo":
                from unsloth import PatchDPOTrainer
                PatchDPOTrainer()
        model, tok = load(arm, kind == "vsft")
        T, C = pile.classes(kind)
        cuda = torch.cuda.is_available(); bf = cuda and torch.cuda.is_bf16_supported(including_emulation = False)
        ev = mode in ("orig", "origga", "trace")
        kw = dict(output_dir = os.path.join(OUT, "ck_" + name.replace(":", "_")), max_steps = STEPS, per_device_train_batch_size = 2, per_device_eval_batch_size = 2, learning_rate = 1e-4,
                  logging_steps = 1, report_to = "none", optim = "adamw_torch", seed = 0, fp16 = cuda and not bf, bf16 = bf, use_cpu = not cuda, disable_tqdm = True,
                  eval_strategy = "steps" if ev else "no", eval_steps = 5 if ev else None, save_strategy = "steps" if ev else "no", save_steps = 10 if ev else 500, save_total_limit = 2,
                  gradient_checkpointing = True)
        if mode != "origga": kw["gradient_accumulation_steps"] = 1
        pars = inspect.signature(C.__init__).parameters
        if "max_length" in pars: kw["max_length"] = None if kind == "vsft" else 256
        for k in ("max_prompt_length", "max_completion_length"):
            if kind == "dpo" and k in pars: kw[k] = 128 if mode.startswith("orig") else 256
        extra = {}
        if kind == "vsft":
            kw["dataset_text_field"] = "text"
            if arm == "ours":
                from unsloth.trainer import UnslothVisionDataCollator
                extra["data_collator"] = UnslothVisionDataCollator(model, tok)
                kw.update(remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True})
        import cProfile, pstats, io, tracemalloc
        wins = {20: 60, STEPS - 40: STEPS} if mode == "prof" else {}
        snaps = {}
        class CB(TrainerCallback):
            pr = None
            def on_step_begin(s, args, state, control, **k):
                s.k = calib() if mode != "prof" else 0
                if state.global_step in wins: s.pr = cProfile.Profile(); s.end = wins[state.global_step]; s.a = state.global_step
                if s.pr: s.pr.enable()
                s.t = time.perf_counter(); s.c = time.process_time(); s.h = time.thread_time()
            def on_step_end(s, args, state, control, **k):
                t, c, h = time.perf_counter() - s.t, time.process_time() - s.c, time.thread_time() - s.h
                if s.pr: s.pr.disable()
                g = state.global_step
                rec["steps"].append((g, round(t * 1e3, 2), round(c * 1e3, 2), round(h * 1e3, 2), s.k))
                if s.pr and g == s.end:
                    for o in ("tottime", "cumtime"):
                        b = io.StringIO(); pstats.Stats(s.pr, stream = b).sort_stats(o).print_stats(70); print(f"#### PROFILE {s.a}-{g} {o}\n" + b.getvalue(), flush = True)
                    s.pr.dump_stats(os.path.join(OUT, f"{arm}_{s.a}.prof")); s.pr = None
                if g in (2, 5, 10) or g % 20 == 0: rec["mem"].append((g, mem(), len(gc.get_objects()) if g % 100 == 0 else None))
                if mode == "trace" and g in (20, 100, STEPS): gc.collect(); snaps[g] = tracemalloc.take_snapshot()
            def on_evaluate(s, *a, **k): rec["evals"] += 1
        tk = "processing_class" if "processing_class" in inspect.signature(T.__init__).parameters or arm == "ours" else "tokenizer"
        tr = T(model = model, args = C(**kw), train_dataset = data(kind, mode, 2 * STEPS), eval_dataset = data(kind, mode, 4) if ev else None, callbacks = [CB()], **{tk: tok}, **extra)
        rec["ga"] = tr.args.gradient_accumulation_steps
        rec["proof"] = proof(tr); print("## proof", name, json.dumps(rec["proof"]), flush = True)
        if mode == "trace": tracemalloc.start(12)
        tr.train()
        rec["num_tokens"] = [l.get("num_tokens") for l in tr.state.log_history if "loss" in l]
        rec["mem"].append(("end", mem(), None)); gc.collect(); rec["mem"].append(("collected", mem(), None))
        if libc: libc.malloc_trim(0); rec["mem"].append(("trimmed", mem(), None))
        if snaps:
            for a, b in ((20, 100), (100, STEPS)):
                print(f"#### TRACE {a}->{b}")
                for s in snaps[b].compare_to(snaps[a], "lineno")[:15]: print("  ", str(s)[:220])
                for s in snaps[b].compare_to(snaps[a], "traceback")[:4]: print("  TB", s.size_diff, s.count_diff, "\n".join(s.traceback.format()))
        st = rec["steps"]; w = max(STEPS // 8, 1)
        for i, nm in ((1, "wall"), (2, "cpu"), (4, "calib")):
            print("##", name, "ga", rec["ga"], nm, [round(statistics.median(x[i] for x in st[a + (min(5, w - 1) if a == 0 else 0):a + w]), 1) for a in range(0, STEPS, w)])
        print("##", name, "mem", [(g, m["VmRSS"], m["RssAnon"], m.get("used"), m.get("free")) for g, m, _ in rec["mem"] if not isinstance(g, int) or g % 100 == 0 or g in (2, 20, 60)], "objs", [o for *_, o in rec["mem"] if o], flush = True)
    except BaseException:
        rec["error"] = traceback.format_exc(); raise
    finally:
        json.dump(rec, open(path, "w"), default = str)
        import shutil; shutil.rmtree(os.path.join(OUT, "ck_" + name.replace(":", "_")), ignore_errors = True)

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--phase": phase(sys.argv[2])
    else:
        pile.__file__ = os.path.abspath(__file__)     # main() starts this file for every phase
        pile.main()
