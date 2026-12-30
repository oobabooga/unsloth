"""Extra looks into one training run. DUMP=dir: batches, gradients (after clipping) and tensors after the update of steps 1 to 3. PROF=1: the profile of step 9."""
import collections, json, os, sys, torch, transformers
D = os.environ.get("DUMP"); PROF = os.environ.get("PROF") == "1"; M = {}
def graphs():
    try:
        import torch._dynamo.utils as u; return dict(dynamo_graphs = u.counters["stats"].get("unique_graphs", 0), frames = dict(u.counters["frames"]))
    except Exception: return {}
def attach(tr, R):   # WATCH=file: kernels, counters, LoRA order per step, Triton configs
    M["model"] = tr.model; P = lambda: [(n, p) for n, p in tr.model.named_parameters() if p.requires_grad]
    class Look(transformers.TrainerCallback):
        n, prof = 0, None
        def on_step_begin(s, a, st, c, **k):
            if st.global_step == 5: M["g5"] = graphs()
            if PROF and st.global_step == 8:
                from torch.profiler import profile, ProfilerActivity as A
                torch.cuda.synchronize(); s.prof = profile(activities = [A.CPU, A.CUDA]); s.prof.__enter__()
        def on_pre_optimizer_step(s, a, st, c, **k):
            if D and s.n < 3: torch.save({n: p.grad.detach().float().cpu() for n, p in P() if p.grad is not None}, f"{D}/grad{s.n + 1}.pt")
        def on_step_end(s, a, st, c, **k):
            s.n += 1
            if D and s.n <= 3: torch.save({n: p.detach().float().cpu() for n, p in P()}, f"{D}/par{s.n}.pt")
            if s.prof is not None:
                torch.cuda.synchronize(); s.prof.__exit__(None, None, None); q = s.prof; s.prof = None; C, T, N = collections.Counter(), collections.Counter(), collections.Counter()
                for e in q.events():
                    if str(e.device_type).endswith("CPU"):
                        if e.name.startswith(("cuda", "cu")) and any(w in e.name for w in ("Launch", "Memcpy", "Memset", "Synchronize", "Wait")): C[e.name] += 1; T[e.name] += 0
                    else: N[e.name[:90]] += 1; T[e.name[:90]] += e.device_time
                print("PROF calls", json.dumps(dict(C)), flush = True); print("PROF device ms", round(sum(T.values()) / 1e3, 1), "events", sum(N.values()), flush = True)
                for n, t in T.most_common(28): print(f"PROF {t / 1e3:8.2f} ms {N[n]:5d} x {n}", flush = True)
        def on_train_end(s, a, st, c, **k): M["g_end"] = graphs()
    Look.__module__ = "transformers.trainer_callback"; tr.add_callback(Look()); WATCH and tr.add_callback(Watch())
    if D:
        os.makedirs(D, exist_ok = True); torch.save({n: p.detach().float().cpu() for n, p in P()}, f"{D}/par0.pt"); batches, old = [], tr.training_step
        def training_step(model, inputs, *a, **k):
            if len(batches) < 10: batches.append({n: v.detach().cpu().clone() for n, v in inputs.items() if torch.is_tensor(v)}); torch.save(batches, f"{D}/batches.pt")
            return old(model, inputs, *a, **k)
        tr.training_step = training_step; a = tr.args; json.dump({k: getattr(a, k) for k in ("weight_decay", "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm", "learning_rate", "warmup_steps", "max_steps")}, open(f"{D}/args.json", "w"))
WATCH = os.environ.get("WATCH"); LOG = []
def counters():
    o = {}
    for mn, m in list(sys.modules.items()):
        if not mn.startswith("unsloth") or not hasattr(m, "__dict__"): continue
        for k, v in list(vars(m).items()):
            if not any(w in k.upper() for w in ("STAT", "CALLS", "COUNTS")): continue
            if isinstance(v, dict): [o.__setitem__(f"{mn.split('.')[-1]}.{k}.{a}", b) for a, b in v.items() if isinstance(b, (int, float)) and not isinstance(b, bool)]
            elif isinstance(v, int) and not isinstance(v, bool): o[f"{mn.split('.')[-1]}.{k}"] = v
    return o
def lora_paths(model):
    """Which order each LoRA layer takes, asked of the generated code's own tests; compiled = the layer or a parent has a compiled call."""
    first, rounded, comp = [], [], 0; x = torch.zeros(1, 8, 8, device = next(model.parameters()).device); up = set()
    for n, m in model.named_modules():
        if getattr(m, "_compiled_call_impl", None) is not None or "OptimizedModule" in type(m).__name__: up.add(n)
        if not (hasattr(m, "lora_A") and hasattr(m, "base_layer")): continue
        g = getattr(type(m).forward, "__globals__", {}); f = g.get("lora_plain_module"); w = g.get("lora_first_wanted"); ok = False
        if f is not None and w is not None:
            b = m.base_layer; a = next(iter(m.lora_A.values()))
            try: ok = bool(w() and (f(b, x) if f.__code__.co_argcount == 2 else f(b)) and type(a) is torch.nn.Linear and (getattr(b, "_unsloth_lora_add", None) is not None or type(b) is torch.nn.Linear) and m.training)
            except Exception as e: ok = False; n += " " + type(e).__name__
        (first if ok else rounded).append(n); comp += any(n == u or n.startswith(u + ".") for u in up)
    return dict(first = len(first), rounded = len(rounded), under_a_compiled_call = comp, rounded_names = rounded[:3])
class Watch(transformers.TrainerCallback):
    c0, p, step = {}, None, 0
    def on_step_begin(s, a, st, c, **k):
        from torch.profiler import profile, ProfilerActivity as A
        torch.cuda.synchronize(); s.c0 = counters(); from torch.profiler import supported_activities as sa; s.p = profile(activities = [A.CUDA] if A.CUDA in sa() else [A.CPU]); s.p.__enter__()
    def on_step_end(s, a, st, c, **k):
        torch.cuda.synchronize(); s.p.__exit__(None, None, None); s.step += 1; N = collections.Counter(e.name for e in s.p.events() if not str(e.device_type).endswith("CPU")); s.p = None; c1 = counters()
        LOG.append(dict(step = s.step, kernels = dict(N), counters = {k: v - s.c0.get(k, 0) for k, v in c1.items() if v != s.c0.get(k, 0)}, lora = lora_paths(M["model"]), dynamo = graphs()))
Watch.__module__ = "transformers.trainer_callback"
def watched(R):
    import gc, hashlib; h = lambda o: hashlib.sha256(json.dumps(o, sort_keys = True).encode()).hexdigest()[:8]; T = {}
    from triton.runtime.autotuner import Autotuner
    for o in gc.get_objects():
        try:
            if isinstance(o, Autotuner) and o.cache: T.setdefault(o.fn.__name__, set()).update(str(v) for v in o.cache.values())
        except Exception: pass
    T = {k: sorted(v) for k, v in sorted(T.items())}
    json.dump(dict(steps = LOG, triton = T, loss = R.get("loss")), open(WATCH, "w"))
    print("WATCH kernels per step", [f"{h(l['kernels'])}:{sum(l['kernels'].values())}" for l in LOG], "| counters", [h(l["counters"]) for l in LOG], flush = True)
    print("WATCH lora", json.dumps([LOG[0]["lora"], LOG[-1]["lora"]]), "same all steps", len({h(l["lora"]) for l in LOG}) == 1, "| dynamo", json.dumps([l["dynamo"] for l in (LOG[0], LOG[-1])]), "| triton configs", len(T), h(T), flush = True)
def paths(R):
    if WATCH: watched(R)
    import unsloth_zoo; m = M.get("model"); Z = unsloth_zoo.__file__; ko = sys.modules.get("unsloth_zoo.kept_outputs"); Q = dict(file = Z)
    if ko: Q.update(keep_outputs = ko._setting(), keep_linears = ko.LINEARS[0], keep_stats = dict(ko.KEPT_OUTPUT_STATS))
    Q["lora_first"] = sorted({str(getattr(x, "torch_lora_first", None)) + "/" + str(getattr(x, "torch_lora_first_more_packed", None)) for x in list(sys.modules.values()) if hasattr(x, "__dict__") and "torch_lora_first" in vars(x)})
    if m is not None:
        c = collections.Counter()
        for n, x in m.named_modules():
            if hasattr(x, "lora_A") and hasattr(x, "base_layer"): b = x.base_layer; c[f"{'vision/audio' if 'vision' in n or 'audio' in n else 'language'} {type(b).__name__} {str(b.weight.dtype)[6:]} add {hasattr(b, '_unsloth_lora_add')} hook {'_hf_hook' in vars(b)}"] += 1
        Q["lora_bases"] = dict(c)
    Q["graphs_5_end"] = [M.get("g5"), M.get("g_end")]; import triton; Q["triton"] = triton.__version__
    print("PATHS", json.dumps(Q), flush = True)
