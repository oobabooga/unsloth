# compile_names.py : `import compile_names` after `import torch`, before the model is built. One line per compile, as it happens (nothing in compiled code, no counters Dynamo could guard on):
#   NM F seconds frame file:line grad kind-of-layer | arguments (shape, dtype)        one Dynamo frame
#   NM G seconds nodes                                                                one Inductor graph, forward or backward
#   NM T seconds kernel {signature, constexprs, options}                              one Triton kernel, `kept` = read from the disk cache
#   NM N seconds bytes options                                                        one NVRTC program
# and PyTorch's own reason for every recompile. compile_names_sum.py LOG then says what was compiled more than once, and which argument differed.
import json, time, torch
P = print; T = time.perf_counter
def say(k, s, *a):
    try: P("\nNM", k, f"{s:.2f}", *a, flush = True)
    except Exception: pass
def wrap(owner, name, note):
    f = getattr(owner, name, None)
    if f is None: P("NM ? no", name, flush = True); return
    def g(*a, **k):
        s = T()
        try: return f(*a, **k)
        finally:
            try: say(*note(T() - s, a, k))
            except Exception as e: P("NM ?", name, type(e).__name__, str(e)[:100], flush = True)
    setattr(owner, name, g)
def one(v): return f"{str(v.dtype)[6:]}{list(v.shape)}{'g' if v.requires_grad else ''}@{v.device.type}".replace(" ", "") if isinstance(v, torch.Tensor) else ""
def frame(s, a, k):
    c = a[0]; lo = next((x for x in (k.get("locals"), *a[1:4]) if isinstance(x, dict) and "self" in x), {}); o = lo.get("self")
    return "F", s, c.co_qualname.replace(" ", ""), f"{c.co_filename.split('/')[-1]}:{c.co_firstlineno}", torch.is_grad_enabled(), f"{type(o).__name__}/{getattr(o, 'layer_type', '')}/{getattr(o, 'training', '')}/{getattr(o, 'layer_idx', '')}", "|", " ".join(f"{n}={one(v)}" for n, v in lo.items() if one(v))[:300]
import torch._dynamo.convert_frame as cf; wrap(cf, "compile_frame", frame)
import torch._inductor.compile_fx as fx; wrap(fx, "fx_codegen_and_compile", lambda s, a, k: ("G", s, len(a[0].graph.nodes), "backward" if k.get("is_backward") else "forward"))
def triton_(s, a, k):
    me, _, sig, _, con, opt = a[:6]; opt = {n: v for n, v in dict(getattr(opt, "__dict__", {})).items() if n in ("num_warps", "num_stages", "enable_fp_fusion", "num_ctas", "maxnreg")}
    return "T", s, me.__name__, "kept" if s < 0.03 else "built", json.dumps(dict(sig = {str(n): str(v) for n, v in sig.items()} if hasattr(sig, "items") else str(sig), con = {str(n): str(v) for n, v in dict(con).items()}, opt = opt))
try: import triton.runtime.jit as tj; wrap(tj.JITFunction, "_do_compile", triton_)
except Exception as e: P("NM ? triton", e)
try: from unsloth.kernels import cuda_runtime as cr; wrap(cr, "_compile", lambda s, a, k: ("N", s, len(a[0]), a[1]))
except Exception as e: P("NM ? nvrtc", e)
try: torch._logging.set_logs(recompiles = True)
except Exception as e: P("NM ? logs", e)
# What PyTorch's graph cache hashes, one file per graph (NM A key file): `python3 compile_names_sum.py LOG --graphs DIR_A DIR_B` compares the graphs of two processes.
import os; DIR = os.path.join(os.environ.get("TESTQ_OUT", "."), f"graphs_{os.environ.get('NAMES_TAG', os.getpid())}"); N = [0]
def dump(pickler, details, key):
    s = T()
    try:
        os.makedirs(DIR, exist_ok = True); N[0] += 1; f = os.path.join(DIR, f"{N[0]:03d}_{key[-10:]}.txt"); gm = details.gm if hasattr(details, "gm") else details[0]
        def show(v): return f"{str(v.dtype)[6:]}{tuple(str(d) for d in v.shape)} stride {tuple(str(d) for d in v.stride()) if v.layout is torch.strided else '-'} grad {v.requires_grad}".replace("'", "") if isinstance(v, torch.Tensor) else f"{type(v).__name__} {v}"[:120]
        with open(f, "w") as o:
            o.write("CODE\n" + "\n".join(f"{n.op} {n.target} <- {n.args} {n.kwargs or ''}"[:400] for n in gm.graph.nodes) + "\nINPUTS\n" + "\n".join(show(x) for x in getattr(details, "example_inputs", ())) + "\nHASHES\n")
            try: o.write("\n".join(str(x) for x in pickler.debug_lines(details)))
            except Exception as e: o.write(f"no hashes: {type(e).__name__} {e}")
        say("A", T() - s, key[-10:], os.path.basename(f), len(gm.graph.nodes))
    except Exception as e: P("NM ? graph", type(e).__name__, str(e)[:120], flush = True)
    return []
try:
    from torch._functorch._aot_autograd import autograd_cache as ac
    if hasattr(ac, "_get_debug_lines_for_cache_key"): ac._get_debug_lines_for_cache_key = dump
    else:   # older torch: the graph and its inputs, no hashes
        import types; _key = ac.autograd_cache_key
        def autograd_cache_key(gm, inputs, *a, **k):
            r = _key(gm, inputs, *a, **k); key = r[0] if isinstance(r, tuple) else r
            if key: dump(types.SimpleNamespace(debug_lines = lambda d: []), types.SimpleNamespace(gm = getattr(gm, "gm", gm), example_inputs = inputs), str(key))
            return r
        ac.autograd_cache_key = autograd_cache_key
except Exception as e: P("NM ? graphs", e)
