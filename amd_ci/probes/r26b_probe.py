#!/usr/bin/env python3
"""flash_attn (Triton) at batch 1 / 2 / 4 on gfx1151: the package's kernel, one launch per row, and other launch orders. Head state only."""
import argparse, importlib.util, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--reps", type = int, default = 9)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "rows": []}
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
if a.state != "head": r["skipped"] = True; save(); print("base: nothing to do"); sys.exit(0)
os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"; os.environ.setdefault("MIOPEN_SEARCH_CUTOFF", "1")
import torch, triton
import torch.nn.functional as F
r["versions"] = {"torch": torch.__version__, "triton": triton.__version__, "card": torch.cuda.get_device_name(0)}
from flash_attn import flash_attn_func
from flash_attn.flash_attn_triton_amd import fwd_prefill as FP
STOCK = FP.attn_fwd
def variant(name, order):
    """order[i] = the program_id axis of (batch, head, q block)"""
    text = Path(FP.__file__).read_text(); names = ("off_z", "off_h_q", "start_m")
    for i, (var, axis) in enumerate(zip(names, order)):
        old = f"{var} = tl.program_id({i})"; assert text.count(old) == 1, old; text = text.replace(old, f"{var} = tl.program_id(@{axis})")
    text = text.replace("program_id(@", "program_id("); f = out.parent / f"fwd_{name}.py"; f.write_text(text)
    spec = importlib.util.spec_from_file_location(f"flash_attn.flash_attn_triton_amd.fwd_{name}", f); m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    class K:
        def __getitem__(self, grid):
            def g(META):
                v = grid(META); o = [0, 0, 0]
                for i, ax in enumerate(order): o[ax] = v[i]
                return tuple(o)
            return m.attn_fwd[g]
    return K()
KERNELS = {"flash": STOCK}
for name, order in (("qhb", (2, 1, 0)), ("hqb", (2, 0, 1)), ("hbq", (1, 0, 2))):
    try: KERNELS[name] = variant(name, order)
    except Exception as e: r.setdefault("errors", []).append(f"{name}: {type(e).__name__}: {e}"[:300])
def native(q, k, v):
    c = lambda t: t.permute(0, 2, 1, 3).contiguous()
    return F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), c(k), c(v)).permute(0, 2, 1, 3)
def flash(q, k, v): return flash_attn_func(q, k, v)
def rows(q, k, v): return torch.cat([flash_attn_func(q[i:i + 1], k[i:i + 1], v[i:i + 1]) for i in range(q.shape[0])]) if q.shape[0] > 1 else flash_attn_func(q, k, v)
def major(q, k, v):
    c = lambda t: t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    return flash_attn_func(q, c(k), c(v))
def rowsmajor(q, k, v): return torch.cat([major(q[i:i + 1], k[i:i + 1], v[i:i + 1]) for i in range(q.shape[0])])
ARMS = {"native": ("flash", native), "flash": ("flash", flash), "rows": ("flash", rows), "flash_kv_copy": ("flash", major), "rows_kv_copy": ("flash", rowsmajor), **{n: (n, flash) for n in KERNELS if n != "flash"}}
def busy():
    try: return {"gpu_processes": len(list(Path("/sys/class/kfd/kfd/proc").glob("[0-9]*"))), "load": int(next(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")).read_text())}
    except Exception as e: return {"unread": type(e).__name__}
with torch.no_grad():
    for heads, s in ((30, 4160), (24, 4608), (30, 1088), (30, 9280)):
        for b in (1, 2, 4):
            g = torch.Generator("cuda").manual_seed(0); q, k, v = (torch.randn(b, s, heads, 128, generator = g, device = "cuda", dtype = torch.bfloat16) for _ in range(3))
            x = {"heads": heads, "tokens": s, "batch": b, "ms": {}, "same_as_flash": {}, "others": busy()}; FP.attn_fwd = STOCK; ref = flash(q, k, v); times = {n: [] for n in ARMS}
            for n, (kn, fn) in ARMS.items():
                FP.attn_fwd = KERNELS[kn]
                try: o = fn(q, k, v); x["same_as_flash"][n] = bool(torch.equal(o, ref)) if n != "native" else round(float((o.float() - ref.float()).abs().mean() / ref.float().abs().mean()), 6); fn(q, k, v)
                except Exception as e: times.pop(n); r.setdefault("errors", []).append(f"{n} b{b}: {type(e).__name__}: {e}"[:300])
            for i in range(a.reps):
                for n in (list(times) if i % 2 == 0 else list(times)[::-1]):
                    FP.attn_fwd = KERNELS[ARMS[n][0]]; torch.cuda.synchronize(); t = time.perf_counter(); ARMS[n][1](q, k, v); torch.cuda.synchronize(); times[n].append((time.perf_counter() - t) * 1e3)
            x["ms"] = {n: [round(sorted(t)[len(t) // 2] / b, 3), round(min(t) / b, 3), round(max(t) / b, 3)] for n, t in times.items()}; x["others_after"] = busy(); r["rows"].append(x); print(json.dumps(x), flush = True); save(); del q, k, v, ref
r["done"] = True; save()
