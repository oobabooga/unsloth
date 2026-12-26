"""One generated token with the decode step run eagerly or replayed from a recorded graph (forced on ROCm for this test), same process, A/B/A/B. Also: what torch._dynamo.explain says about one decoder layer in decode. argv: OUT KIND MODEL [GGUF_FILE] [--cpu]"""
import collections, hashlib, json, os, statistics as st, sys, time, traceback
CPU = "--cpu" in sys.argv; A_ = [x for x in sys.argv[1:] if x != "--cpu"]; out, kind, name = A_[:3]; NEW = 8 if CPU else 64
if CPU: import cpu_shim
import unsloth, torch
from unsloth import FastModel as FM
from unsloth.models import _generic_decode_graphs as GG, _decode_graphs as G0
kw = {"gguf_file": A_[3], "gguf_packed": True} if kind == "gguf" else {}; sync = (lambda: None) if CPU else torch.cuda.synchronize
m, tok = FM.from_pretrained(name, max_seq_length = 1024, load_in_4bit = kind == "4bit", dtype = torch.bfloat16 if CPU else None, **({"use_gradient_checkpointing": True} if CPU else {}), **kw)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407, use_gradient_checkpointing = True if CPU else "unsloth", finetune_vision_layers = False, finetune_language_layers = True); torch.manual_seed(1)
with torch.no_grad():
    for n, p in m.named_parameters():
        if "lora_B" in n: p.copy_(torch.randn(p.shape).to(p) * 1e-3)
FM.for_inference(m); HIP = bool(torch.version.hip); r = {"ok": False, "torch": torch.__version__, "hip": torch.version.hip, "arch": None if CPU else torch.cuda.get_device_properties(0).name, "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH")}, "arms": []}
def save(): json.dump(r, open(out, "w"), indent = 1, default = str)
if HIP and os.environ.get('GEN_FORCE') == '1': GG._Cuda.available = staticmethod(torch.cuda.is_available)   # a tree without the change, this process only
r['core'], r['generic default'] = unsloth.__file__, bool(HIP and GG._Cuda.available()); print('GEMM GRAPH start', r, flush = True)
g = torch.Generator().manual_seed(5); ids = torch.randint(100, 5000, (max(map(int, os.environ.get("GEN_ROWS", "4,1").split(","))), 40), generator = g).to(m.device)
def gen(rows, logits, new = NEW):
    k = dict(output_logits = True, return_dict_in_generate = True) if logits else {}
    with torch.no_grad(), G0.rl_generation(): return m.generate(input_ids = ids[:rows], attention_mask = torch.ones_like(ids[:rows]), do_sample = False, max_new_tokens = new, min_new_tokens = new, **k)
def stats():
    for x in m.modules():
        s = x.__dict__.get(GG._ATTR)
        if s is not None: return {k: getattr(s, k, None) for k in ("captures", "replays", "validations", "eager_steps", "refusals", "capture_errors", "call_eager")} | {"refused": [str(v)[:300] for v in list(s.refused.values())[:4]]}
def arm(label, flag, rows):
    os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None) if flag == "" else os.environ.__setitem__("UNSLOTH_DECODE_CUDA_GRAPHS", flag); p0 = collections.Counter(GG.PLANS); a = {"arm": label, "rows": rows}
    try:
        if not CPU: torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter(); gen(rows, False); sync(); a["first call s"] = round(time.perf_counter() - t, 2); o = gen(rows, True); L = torch.stack(o.logits).float().cpu(); T, F = [], []
        for _ in range(2 if CPU else 5):
            sync(); t = time.perf_counter(); gen(rows, False); sync(); T.append(time.perf_counter() - t); t = time.perf_counter(); gen(rows, False, NEW // 2); sync(); F.append(time.perf_counter() - t)
        a |= {"ms per token": round(1e3 * st.median(x - y for x, y in zip(T, F)) / (NEW - NEW // 2), 2), "whole call s": round(st.median(T), 3), "peak GB": None if CPU else round(torch.cuda.max_memory_allocated() / 2**30, 2), "plans": dict(collections.Counter(GG.PLANS) - p0), "graphs": stats(), "finite": bool(torch.isfinite(L).all())}
        k = ("ref", rows)
        if k in keep: a |= {"same tokens": torch.equal(keep[k][0], o.sequences.cpu()), "same bits": torch.equal(keep[k][1], L), "largest logit diff": (keep[k][1] - L).abs().max().item()}
        else: keep[k] = (o.sequences.cpu(), L)
    except Exception as e: a["error"] = traceback.format_exc()[-1500:]
    r["arms"].append(a); print("GEMM GRAPH", json.dumps(a, default = str)[:900], flush = True); save()
keep = {}
REC = "1" if os.environ.get("GEN_FORCE") == "1" else ""   # "" = the default a user gets
for rows in map(int, os.environ.get("GEN_ROWS", "4,1").split(",")):
    for label, flag in (("eager", "0"), ("recorded", REC), ("eager again", "0"), ("recorded again", REC)): arm(label, flag, rows)
os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = "0"; got = {}
if os.environ.get("GEN_EXPLAIN") != "1": r["ok"] = all("error" not in a for a in r["arms"]); save(); sys.exit(0 if r["ok"] else 1)
# one decoder layer in one decode step, handed to Dynamo
try:
    layers = max((x for x in m.modules() if isinstance(x, torch.nn.ModuleList) and hasattr(x[0], "self_attn")), key = len); x = layers[min(5, len(layers) - 1)]; f = x.forward; n = [0]
    def spy(*a, **k):
        n[0] += 1
        if n[0] == 4 and not got:
            import torch._dynamo as td
            with torch.no_grad(): e = td.explain(f)(*a, **k)
            got.update(graphs = e.graph_count, breaks = e.graph_break_count, ops = e.op_count, reasons = [{"why": str(b.reason)[:500], "at": [str(s)[:200] for s in (b.user_stack or [])[-3:]]} for b in e.break_reasons])
        return f(*a, **k)
    x.forward = spy; gen(4, False, 6); del x.forward
except Exception as e: got["error"] = traceback.format_exc()[-2500:]
r["one layer"] = got; print("GEMM GRAPH layer", json.dumps(got, default = str)[:2500], flush = True); r["ok"] = all("error" not in a for a in r["arms"]); save()
