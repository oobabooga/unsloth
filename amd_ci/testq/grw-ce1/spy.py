# a thread that looks 50 times a second at what the main thread does: seconds by kind of work, by step; and the stack once a minute
import collections, os, re, sys, threading, time, traceback
KINDS = [("triton: compile", r"/triton/|unsloth_triton"), ("nvrtc / own kernels", r"unsloth/kernels/_?(cuda|nvrtc|compile)|nvrtc"), ("inductor: tuning", r"_inductor/.*(autotune|config|cache)|benchmark"), ("inductor: code", r"torch/_inductor"), ("autograd / functions", r"_functorch|_aot_autograd|torch/_decomp|torch/_refs|_subclasses|fx/experimental"),
         ("dynamo: trace", r"torch/_dynamo"), ("fx", r"torch/fx"), ("regex", r"/re/|/re\.py"), ("import", r"importlib"), ("load weights", r"safetensors|core_model_loading|modeling_utils"), ("block swap", r"block_swap"), ("experts reader", r"offloaded_experts"), ("generate", r"_generic_decode|_decode_"), ("optimizer", r"optim"), ("data", r"datasets/|tokeniz"), ("module forward", r"torch/nn/modules/module|modeling_|torch/autograd")]
KINDS = [(k, re.compile(r)) for k, r in KINDS]; SEEN = collections.Counter(); DEEP = collections.Counter(); PHASE = ["load"]; ON = [True]; memo = {}
def kind(f):
    r = memo.get(f)
    if r is None: r = memo[f] = next((k for k, p in KINDS if p.search(f)), "")
    return r
def look(main, tick):
    said = begun = last = time.perf_counter()
    while ON[0]:
        time.sleep(tick); now = time.perf_counter(); f = sys._current_frames().get(main); g, got, own = f, "", ""
        while g is not None:
            n = g.f_code.co_filename; got = got or kind(n)
            if not own and "/unsloth" in n: own = f"{os.path.basename(n)}:{g.f_code.co_name}"
            g = g.f_back
        SEEN[(PHASE[0], got or "other")] += now - last; DEEP[(PHASE[0], got or "other", own)] += now - last; last = now
        if now - said > 60: said = now; print("\nSTACK", round(now - begun), " < ".join(f"{os.path.basename(x.filename)}:{x.lineno}:{x.name}" for x in reversed(traceback.extract_stack(f))if "/re/" not in x.filename)[:1400], flush = True)
def start(tick = 0.02): threading.Thread(target = look, args = (threading.main_thread().ident, tick), daemon = True).start()
def show(phase, k = 10):
    a = {q: round(v, 1) for (p, q), v in SEEN.most_common() if p == phase and v > 0.3}; b = {f"{q} | {o}": round(v, 1) for (p, q, o), v in DEEP.most_common() if p == phase and v > 1}
    print("\nSPY", phase, a, "BY", dict(list(b.items())[:k]), flush = True)
