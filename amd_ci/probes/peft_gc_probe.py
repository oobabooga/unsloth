#!/usr/bin/env python3
"""get_peft_model on a real card: collections, seconds, memory, LoRA weights, losses. Each arm is a fresh process.
base runs old, old; head runs off, on, off, on (off = UNSLOTH_GC_FREEZE_LOAD=0 during get_peft_model)."""
import argparse, json, os, subprocess, sys, tempfile

def bnb_check():
    import torch, bitsandbytes as bnb
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 256, bias = False); w = lin.weight.detach().clone()
    q = bnb.nn.Linear4bit(256, 256, bias = False, compute_dtype = torch.float32, quant_type = "nf4")
    q.load_state_dict(lin.state_dict()); q = q.to("cuda")
    x = torch.randn(8, 256, device = "cuda", requires_grad = True); y = q(x); y.sum().backward()
    err = ((y - x @ w.cuda().T).norm() / y.norm()).item()
    p = torch.nn.Parameter(torch.ones(4096, device = "cuda")); o = bnb.optim.AdamW8bit([p], lr = 0.1); p.grad = torch.ones_like(p); o.step()
    moved = (1 - p.mean()).item()
    print("BNB " + json.dumps({"ok": q.weight.dtype == torch.uint8 and err < 0.25 and 0.05 < moved < 0.2, "err": err, "adam": moved, "version": bnb.__version__}), flush = True)

def child(arm, four_bit):
    import time, gc, hashlib, weakref
    extra = []
    for name in ("IPython", "ipykernel.ipkernel", "matplotlib.pyplot", "pandas"):
        try: __import__(name); extra.append(name)
        except Exception as e: extra.append(f"{name}: {type(e).__name__}")
    from unsloth import FastLanguageModel
    import torch, transformers, trl, peft as peft_lib, unsloth
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig
    from unsloth.models import _gc_load_scope as scope
    name = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit" if four_bit else "unsloth/Llama-3.2-1B-Instruct"
    runs = []; real = gc.collect
    def counted(*a):
        frozen = scope._heap_frozen(); t = time.perf_counter(); r = real(*a); runs.append((not frozen, time.perf_counter() - t)); return r
    gc.collect = counted
    def mem(): return dict(alloc = torch.cuda.memory_allocated(), reserved = torch.cuda.memory_reserved())
    def load():
        os.environ.pop("UNSLOTH_GC_FREEZE_LOAD", None)
        return FastLanguageModel.from_pretrained(name, max_seq_length = 512, load_in_4bit = four_bit)
    def peft(model, **kw):
        if arm == "off": os.environ["UNSLOTH_GC_FREEZE_LOAD"] = "0"
        torch.cuda.reset_peak_memory_stats(); runs.clear()
        torch.cuda.synchronize(); c = time.process_time(); t = time.perf_counter()
        model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, **kw)
        torch.cuda.synchronize(); t = time.perf_counter() - t; c = time.process_time() - c
        info = dict(sec = t, cpu_sec = c, passes = len(runs), whole = sum(w for w, _ in runs), gc_sec = sum(s for _, s in runs), peak = torch.cuda.max_memory_allocated(), frozen = scope._heap_frozen(), **mem())
        os.environ.pop("UNSLOTH_GC_FREEZE_LOAD", None)
        return model, info
    def settle(info): real(); torch.cuda.empty_cache(); info["after_full_gc"] = mem()
    def digest(m):
        h = hashlib.sha256(); n_lora = 0
        for n, p in m.named_parameters():
            if "lora_" in n: n_lora += 1; h.update(n.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
        assert n_lora; return h.hexdigest()[:16]
    out = {"arm": arm, "gpu": torch.cuda.get_device_name(), "arch": torch.cuda.get_device_properties(0).gcnArchName, "hip": torch.version.hip, "extra": extra, "heap": len(gc.get_objects()),
           "model": name, "unsloth": unsloth.__file__, "has_scope": hasattr(scope, "gc_freeze_during_peft"),
           "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft_lib.__version__}}
    data = Dataset.from_dict({"text": [f"### Question {i}\nWhat is {i} plus {i * 7}?\n### Answer\n{i + i * 7}. " * 6 for i in range(200)]})
    def train(model, tok):
        torch.cuda.reset_peak_memory_stats()
        tr = SFTTrainer(model = model, processing_class = tok, train_dataset = data, args = SFTConfig(dataset_text_field = "text", max_length = 512, per_device_train_batch_size = 2, gradient_accumulation_steps = 2, max_steps = 10, learning_rate = 2e-4, logging_steps = 1, optim = "adamw_8bit" if four_bit else "adamw_torch", seed = 3407, output_dir = "o", report_to = "none", save_strategy = "no"))
        tr.train()
        return tr, [r["loss"] for r in tr.state.log_history if "loss" in r], torch.cuda.max_memory_allocated()
    class C: pass
    def garbage(value):
        c = C(); c.me = c; c.value = value; return c
    # 1. the notebook
    model, tok = load(); model, i = peft(model, random_state = 3407); settle(i); i["lora"] = digest(model); out["first"] = i
    tr, out["loss"], out["train_peak"] = train(model, tok)
    # 2. trained model deleted, next load, then 512 MB of cyclic garbage in the oldest generation
    alive = weakref.ref(next(model.parameters()))
    del tr, model
    model, tok = load(); out["old_alive_after_load"] = alive() is not None
    c = garbage(torch.zeros(512 << 20, dtype = torch.uint8, device = "cuda")); real(); dead = weakref.ref(c.value); del c
    out["garbage_alive_before"] = dead() is not None; before = mem()
    model, i = peft(model); i["before"] = before; out["garbage_freed"] = dead() is None; settle(i); i["lora"] = digest(model); out["second"] = i
    # 3. a whole model as cyclic garbage at the call
    c = garbage(model); alive = weakref.ref(next(model.parameters())); del model
    model, tok = load(); real(); del c
    out["model_alive_before"] = alive() is not None; before = mem()
    model, i = peft(model, random_state = 3407); i["before"] = before; out["model_freed"] = alive() is None; settle(i); i["lora"] = digest(model); out["late"] = i
    del model; real(); real(); torch.cuda.empty_cache(); out["after_delete"] = mem()
    # 4. trained embedding and head
    model, tok = load(); model, i = peft(model, random_state = 3407, modules_to_save = ["embed_tokens", "lm_head"]); settle(i); i["lora"] = digest(model); out["embed"] = i
    del model; real(); real(); torch.cuda.empty_cache(); out["after_delete2"] = mem()
    # 5. timing repeats
    out["repeat"] = []
    for _ in range(5):
        model, tok = load(); model, i = peft(model, random_state = 3407); settle(i); out["repeat"].append(i); del model; real(); torch.cuda.empty_cache()
    print("RESULT " + json.dumps(out), flush = True)

def run(args, tag, env = None):
    with tempfile.TemporaryDirectory(dir = os.environ.get("RUNNER_TEMP")) as cwd:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), *args], capture_output = True, text = True, cwd = cwd, env = env, timeout = 2400)
    line = [l for l in p.stdout.splitlines() if l.startswith(tag)]
    if p.returncode or not line: print(p.stdout[-3000:], p.stderr[-6000:], flush = True); return None
    return json.loads(line[-1][len(tag):])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout"); ap.add_argument("--out")
    a = ap.parse_args()
    env = dict(os.environ); env.pop("UNSLOTH_GC_FREEZE_LOAD", None); env.pop("UNSLOTH_GC_FREEZE", None)
    # Notebook packages, after everything else on the path so they shadow nothing.
    target = os.path.join(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), "nb_pkgs")
    for cmd in (["uv", "pip", "install", "--python", sys.executable], [sys.executable, "-m", "pip", "install"]):
        try:
            if os.path.isdir(target) or subprocess.run([*cmd, "--target", target, "ipython", "ipykernel", "matplotlib"], timeout = 600).returncode == 0: break
        except Exception as e: print("notebook packages:", e, flush = True)
    env["PEFT_GC_NB"] = target
    obs = {"checkout": a.checkout, "arms": [], "bnb": run(["bnb"], "BNB ", env)}
    print("bnb", obs["bnb"], flush = True)
    four_bit = bool(obs["bnb"] and obs["bnb"]["ok"])
    for arm in (["old", "old"] if a.state == "base" else ["off", "on", "off", "on"]):
        r = run(["child", arm, "4" if four_bit else "16"], "RESULT ", env); obs["arms"].append(r)
        print("ARM", arm, json.dumps(r), flush = True)
        json.dump(obs, open(a.out, "w", encoding = "utf-8"))
        if r is None: return 1
    return 0

if __name__ == "__main__":
    if os.environ.get("PEFT_GC_NB"): sys.path.append(os.environ["PEFT_GC_NB"])
    if sys.argv[1] == "bnb": bnb_check()
    elif sys.argv[1] == "child": child(sys.argv[2], sys.argv[3] == "4")
    else: sys.exit(main())
