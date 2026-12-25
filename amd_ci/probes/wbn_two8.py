#!/usr/bin/env python3
"""Three trainings in one process, 8-bit and 4-bit: are the losses equal? 2026.12.16 against today's main, Triton working on both."""
import argparse, json, os, subprocess, sys
from pathlib import Path
SIDES = {"base": ("ffceabb857afe9cb516111d656389176a137e2a3", "2fe9fd9c95099e22f18044f69296d349bc2f43ee"), "head": ("5bd3f452d4f0b04c522a1a7ab81dc776dc91af3c", "b5a9355c8c3ab7313e74bf4f541519fc0e5a295e")}
RUN = r'''
import sys, os, gc, unsloth, torch, hashlib, transformers, bitsandbytes as bnb
from unsloth import FastLanguageModel as F
from datasets import Dataset; from trl import SFTTrainer, SFTConfig
mode, times = sys.argv[1], int(sys.argv[2]); import unsloth.models._utils as U
print("VERSIONS", unsloth.__version__, unsloth.__file__, torch.__version__, transformers.__version__, bnb.__file__, torch.cuda.get_device_name(0), flush = True)
def h(t): return hashlib.sha1(t.detach().float().cpu().numpy().tobytes()).hexdigest()[:10]
for k in range(1, times + 1):
    m, t = F.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 256, load_in_4bit = mode == "4bit", load_in_8bit = mode == "8bit"); m = F.get_peft_model(m, r = 8, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 3407)
    T = []; W = [h(p) for p in m.parameters()]
    def hook(name):
        def f(mod, i, o):
            o = o[0] if isinstance(o, tuple) else o
            if isinstance(o, torch.Tensor) and len(T) < 64 and not torch.compiler.is_compiling(): T.append((name, h(o)))
        return f
    layers = [(n, x) for n, x in m.named_modules() if type(x).__name__.endswith("DecoderLayer") or n.endswith("embed_tokens")]
    hs = [x.register_forward_hook(hook(n.split("model.")[-1])) for n, x in layers] if os.environ.get("TRACE") else []
    d = Dataset.from_dict({"text": [t.apply_chat_template([{"role": "user", "content": f"Question {i}: what is the word?"}, {"role": "assistant", "content": "The word is sloth."}], tokenize = False) + t.eos_token for i in range(16)]})
    tr = SFTTrainer(model = m, processing_class = t, train_dataset = d, args = SFTConfig(output_dir = "ck", dataset_text_field = "text", max_steps = 5, per_device_train_batch_size = 2, learning_rate = 2e-4, warmup_steps = 0, logging_steps = 1, seed = 3407, save_strategy = "no", report_to = "none", dataset_num_proc = 1)); tr.train()
    kept = getattr(m, "_unsloth_gc_kept_layers", None); print("LOSSES", k, [x["loss"] for x in tr.state.log_history if "loss" in x], "weights", hashlib.sha1("".join(W).encode()).hexdigest()[:8], flush = True)
    try:
        import unsloth.models._block_compile as BC; print("BLOCKS", k, str(BC.get_block_compile_stats())[:300], flush = True)
    except Exception as e: print("BLOCKS", k, repr(e)[:100], flush = True)
    if hs: print("TRACE", k, T, flush = True)
    del tr, m; gc.collect(); torch.cuda.empty_cache()
'''
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 900)
a = ap.parse_args(); obs = {"state": a.state, "runs": []}; W = a.out.resolve().parent / f"t8_{a.state}"; W.mkdir(parents = True, exist_ok = True); (W / "run.py").write_text(RUN); lib = W.parent / "tf554"
for n, u, s in (("core", "unsloth", SIDES[a.state][0]), ("zoo", "unsloth-zoo", SIDES[a.state][1])): subprocess.run(f"git init -q {W}/{n} && cd {W}/{n} && git fetch -q --depth 1 https://github.com/unslothai/{u} {s} && git checkout -q FETCH_HEAD", shell = True, check = True)
if not lib.exists(): p = subprocess.run([a.python, "-m", "pip", "install", "-q", "--target", str(lib), "--no-deps", "transformers==5.5.4", "huggingface_hub==1.33.0", "tokenizers==0.22.2", "trl==0.23.1", "peft==0.18.1", "accelerate==1.14.0"], capture_output = True, text = True); obs["pip"] = p.stderr[-800:]
RUNS = [("8-bit", ["8bit", "3"], {}), ("8-bit, layers traced", ["8bit", "2"], {"TRACE": "1"}), ("8-bit, blocks not compiled", ["8bit", "2"], {"UNSLOTH_BLOCK_COMPILE": "0"}), ("8-bit, every layer recomputed", ["8bit", "2"], {"UNSLOTH_GC_KEEP_LAYERS": "0"}), ("8-bit, PyTorch kernels only", ["8bit", "2"], {"CC": "/bin/false", "TRITON_CACHE_DIR": "tcache"}), ("4-bit", ["4bit", "2"], {})]
for name, args, env in RUNS:
    d = W / name.replace(" ", "_").replace(",", ""); d.mkdir(exist_ok = True)
    try: p = subprocess.run([a.python, "-u", str(W / "run.py"), *args], capture_output = True, text = True, errors = "replace", cwd = str(d), timeout = a.timeout, env = {**os.environ, "PYTHONPATH": os.pathsep.join([f"{W}/core", f"{W}/zoo", str(lib)]), "WANDB_MODE": "disabled", **env}); out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: out, err, rc = (e.stdout or b"").decode(errors = "replace"), "TIMEOUT", -9
    keep = [l[:3500] for l in out.splitlines() if l.startswith(("VERSIONS", "LOSSES", "BLOCKS", "TRACE"))]; notes = [l[:250] for l in (out + "\n" + err).splitlines() if any(w in l for w in ("compiling each", "keeps ", "PyTorch's standard kernels", "int8 LoRA"))][:8]
    obs["runs"].append({"name": name, "rc": rc, "lines": keep, "notes": notes, "tail": err[-1500:] if rc else ""}); a.out.write_text(json.dumps(obs, indent = 1)); print("##", name, rc, flush = True); print("\n".join(l[:400] for l in keep + notes), flush = True)
sys.exit(0)
