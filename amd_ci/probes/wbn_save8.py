#!/usr/bin/env python3
"""Every way to save a text and a vision model loaded in 8-bit and 4-bit, on Transformers 4.57.6 and 5.27.1."""
import argparse, json, os, re, subprocess, sys
from pathlib import Path
RUN = r'''
import json, os, sys, unsloth, torch, transformers
from unsloth import FastLanguageModel, FastModel, FastVisionModel
print("TF", transformers.__version__, unsloth.__file__, flush = True)
def go(tag, f):
    try: r = f(); print("OK", tag, r if r is not None else "", flush = True)
    except BaseException as e: print("FAIL", tag, type(e).__name__, str(e)[:220].replace("\n", " "), flush = True)
def cfg(p):
    d = json.load(open(p + "/config.json")).get("quantization_config"); return d and {k: d[k] for k in d if "load_in" in k or "method" in k or "attributes" in k}
def again(FM, d, x): r, _ = FM.from_pretrained(d, max_seq_length = 128, load_in_4bit = False); FM.for_inference(r); return round(float(r(**x).logits.float().mean()), 4)
for kind, FM, name in (("text", FastLanguageModel, "unsloth/Qwen3-0.6B"), ("fastmodel", FastModel, "unsloth/Qwen3-0.6B"), ("vision", FastVisionModel, "unsloth/Qwen2-VL-2B-Instruct")):
    for bits in ("8bit", "4bit"):
        T = f"{kind} {bits}"; d = f"out_{kind}_{bits}"
        try: m, t = FM.from_pretrained(name, max_seq_length = 128, load_in_4bit = bits == "4bit", load_in_8bit = bits == "8bit")
        except BaseException as e: print("FAIL", T, "load", type(e).__name__, str(e)[:300].replace("\n", " "), flush = True); continue
        tok = getattr(t, "tokenizer", t); x = tok("Hello there, how are you?", return_tensors = "pt").to("cuda")
        q = getattr(m.config, "quantization_config", None); print("NOTE", T, type(q).__name__, "function in the settings:", [k for k, v in getattr(q, "__dict__", {}).items() if callable(v) and not isinstance(v, type)], flush = True)
        go(T + " config for the Hub", lambda: (m.config.to_json_string(), None)[1])
        go(T + " save_pretrained", lambda: (m.save_pretrained(d + "_base"), t.save_pretrained(d + "_base"), cfg(d + "_base"))[2])
        if bits == "4bit" or kind != "vision": go(T + " load it again", lambda: again(FM, d + "_base", x))
        try: p = FM.get_peft_model(m, r = 4, random_state = 1)
        except BaseException as e: print("FAIL", T, "lora", type(e).__name__, str(e)[:200].replace("\n", " "), flush = True); continue
        go(T + " lora save", lambda: (p.save_pretrained(d + "_lora"), None)[1])
        def train():
            from datasets import Dataset; from trl import SFTConfig, SFTTrainer
            if kind == "vision":
                from unsloth.trainer import UnslothVisionDataCollator; from PIL import Image
                FM.for_training(p); data = [{"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "image", "image": Image.new("RGB", (56, 56), (i, 9, 9))}]}, {"role": "assistant", "content": [{"type": "text", "text": "Yes"}]}]} for i in range(4)]
                extra = dict(remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True}); kw = dict(data_collator = UnslothVisionDataCollator(p, t))
            else: data = Dataset.from_dict({"text": ["Hello there " * 8] * 4}); extra = dict(dataset_text_field = "text"); kw = {}
            tr = SFTTrainer(model = p, processing_class = t, train_dataset = data, args = SFTConfig(output_dir = d + "_ck", per_device_train_batch_size = 1, max_steps = 2, save_steps = 1, save_strategy = "steps", logging_steps = 1, report_to = "none", bf16 = True, fp16 = False, **extra), **kw); tr.train()
            return sorted(f for f in os.listdir(d + "_ck/checkpoint-2") if "adapter" in f or "optimizer" in f)
        go(T + " trainer checkpoint", train)
        go(T + " merged_16bit", lambda: (p.save_pretrained_merged(d + "_m16", t, save_method = "merged_16bit"), cfg(d + "_m16"))[1])
        if bits == "4bit": go(T + " merged_4bit_forced", lambda: (p.save_pretrained_merged(d + "_m4", t, save_method = "merged_4bit_forced"), cfg(d + "_m4"))[1])
        del m, p; torch.cuda.empty_cache()
'''
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1500)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); obs = {"state": a.state, "runs": []}; W = a.out.resolve().parent / f"s8_{a.state}"; W.mkdir(parents = True, exist_ok = True); (W / "run.py").write_text(RUN)
for tf, trl in (("4.57.6", "0.22.2"), ("5.27.1", "1.20.0")):
    lib = W.parent / f"tf{tf}"
    if not lib.exists():
        p = subprocess.run([a.python, "-m", "pip", "install", "-q", "--target", str(lib), f"transformers=={tf}", "huggingface_hub" + ("<1.0" if tf[0] == "4" else ">=1.0"), "tokenizers>=0.22.0,<=0.23.0" if tf[0] == "4" else "tokenizers>=0.23.1,<0.24.0", "--no-deps"], capture_output = True, text = True)
        q = subprocess.run([a.python, "-m", "pip", "install", "-q", "--target", str(lib), f"trl=={trl}", "--no-deps"], capture_output = True, text = True); obs.setdefault("pip", []).append((p.stderr + q.stderr)[-800:])
    v = subprocess.run([a.python, "-c", "import transformers, tokenizers, huggingface_hub, trl; print('LIB', transformers.__version__, tokenizers.__version__, huggingface_hub.__version__, trl.__version__)"], capture_output = True, text = True, env = {**os.environ, "PYTHONPATH": str(lib)}); print((v.stdout + v.stderr)[-600:], flush = True)
    d = W / tf; d.mkdir(exist_ok = True)
    p = subprocess.run([a.python, "-u", str(W / "run.py")], capture_output = True, text = True, cwd = str(d), timeout = a.timeout, env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ck), str(lib)]), "WANDB_MODE": "disabled"})
    L = p.stdout.splitlines(); obs["runs"].append({"tf": tf, "rc": p.returncode, "ok": [l for l in L if l.startswith("OK")], "fail": [l for l in L if l.startswith("FAIL")], "note": [l for l in L if l.startswith(("NOTE", "TF"))], "tail": p.stderr[-2500:]}); a.out.write_text(json.dumps(obs, indent = 1)); print("\n".join(l for l in L if l[:4] in ("OK t", "OK f", "OK v", "FAIL", "NOTE", "TF 4", "TF 5")), flush = True)
sys.exit(0)
