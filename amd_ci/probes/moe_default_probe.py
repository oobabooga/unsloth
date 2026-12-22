#!/usr/bin/env python3
"""Tiny Zaya / Muse Spark on the GPU: from_pretrained, default get_peft_model, 3 train steps. Observes only."""
import argparse
ap = argparse.ArgumentParser()
for f in ("--state", "--checkout", "--out"): ap.add_argument(f, required=True)
A, _ = ap.parse_known_args()
OUT, STATE = A.out, A.state
import importlib.util, os, subprocess, sys
_spec = importlib.util.find_spec("transformers")
if _spec is None or not os.path.isdir(os.path.join(os.path.dirname(_spec.origin), "models", "zaya")):
    # The installed release predates Zaya: overlay one that has it, for this process only.
    _ov = os.path.join(os.path.dirname(os.path.abspath(OUT)), "tf_overlay_" + STATE)
    _req = ["transformers==5.27.1", "huggingface_hub>=2.4,<3", "tokenizers>=0.23.1,<0.24", "kernels>=0.19.1,<0.20"]
    for _c in (["uv", "pip", "install", "-q", "--no-deps", "--target", _ov, "--python", sys.executable], [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", _ov]):
        try:
            subprocess.run(_c + _req, check=True, stdout=sys.stderr); break
        except Exception as _e:
            print("overlay:", _e, file=sys.stderr)
    sys.path.insert(1, _ov); importlib.invalidate_caches()

OBS = {"cells": {}}
import unsloth, torch, transformers, sys, json, logging
from unsloth import FastModel
print("ARM", unsloth.__file__, transformers.__version__, torch.cuda.get_device_name(0))
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer, models as tm, pre_tokenizers
import os
TMP = os.path.dirname(os.path.abspath(OUT)) + "/tiny_" + STATE; os.makedirs(TMP, exist_ok=True)
def tok(d):
    t = Tokenizer(tm.WordLevel({"<unk>":0,"<pad>":1,"<s>":2,"</s>":3, **{f"w{i}":i+4 for i in range(120)}}, unk_token="<unk>")); t.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>").save_pretrained(d)
z = dict(vocab_size=128, hidden_size=32, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=4, router_hidden_size=8, pad_token_id=1, bos_token_id=2, eos_token_id=3)
def build_zaya():
    return transformers.ZayaForCausalLM(transformers.ZayaConfig(**z))
def build_muse():
    T = transformers
    x = dict(vocab_size=128, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, moe_intermediate_size=16, moe_hidden_size=32, num_local_experts=4, num_experts_per_tok=2, pad_token_id=1, bos_token_id=2, eos_token_id=3, mlp_layer_types=None)
    c = T.MuseSparkConfig()
    d = c.to_dict()
    text = T.MuseSparkForConditionalGeneration.config_class.sub_configs["text_config"]
    vis = dict(num_hidden_layers=1, hidden_size=32, num_attention_heads=4, intermediate_size=32)
    aud = dict(hidden_sizes=(8, 8, 8, 8), depths=(1, 1, 1, 1), out_hidden_size=32)
    kinds = sorted(set(d["text_config"].get("mlp_layer_types") or [])); print("mlp kinds", kinds)
    moe = [k for k in kinds if "moe" in k.lower() or "sparse" in k.lower()]
    x["mlp_layer_types"] = [moe[0]] * 2 if moe else None
    return T.MuseSparkForConditionalGeneration(T.MuseSparkConfig(text_config=x, vision_config=vis, audio_config=aud))
for name, build in (("zaya", build_zaya), ("muse_spark", build_muse)):
  for four in (False, True):
    key = f"{name}|4bit={four}"
    try:
        torch.manual_seed(0); d = os.path.join(TMP, "tiny_" + name); m = build().to(torch.float16); m.save_pretrained(d); tok(d)
        model, tk = FastModel.from_pretrained(d, max_seq_length=64, load_in_4bit=four)
        model = FastModel.get_peft_model(model, r=4, lora_alpha=8, random_state=0)
        FastModel.for_training(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        ids = torch.arange(4, 36, device="cuda")[None].repeat(2, 1); ls = []
        for s in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(False) else torch.float16):
                l = model(input_ids=ids, labels=ids).loss
            l.backward(); gn = {}
            for n, p in model.named_parameters():
                if p.requires_grad and "expert" in n and p.grad is not None: gn[n] = float(p.grad.norm())
            opt.step(); opt.zero_grad(); ls.append(round(float(l), 4))
        wr = sorted({x.parameter_name for x in model.modules() if hasattr(x, "parameter_name")})
        mg = None
        if not four:
          try:
            import glob, shutil
            from safetensors.torch import load_file
            FastModel.for_inference(model); q = d + "_merged"; shutil.rmtree(q, ignore_errors=True)
            model.save_pretrained_merged(q, tk, save_method="merged_16bit")
            L = lambda x: {k: v.float() for f in glob.glob(x + "/*.safetensors") for k, v in load_file(f).items()}
            u, w = L(d), L(q); st = [k for k in u if k.endswith(("experts.gate_up_proj", "experts.down_proj")) or ("experts." in k and "_proj" in k)]
            mg = dict(same_keys=set(u) == set(w), changed=sorted(k for k in st if k in w and not torch.equal(u[k], w[k])), unchanged=sorted(k for k in st if k in w and torch.equal(u[k], w[k])))
            err = {}
            for nm, mod in model.named_modules():
                if hasattr(mod, "parameter_name") and hasattr(mod, "get_delta_weight"):
                    k = next((k for k in w if k.endswith(nm.split("model.", 1)[1].split(".base_layer")[0] + "." + mod.parameter_name)), None)
                    if k: err[k] = round(float((w[k] - u[k] - mod.get_delta_weight("default").float().cpu()).abs().max()), 5)
            mg["max_err_vs_lora_delta"] = err
          except Exception as e: mg = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
        print("MERGED", key, json.dumps(mg))
        OBS["cells"][key] = dict(merged=mg, **dict(wrapped=wr, losses=ls, expert_tensors_with_grad=sum(v > 0 for v in gn.values()), expert_lora=len(gn), finite=all(v == v for v in gn.values())))
    except Exception as e:
        import traceback; traceback.print_exc(); OBS["cells"][key] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")

OBS.update(has_models=hasattr(transformers, "ZayaForCausalLM") and hasattr(transformers, "MuseSparkForConditionalGeneration"), torch=torch.__version__, hip=getattr(torch.version, "hip", None), gpu=torch.cuda.is_available(), arch=getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if torch.cuda.is_available() else None, transformers=transformers.__version__, unsloth_file=unsloth.__file__, checkout=os.path.abspath(A.checkout))
open(OUT, "w").write(json.dumps(OBS, indent=1, default=str))
