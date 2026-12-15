#!/usr/bin/env python3
"""AMDG child: UNSLOTH_ROCM_TUNABLEOP=1 through unsloth_zoo.training_utils.prepare_model_for_training on a tiny real
model with PEFT LoRA, then N text-only training steps at varying lengths. Per step: the TunableOp phase Unsloth
recorded, whether torch is still tuning, wildcard fallback, the number of tuned results, wall time. JSON to --out.

AMDG_FAKE_TUNABLE=1 (CPU dry run only): a recording stand-in for torch.cuda.tunable and a fake ROCm build."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--model", required = True)
ap.add_argument("--kind", choices = ("vlm", "causal"), required = True)
ap.add_argument("--steps", type = int, default = 5)
ap.add_argument("--lens", default = "48,40,56,36,60,44")
args = ap.parse_args()
res: dict = {"model": args.model, "kind": args.kind, "stage": "start", "steps": []}


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = repr)


def main():
    import torch
    fake = os.environ.get("AMDG_FAKE_TUNABLE") == "1"
    if fake:
        import types
        torch.version.hip = "7.14.0"
        st = {"tuning": False, "wild": False, "results": []}

        def _tuning_enable(v):
            st["tuning"] = bool(v)
        tun = types.SimpleNamespace(
            enable = lambda v: None, tuning_enable = _tuning_enable, wildcard_fallback_enable = lambda v: st.update(wild = bool(v)),
            get_results = lambda: list(st["results"]), get_validators = lambda: [], read_file = lambda p: os.path.isfile(p),
            set_filename = lambda p, b = False: None, set_max_tuning_duration = lambda ms: None,
            tuning_is_enabled = lambda: st["tuning"], wildcard_fallback_is_enabled = lambda: st["wild"])
        torch.cuda.tunable = tun
        device = "cpu"
    else:
        tun = torch.cuda.tunable
        device = "cuda"
    import transformers
    import peft
    from unsloth_zoo.training_utils import prepare_model_for_training
    from unsloth_zoo import rocm_tunableop as rt
    res["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                       "transformers": transformers.__version__, "peft": peft.__version__,
                       "unsloth_zoo_file": sys.modules["unsloth_zoo"].__file__,
                       "rocm_tunableop_file": rt.__file__}
    if not fake:
        res["versions"]["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    res["has_api"] = rt.available(torch)
    dtype = torch.bfloat16
    if args.kind == "vlm":
        cls = getattr(transformers, "AutoModelForImageTextToText", None) or transformers.AutoModelForVision2Seq
    else:
        cls = transformers.AutoModelForCausalLM
    model = cls.from_pretrained(args.model, dtype = dtype).to(device)
    cfg = peft.LoraConfig(r = 8, lora_alpha = 8, lora_dropout = 0.0, target_modules = "all-linear")
    model = peft.get_peft_model(model, cfg)
    res["stage"] = "prepare"; dump()
    model = prepare_model_for_training(model, use_gradient_checkpointing = False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    res["n_trainable"] = len(trainable)
    res["first_trainable"] = trainable[0] if trainable else None
    res["last_trainable"] = trainable[-1] if trainable else None
    res["after_prepare"] = dict(rt.TUNABLEOP_STATE)
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
    vocab = int(getattr(getattr(model.config, "text_config", None), "vocab_size", 0) or model.config.vocab_size)
    g = torch.Generator().manual_seed(0)
    lens = [int(x) for x in args.lens.split(",")]
    res["stage"] = "train"; dump()
    for i in range(args.steps):
        T = lens[i % len(lens)]
        ids = torch.randint(10, min(vocab, 1000), (1, T), generator = g).to(device)
        if not fake:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        out.loss.backward()
        opt.step(); opt.zero_grad(set_to_none = True)
        if not fake:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        s = {"step": i + 1, "T": T, "s": round(dt, 4), "loss": float(out.loss.detach()),
             "phase": rt.TUNABLEOP_STATE.get("phase"), "error": rt.TUNABLEOP_STATE.get("error")}
        try:
            s["tuning_on"] = bool(tun.tuning_is_enabled())
            s["wildcard_on"] = bool(tun.wildcard_fallback_is_enabled())
            s["n_results"] = len(list(tun.get_results() or ()))
        except Exception as e:  # noqa: BLE001
            s["tun_error"] = repr(e)
        res["steps"].append(s)
        dump()
    path = rt.TUNABLEOP_STATE.get("path")
    res["final_state"] = dict(rt.TUNABLEOP_STATE)
    res["table_written"] = bool(path and os.path.isfile(path))
    res["stage"] = "done"


try:
    main()
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {e}"[:600]
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
