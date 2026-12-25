#!/usr/bin/env python3
"""Two models in one process on Transformers 4.57.6: does the first one still train after the second is loaded? main against the fix."""
import argparse, json, os, subprocess, sys
from pathlib import Path
CORE, ZOO = "23b99592996f4c74a533e2314b84111c84dab748", "5b4796f70ac7ff91a29b8c27d37be0fe2410c89f"
PAIR = r'''"""pair.py A B ORDER: load A, load B, LoRA on A, train A two steps. Kinds: L or M (FastLanguageModel, FastModel) + 4, 8, 16, F (full finetuning) + q (Qwen3) or l (Llama). Nothing is saved."""
import sys, os, json, time
A, B, ORDER = sys.argv[1:4]; CPU = not os.path.exists("/dev/kfd") and os.environ.get("CUDA_VISIBLE_DEVICES", "x") == ""
if CPU: os.environ["UNSLOTH_FORCE_CPU"] = "1"
import unsloth, torch, transformers
from unsloth import FastLanguageModel, FastModel
N = {"q": os.environ.get("PAIR_Q", "trl-internal-testing/tiny-Qwen3ForCausalLM"), "l": os.environ.get("PAIR_L", "trl-internal-testing/tiny-LlamaForCausalLM-3.2"), "g": "hf-internal-testing/tiny-random-Gemma3ForCausalLM"}
def load(k):
    FM = FastModel if k[0] == "M" else FastLanguageModel; b = k[1:-1]
    m, t = FM.from_pretrained(N[k[-1]], max_seq_length = 128, load_in_4bit = b == "4", load_in_8bit = b == "8", full_finetuning = b == "F", **(dict(qat_scheme = "int8-int4") if b == "Q" else {}), dtype = torch.bfloat16 if CPU else None)
    return FM, m, t
def lora(FM, m): return FM.get_peft_model(m, r = 4, lora_alpha = 4, random_state = 1, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing = os.environ.get("PAIR_GC", "unsloth"))
def attn(m):
    try: from unsloth.models.llama import running_forward
    except ImportError: running_forward = lambda m: type(m).forward
    a = [x for x in m.modules() if type(x).__name__.endswith("Attention")][0]; f = running_forward(a); r = [x for x in m.modules() if "Rotary" in type(x).__name__]
    return type(a).__module__.split(".")[-1], getattr(f, "__name__", None), sorted({type(x).__name__ for x in r}), type(m).__name__
import unsloth_zoo; R = dict(tf = transformers.__version__, A = A, B = B, order = ORDER, core = os.path.dirname(unsloth.__file__).split(os.sep)[-2], zoo = os.path.dirname(unsloth_zoo.__file__).split(os.sep)[-2]); step = "load A"
try:
    FA, a, ta = load(A); other = None
    if ORDER == "after": step = "lora A"; a = lora(FA, a)
    if B != "none": step = "load B"; FB, other, tb = load(B)
    if ORDER == "before": step = "lora A"; a = lora(FA, a)
    R["path"] = attn(a); step = "train A"
    from datasets import Dataset; from trl import SFTConfig, SFTTrainer
    data = Dataset.from_dict({"text": ["Hello there, how are you today? I am fine and you, thanks for asking."] * 8})
    tr = SFTTrainer(model = a, processing_class = ta, train_dataset = data, args = SFTConfig(output_dir = "out", per_device_train_batch_size = 2, max_steps = 3, learning_rate = 1e-2, save_strategy = "no", logging_steps = 1, report_to = "none", bf16 = not CPU and unsloth.is_bfloat16_supported(), fp16 = not CPU and not unsloth.is_bfloat16_supported(), use_cpu = CPU, dataset_text_field = "text", optim = "adamw_torch", seed = 1))
    tr.train(); R["loss"] = [round(x["loss"], 5) for x in tr.state.log_history if "loss" in x]
    x = ta("Hello there, how are", return_tensors = "pt").to(a.device)
    step = "generate A"; FA.for_inference(a); R["gen"] = a.generate(**x, max_new_tokens = 6, do_sample = False)[0].tolist()[-6:]
    if other is not None:
        x = tb("Hello there, how are", return_tensors = "pt").to(other.device)
        step = "generate B"; FB.for_inference(other); R["genB"] = other.generate(**x, max_new_tokens = 6, do_sample = False)[0].tolist()[-6:]
        step = "generate A again"; x = ta("Hello there, how are", return_tensors = "pt").to(a.device); g = a.generate(**x, max_new_tokens = 6, do_sample = False)[0].tolist()[-6:]; assert g == R["gen"], g
    R["ok"] = True
except BaseException as e:
    import traceback; tb_ = [f for f in traceback.extract_tb(e.__traceback__) if "unsloth" in f.filename or "transformers" in f.filename or "peft" in f.filename][-2:]
    R.update(ok = False, step = step, error = type(e).__name__ + " " + str(e)[:200].replace("\n", " "), at = [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in tb_])
print("PAIR", json.dumps(R), flush = True)
'''
PATCH = r'''diff --git a/tests/test_two_models_one_process.py b/tests/test_two_models_one_process.py
new file mode 100644
index 0000000000..13aa343943
--- /dev/null
+++ b/tests/test_two_models_one_process.py
@@ -0,0 +1,113 @@
+# SPDX-License-Identifier: AGPL-3.0-only
+# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
+
+"""Loading a second model (a DPO / GRPO reference, a teacher) must not change how the first one gets its LoRA."""
+
+import pytest
+
+torch = pytest.importorskip("torch")
+transformers = pytest.importorskip("transformers")
+
+
+class _Taken(Exception):
+    pass
+
+
+def _tiny():
+    config = transformers.LlamaConfig(
+        hidden_size = 16,
+        intermediate_size = 32,
+        num_hidden_layers = 1,
+        num_attention_heads = 2,
+        num_key_value_heads = 2,
+        vocab_size = 32,
+    )
+    return transformers.LlamaForCausalLM(config)
+
+
+def _path_taken(monkeypatch, method, model, last_load):
+    from unsloth.models import llama as unsloth_llama
+
+    def taken(*args, **kwargs):
+        raise _Taken
+
+    monkeypatch.setattr(unsloth_llama.FastBaseModel, method, staticmethod(taken), raising = False)
+    monkeypatch.setenv("UNSLOTH_USE_NEW_MODEL", last_load)
+    # The Llama path refuses both calls below, so nothing is built.
+    refused = dict(r = "not a rank", random_state = None, use_gradient_checkpointing = False)
+    arguments = refused if method == "get_peft_model" else {}
+    try:
+        getattr(unsloth_llama.FastLlamaModel, method)(model, **arguments)
+    except _Taken:
+        return "FastModel"
+    except TypeError:
+        return "FastLanguageModel"
+
+
+@pytest.mark.parametrize("method", ["get_peft_model", "patch_peft_model"])
+@pytest.mark.parametrize("last_load", ["0", "1"])
+def test_the_model_decides_not_the_last_load(monkeypatch, method, last_load):
+    from unsloth.models._utils import _mark_new_model_path
+
+    # 8-bit, full finetuning, QAT and unsupported architectures load through FastModel even from FastLanguageModel.
+    model = _mark_new_model_path(_tiny(), True)
+    assert _path_taken(monkeypatch, method, model, last_load) == "FastModel"
+    model = _mark_new_model_path(_tiny(), False)
+    assert _path_taken(monkeypatch, method, model, last_load) == "FastLanguageModel"
+
+
+@pytest.mark.parametrize("method", ["get_peft_model", "patch_peft_model"])
+@pytest.mark.parametrize(
+    "last_load, expected",
+    [("0", "FastLanguageModel"), ("1", "FastModel")],
+)
+def test_a_model_unsloth_never_stamped_follows_the_last_load(
+    monkeypatch, method, last_load, expected
+):
+    assert _path_taken(monkeypatch, method, _tiny(), last_load) == expected
+
+
+def test_a_fast_model_keeps_its_forwards_when_fastmodel_compiles_its_family(monkeypatch):
+    import gc
+    import sys
+    import types
+
+    from unsloth.models import llama as unsloth_llama
+
+    modeling = types.ModuleType("transformers.models.faketwo.modeling_faketwo")
+    patcher_module = types.ModuleType("unsloth.models.faketwo")
+
+    def stock_forward(self):
+        return "stock"
+
+    layer = type(
+        "FakeLayer",
+        (torch.nn.Module,),
+        {"__module__": modeling.__name__, "forward": stock_forward},
+    )
+    patcher = type("FastFakeModel", (), {"__module__": patcher_module.__name__})
+    modeling.FakeLayer = patcher_module.FakeLayer = layer
+    patcher_module.FastFakeModel = patcher
+    monkeypatch.setitem(sys.modules, modeling.__name__, modeling)
+    monkeypatch.setitem(sys.modules, patcher_module.__name__, patcher_module)
+
+    snapshot = unsloth_llama._snapshot_transformers_modules(patcher)
+    layer.forward = lambda self: "fast"
+    unsloth_llama._record_pre_patch_changes(snapshot)
+    unsloth_llama._gate_pre_patch_to_unsloth_models(snapshot)
+    first = torch.nn.Sequential(layer())
+    unsloth_llama.mark_unsloth_fast_path(first)
+    assert first[0].forward() == "fast"
+
+    for _ in range(2):  # a second and a third model of the family through FastModel
+        with unsloth_llama.stock_transformers_family(["faketwo"]):
+            # The compiler copies the forward the class holds now, so it must be transformers' own.
+            assert vars(layer)["forward"] is stock_forward
+        assert first[0].forward() == "fast" and layer().forward() == "stock"
+
+    # Nothing is put back for a model that is gone.
+    del first
+    gc.collect()
+    with unsloth_llama.stock_transformers_family(["faketwo"]):
+        pass
+    assert vars(layer)["forward"] is stock_forward
diff --git a/unsloth/models/_utils.py b/unsloth/models/_utils.py
index 1436711c42..def8b9ff2f 100644
--- a/unsloth/models/_utils.py
+++ b/unsloth/models/_utils.py
@@ -22,6 +22,8 @@ __all__ = [
     "_drop_float16_overflowing_attention_dropout",
     "_mark_full_finetuning",
     "_is_full_finetuning",
+    "_mark_new_model_path",
+    "_is_new_model_path",
     "is_vLLM_available",
     "prepare_model_for_kbit_training",
     "xformers",
@@ -6863,6 +6865,23 @@ def _is_full_finetuning(model):
     return bool(full_finetuning)
 
 
+def _mark_new_model_path(model, new_model_path):
+    """Record which loader built this model. UNSLOTH_USE_NEW_MODEL is process wide and every load rewrites it, so with two models (a DPO / GRPO reference, a teacher) the first one took the second one's LoRA path: its layers then ran Unsloth's fast forwards without the rotary embedding those need."""
+    try:
+        model._unsloth_new_model_path = bool(new_model_path)
+    except Exception:
+        pass
+    return model
+
+
+def _is_new_model_path(model):
+    """The model's own answer when the stamp exists; UNSLOTH_USE_NEW_MODEL describes the last load, so it is only the fallback for a model this process never stamped."""
+    new_model_path = getattr(model, "_unsloth_new_model_path", None)
+    if new_model_path is None:
+        return os.environ.get("UNSLOTH_USE_NEW_MODEL", "0") == "1"
+    return bool(new_model_path)
+
+
 def is_vLLM_available():
     return _package_available("vllm")
 
diff --git a/unsloth/models/llama.py b/unsloth/models/llama.py
index 10f0285da5..525d7cf577 100644
--- a/unsloth/models/llama.py
+++ b/unsloth/models/llama.py
@@ -17,6 +17,7 @@ import torch
 import contextlib
 import math
 import functools
+import weakref
 from typing import Optional, Tuple, List, Union
 
 from ._accelerate_onload import (
@@ -4077,14 +4078,21 @@ def running_forward(module, name = "forward"):
     return method
 
 
+_FAST_PATH_MODELS = weakref.WeakSet()
+
+
 def mark_unsloth_fast_path(model):
     """Opt every module of an Unsloth-loaded model into the patched forwards."""
+    _FAST_PATH_MODELS.add(model)
     for module in model.modules():
         module._unsloth_fast_path = True
 
 
 def restore_transformers_family(model_types):
-    """Undo pre_patch before FastModel compiles a family: the compiler copies whatever forwards the classes hold."""
+    """Undo pre_patch before FastModel compiles a family: the compiler copies whatever forwards the classes hold.
+
+    Returns the gated methods it took off."""
+    removed = {}
     for model_type in model_types:
         modeling = sys.modules.get(f"transformers.models.{model_type}.modeling_{model_type}")
         record = (
@@ -4096,11 +4104,30 @@ def restore_transformers_family(model_types):
         for name, value in changed_globals.items():
             setattr(modeling, name, value)
         for (cls, name), value in changed_attrs.items():
+            if getattr(vars(cls).get(name), "_unsloth_gated", False):
+                removed[cls, name] = vars(cls)[name]
             if value is _MISSING:
                 if name in vars(cls):
                     delattr(cls, name)
             else:
                 setattr(cls, name, value)
+    return removed
+
+
+@contextlib.contextmanager
+def stock_transformers_family(model_types):
+    """transformers' own classes while FastModel compiles a family. Afterwards the gated methods go back for a model
+    FastLanguageModel loaded earlier; the new model never runs them (they act on marked modules only)."""
+    removed = restore_transformers_family(model_types)
+    try:
+        yield
+    finally:
+        if removed:
+            loaded = [module for model in list(_FAST_PATH_MODELS) for module in model.modules()]
+            in_use = {type(module) for module in loaded}
+            for (cls, name), method in removed.items():
+                if any(issubclass(kind, cls) for kind in in_use):
+                    setattr(cls, name, method)
 
 
 def _base_weight_dtype(proj):
@@ -5298,6 +5325,7 @@ class FastLlamaModel:
             **_tokenizer_cache_kwargs,
         )
 
+        _mark_new_model_path(model, False)
         mark_unsloth_fast_path(model)
         model, tokenizer = patch_tokenizer(model, tokenizer)
         model, tokenizer = model_patcher.post_patch(model, tokenizer, correct_dtype = dtype)
@@ -5634,13 +5662,12 @@ class FastLlamaModel:
         # PEFT < 0.21 drops a scalar layer 0 with layers_pattern.
         if isinstance(layers_to_transform, int) and not isinstance(layers_to_transform, bool):
             layers_to_transform = [layers_to_transform]
-        # The flag reflects the LAST load, not this model.
         _text_seq2seq = _is_text_seq2seq_config(getattr(model, "config", None))
         # Read from the class so an already wrapped PeftModel keeps the legacy path.
         _has_lora_remap = callable(getattr(type(model), "unsloth_lora_target_modules", None))
         if target_modules is _DEFAULT_TARGET_MODULES and not (_text_seq2seq or _has_lora_remap):
             target_modules = _default_lora_target_modules(model)
-        if os.environ.get("UNSLOTH_USE_NEW_MODEL", "0") == "1" or _text_seq2seq or _has_lora_remap:
+        if _is_new_model_path(model) or _text_seq2seq or _has_lora_remap:
             for peft_arg, flag in (
                 ("finetune_vision_layers", False),
                 ("finetune_language_layers", True),
@@ -6373,9 +6400,7 @@ class FastLlamaModel:
         # it to False, which would silently disable it at train time.
         model._unsloth_gradient_checkpointing = use_gradient_checkpointing
         reject_alora(model)
-        if os.environ.get("UNSLOTH_USE_NEW_MODEL", "0") == "1" or _is_text_seq2seq_config(
-            getattr(model, "config", None)
-        ):
+        if _is_new_model_path(model) or _is_text_seq2seq_config(getattr(model, "config", None)):
             return FastBaseModel.patch_peft_model(
                 model = model,
                 use_gradient_checkpointing = use_gradient_checkpointing,
diff --git a/unsloth/models/loader.py b/unsloth/models/loader.py
index 98e08b80e3..6181ec54ab 100644
--- a/unsloth/models/loader.py
+++ b/unsloth/models/loader.py
@@ -24,7 +24,7 @@ from ._utils import (
 from ._custom_dtype import register_custom_dtype
 from ..bnb_shim import refuse_int8 as bnb_shim_refuse_int8, vllm_blocked as bnb_shim_vllm_blocked
 from .granite import FastGraniteModel
-from .llama import FastLlamaModel, logger, _vllm_will_load_weights, restore_transformers_family
+from .llama import FastLlamaModel, logger, _vllm_will_load_weights, stock_transformers_family
 from ._rope_scaling import _fold_rope_parameters
 from .mistral import FastMistralModel
 from .qwen2 import FastQwen2Model
@@ -4338,8 +4338,7 @@ class FastModel(FastBaseModel):
         use_gradient_checkpointing = apply_unsloth_gradient_checkpointing(
             use_gradient_checkpointing, max_seq_length, dtype
         )
-        restore_transformers_family(model_types)
-        with redirector:
+        with stock_transformers_family(model_types), redirector:
             patch_loss_functions(torch_compile = False)
             model_types, supports_sdpa = unsloth_compile_transformers(
                 dtype = dtype,
diff --git a/unsloth/models/vision.py b/unsloth/models/vision.py
index a0557463e6..514b868f4a 100644
--- a/unsloth/models/vision.py
+++ b/unsloth/models/vision.py
@@ -7204,6 +7204,7 @@ class FastBaseModel:
         # Saving restores sentencepiece assets from the repo name alone, which carries no branch. Stamped here, not per processor branch, so a fallback cannot lose it.
         _mark_loaded_revision(tokenizer, _tokenizer_revision)
         model = _mark_forced_float32(model, do_forced_float32)
+        model = _mark_new_model_path(model, True)
         model = _mark_full_finetuning(model, full_finetuning)
         model = _mark_bfloat16_mixed_precision(model, bfloat16_mixed_precision)
         if _explicit_flex:
'''
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 600)
a = ap.parse_args(); obs = {"state": a.state, "runs": []}; W = a.out.resolve().parent / f"pr_{a.state}"; W.mkdir(parents = True, exist_ok = True); (W / "pair.py").write_text(PAIR); (W / "fix.patch").write_text(PATCH); lib = W.parent / "tf457"
for n, u, s in (("core", "unsloth", CORE), ("zoo", "unsloth-zoo", ZOO)): subprocess.run(f"git init -q {W}/{n} && cd {W}/{n} && git fetch -q --depth 1 https://github.com/unslothai/{u} {s} && git checkout -q FETCH_HEAD", shell = True, check = True)
if a.state != "base": subprocess.run(f"cd {W}/core && git apply --whitespace=nowarn ../fix.patch && git diff --stat | tail -1", shell = True, check = True)
if not lib.exists(): p = subprocess.run([a.python, "-m", "pip", "install", "-q", "--target", str(lib), "--no-deps", "transformers==4.57.6", "huggingface_hub==0.36.2", "tokenizers==0.22.2", "trl==0.24.0"], capture_output = True, text = True); obs["pip"] = p.stderr[-800:]
for A, B in (("L4g", "none"), ("L4g", "L4q"), ("L8q", "none"), ("L8q", "L4q"), ("L8q", "L16q"), ("L16g", "none"), ("L16g", "L16l"), ("L4q", "none"), ("L4q", "M4q")):
    d = W / f"{A}_{B}"; d.mkdir(exist_ok = True)
    try: p = subprocess.run([a.python, "-u", str(W / "pair.py"), A, B, "before"], capture_output = True, text = True, errors = "replace", cwd = str(d), timeout = a.timeout, env = {**os.environ, "PYTHONPATH": os.pathsep.join([f"{W}/core", f"{W}/zoo", str(lib)]), "WANDB_MODE": "disabled", "PAIR_Q": "unsloth/Qwen3-0.6B", "PAIR_TF": "1"}); out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: out, err, rc = "", "TIMEOUT", -9
    l = next((json.loads(x[5:]) for x in out.splitlines() if x.startswith("PAIR {")), None); obs["runs"].append({"A": A, "B": B, "rc": rc, "res": l, "tail": "" if l else (out + err)[-1500:]}); a.out.write_text(json.dumps(obs, indent = 1)); print("##", A, B, l or (out + err)[-300:], flush = True)
sys.exit(0)
