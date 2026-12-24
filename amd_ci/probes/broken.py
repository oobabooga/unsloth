# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Throwaway CI check. python broken.py FOLDER : bitsandbytes in this environment (copied to FOLDER first) works, raises, or kills the process; does unsloth still import, load and train?"""
import importlib.util, json, os, shutil, subprocess, sys
D = os.path.abspath(sys.argv[1]); os.makedirs(D, exist_ok = True); R = {}
real = os.path.dirname(importlib.util.find_spec("bitsandbytes").origin); BODY = r'''
import sys, json, os
order = sys.argv[1]
if order == "transformers first": import transformers
import unsloth
from unsloth import FastLanguageModel
import torch, bitsandbytes as bnb, transformers, peft
m, tok = FastLanguageModel.from_pretrained("unsloth/SmolLM2-135M-Instruct-bnb-4bit", max_seq_length = 128, load_in_4bit = True)
m = FastLanguageModel.get_peft_model(m, r = 8, target_modules = ["q_proj", "v_proj"], random_state = 1)
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
tr = SFTTrainer(model = m, processing_class = tok, train_dataset = Dataset.from_dict({"text": [f"Question {i}: what is {i} plus {i}? Answer: {2 * i}. " * 4 for i in range(16)]}), args = SFTConfig(output_dir = os.environ["WBN_OUT"], per_device_train_batch_size = 2, max_steps = 5, learning_rate = 1e-3, logging_steps = 1, report_to = "none", save_strategy = "no", seed = 1, optim = "adamw_8bit"))
tr.train(); o = getattr(tr.optimizer, "optimizer", tr.optimizer)
print("OUT " + json.dumps(dict(wins = "ours" if getattr(bnb, "__unsloth_shim__", False) else "package", file = bnb.__file__[-60:], device = str(next(m.parameters()).device), optimizer = type(o).__module__, losses = [round(h["loss"], 4) for h in tr.state.log_history if "loss" in h])))
'''
kinds = {"works": None, "raises": "raise OSError('[WinError 126] The specified module could not be found: libbitsandbytes_cuda132.dll')", "kills the process": "os._exit(77)"}
for name, code in kinds.items():
    top = os.path.join(D, name.replace(" ", "_")); shutil.rmtree(top, ignore_errors = True); pkg = os.path.join(top, "bitsandbytes"); shutil.copytree(real, pkg); mark = os.path.join(top, "imported.txt"); f = os.path.join(pkg, "__init__.py"); src = open(f, encoding = "utf-8").read()
    head = f"import os\nopen({mark!r}, 'a').write('x')\n"; open(f, "w", encoding = "utf-8").write(head + (code or "") + "\n" if code else src.replace("\nimport ", "\n" + head + "import ", 1))
    for order in ("unsloth first", "transformers first"):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([top, os.environ.get("PYTHONPATH", "")]), "WBN_OUT": os.path.join(D, "o"), "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "UNSLOTH_COMPILE_LOCATION": os.path.join(top, "cc")}; [env.pop(k) for k in list(env) if k.startswith("UNSLOTH_BNB_SHIM")]
        p = subprocess.run([sys.executable, "-c", BODY, order], env = env, cwd = D, capture_output = True, text = True, encoding = "utf-8", errors = "replace"); l = [x for x in p.stdout.splitlines() if x.startswith("OUT ")]
        R[f"{name}, {order}"] = {**(json.loads(l[-1][4:]) if l else {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-900:]}), "package was imported": os.path.exists(mark), "says": [x[:240] for x in (p.stdout + p.stderr).splitlines() if "bitsandbytes" in x.lower() and not x.startswith("OUT")][:4]}
        if os.path.exists(mark): os.remove(mark)
print("BROKEN " + json.dumps(R), flush = True)
