import os, json, sys, inspect, warnings
import unsloth
from unsloth import FastLanguageModel
assert unsloth.__file__.startswith(os.environ["ARM_TREE"]), unsloth.__file__
import torch, transformers
from transformers import Trainer, TrainingArguments, default_data_collator
from transformers.utils.generic import find_labels
from datasets import Dataset
assert transformers.__version__ == os.environ["TFV"], transformers.__version__
C = torch.cuda.is_available(); assert not (C and os.environ.get("PR_W")), "local GPU visible"; dev = "cuda" if C else "cpu"
dt = torch.float32 if not C else torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
R = {"tf": transformers.__version__, "gpu": torch.cuda.get_device_name(0) if C else "cpu"}
def att(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}: {str(e)[:160]}"
for name in ["trl-internal-testing/tiny-LlamaForCausalLM-3.2", "trl-internal-testing/tiny-Qwen3ForCausalLM", "hf-internal-testing/tiny-random-MistralForCausalLM"]:
    r = R[name.split("/")[1]] = {}
    model, tok = FastLanguageModel.from_pretrained(name, max_seq_length=256, load_in_4bit=False, dtype=dt)
    r["forward_in_llama_or_mistral"] = type(model).forward.__module__
    r["find_labels_plain"] = find_labels(type(model))
    model = FastLanguageModel.get_peft_model(model, r=8, target_modules=["q_proj","v_proj"], random_state=3407)
    r["find_labels_peft"] = find_labels(type(model))
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 200, (16, 24), generator=g).tolist()
    base_cols = {"input_ids": ids, "attention_mask": [[1]*24]*16, "labels": ids}
    ds = Dataset.from_dict({**base_cols, "text": ["x"]*16, "foo": [1]*16, "shift_label_note": [2]*16})
    dsc = Dataset.from_dict({**base_cols, "cache": [1]*16})
    args = TrainingArguments(output_dir="/tmp/o", max_steps=3, per_device_train_batch_size=2, per_device_eval_batch_size=4, report_to="none", logging_steps=1, seed=3407, learning_rate=1e-3, save_strategy="no", fp16=dt==torch.float16, bf16=dt==torch.bfloat16, **({} if C else {'use_cpu': True}))
    tr = Trainer(model=model, args=args, train_dataset=ds, eval_dataset=ds, data_collator=default_data_collator)
    r["label_names"] = tr.label_names
    r["can_return_loss"] = getattr(tr, "can_return_loss", None)
    r["accepts_loss_kwargs"] = getattr(tr, "model_accepts_loss_kwargs", None)
    r["kept"] = att(lambda: tr._remove_unused_columns(ds, "t").column_names)
    r["signature_columns"] = list(tr._signature_columns or [])
    r["kept_dataset_has_cache_column"] = att(lambda: tr._remove_unused_columns(dsc, "t").column_names)
    def run():
        tr.train(); return [round(h["loss"], 5) for h in tr.state.log_history if "loss" in h]
    r["train_losses"] = att(run)
    r["eval"] = att(lambda: {k: round(v, 5) for k, v in tr.evaluate().items() if k == "eval_loss"})
    FastLanguageModel.for_inference(model)
    P = torch.tensor(ids[:1]).to(dev); m = torch.ones_like(P); n = 15
    G = dict(max_new_tokens=8, min_new_tokens=8, do_sample=False, pad_token_id=0)
    full = att(lambda: model.generate(input_ids=P, attention_mask=m, **G)[0, 24:].tolist()); r["generate"] = full
    def pre():
        with torch.no_grad(): return model(input_ids=P[:, :n], attention_mask=m[:, :n], use_cache=True).past_key_values
    r["generate_past_key_values"] = att(lambda: model.generate(input_ids=P, attention_mask=m, past_key_values=pre(), **G)[0, 24:].tolist())
    r["generate_dynamic_cache"] = att(lambda: model.generate(input_ids=P, attention_mask=m, past_key_values=transformers.DynamicCache(), **G)[0, 24:].tolist())
    def manual(**k):
        with torch.no_grad():
            c = model(input_ids=P[:, :23], use_cache=True).past_key_values
            o = model(input_ids=P[:, 23:], past_key_values=c, use_cache=True, **k)
            ref = model(input_ids=P).logits[:, -1]
            return [type(o).__name__, bool((o[0][:, -1] - ref).abs().max() <= 0.03 * ref.abs().max())]
    r["manual_step"] = att(manual)
    r["manual_step_pos"] = att(lambda: manual(position_ids=torch.tensor([[23]]).to(dev)))
    del tr, model
print("RESULT " + json.dumps(R))
