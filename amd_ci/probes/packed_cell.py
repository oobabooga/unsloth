"""One (tree, model) cell: real trainer setup + a few steps, with the packed-row verdict, its cost and (diag) every block's ratio."""
import json, os, sys, time
T0 = time.time()
tree, name, mode = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, tree)
import unsloth
assert os.path.abspath(unsloth.__file__).startswith(os.path.abspath(tree)), unsloth.__file__
import torch, transformers
from unsloth import FastModel
from unsloth.models import _block_compile as bc, rl
import unsloth.trainer as T
out = {"tree": os.path.basename(tree), "model": name, "mode": mode, "torch": torch.__version__, "tf": transformers.__version__,
       "gpu": torch.cuda.get_device_name(0)}
model, tok = FastModel.from_pretrained(name, max_seq_length=1024, load_in_4bit=os.environ.get("LOAD4", "1") == "1")
model = FastModel.get_peft_model(model, r=8, lora_alpha=8, lora_dropout=0, random_state=3407, use_gradient_checkpointing="unsloth")
from datasets import Dataset
import random
random.seed(0)
words = "the quick brown fox jumps over a lazy dog while seven bright stars watch from beyond the quiet river of time".split()
texts = [" ".join(random.choice(words) for _ in range(random.randint(30, 500))) for _ in range(64)]
probe = {"s": 0.0, "calls": []}
real = rl._packing_honored
def timed(*a, **k):
    torch.cuda.synchronize(); t = time.time()
    try:
        v = real(*a, **k); probe["calls"].append(str(v)); return v
    except Exception as e:
        probe["calls"].append(repr(e)[:300]); raise
    finally:
        torch.cuda.synchronize(); probe["s"] += time.time() - t
rl._packing_honored = timed
verdicts = []
pv = T._packed_rows_verdict
def seen(*a, **k):
    v = pv(*a, **k); verdicts.append(v); return v
T._packed_rows_verdict = seen
from trl import SFTTrainer, SFTConfig
steps = int(os.environ.get("STEPS", "8"))
torch.cuda.reset_peak_memory_stats()
t = time.time()
trainer = SFTTrainer(model=model, processing_class=getattr(tok, "tokenizer", tok), train_dataset=Dataset.from_dict({"text": texts}),
    args=SFTConfig(output_dir="/tmp/o", dataset_text_field="text", max_length=1024, per_device_train_batch_size=1, gradient_accumulation_steps=4,
                   max_steps=steps, logging_steps=1, learning_rate=2e-4, optim=os.environ.get("OPTIM", "adamw_8bit"), seed=3407, report_to="none", save_strategy="no",
                   dataset_num_proc=1))
out["setup_s"] = round(time.time() - t, 1); out["probe_s"] = round(probe["s"], 1); out["honored"] = probe["calls"]; out["verdict"] = verdicts
out["padding_free"] = str(getattr(trainer.args, "padding_free", None)); out["packing"] = str(getattr(trainer.args, "packing", None))
out["collator"] = type(trainer.data_collator).__name__
if mode == "diag" and hasattr(rl, "_CompiledBlockCheck"):
    ratios = []
    target = model.get_base_model()
    unknown = type(target).__module__.split(".")[0] not in T._KNOWN_MODEL_PACKAGES
    prb = target if unknown else getattr(target, "model", target)
    blocks = [m for m in prb.modules() if type(m) in bc._WRAPPED_CLASSES and m.__dict__.get("_unsloth_block_mode") != bc._OFF]
    index = {id(b): i for i, b in enumerate(blocks)}
    class Diag(rl._CompiledBlockCheck):
        def __call__(self, block, args, kwargs, o):
            h = args[0] if args else kwargs["hidden_states"]
            if self.row == "compiled" and block in self.moved:
                c = self.moved[block].flatten().double()
                with self.compiled(): l = (self.run(block, h, args, kwargs) - self.second(o)).flatten().double()
                ratios.append((index[id(block)], str(bc._layer_kind(block)[:4]), round((l.abs().mean() / c.abs().mean()).item(), 5),
                               round((l @ c / (c @ c)).item(), 5), round((c.abs().mean() / self.second(o).abs().mean()).item(), 6), int(l.numel())))
            return super().__call__(block, args, kwargs, o)
    kinds, chk = bc.compiled_block_kinds, rl._CompiledBlockCheck
    bc.compiled_block_kinds = lambda m: blocks; rl._CompiledBlockCheck = Diag
    ids = None
    from unsloth.models.rl import _text_prepended_position_ids
    transform = _text_prepended_position_ids if verdicts and verdicts[-1] == "text_prepended" else None
    out["diag_honored"] = real(prb, transform, packed_lengths=True)
    bc.compiled_block_kinds, rl._CompiledBlockCheck = kinds, chk
    out["n_blocks"] = len(blocks); out["n_kinds"] = len(kinds(prb))
    out["ratios"] = ratios
    # Negative control: compiled attention that ignores the border must be found.
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as A
    import torch.nn.functional as F
    saved = {k: A[k] for k in ("sdpa", "flex_attention", "flash_attention_2") if k in A}
    def broken(orig):
        def attend(module, q, k, v, mask, *a, **kw):
            if torch.compiler.is_compiling():
                g = q.shape[1] // k.shape[1]
                if g > 1: k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
                o = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), is_causal=True, scale=getattr(module, "scaling", None))
                return o.transpose(1, 2).contiguous(), None
            return orig(module, q, k, v, mask, *a, **kw)
        return attend
    torch._dynamo.reset()
    for k, f in saved.items(): A[k] = broken(f)
    try: out["broken_compiled_honored"] = str(real(prb, transform, packed_lengths=True))
    except Exception as e: out["broken_compiled_honored"] = repr(e)[:300]
    for k, f in saved.items(): A[k] = f
    torch._dynamo.reset()
else:
    stamps = []
    from transformers import TrainerCallback
    class C(TrainerCallback):
        def on_step_end(self, *a, **k): torch.cuda.synchronize(); stamps.append(time.time())
    trainer.add_callback(C())
    t = time.time(); trainer.train()
    out["train_s"] = round(time.time() - t, 1); out["steps_s"] = [round(b - a, 2) for a, b in zip([t] + stamps, stamps)]
    hist = trainer.state.log_history
    out["loss"] = [round(h["loss"], 4) for h in hist if "loss" in h]; out["gnorm"] = [round(float(h["grad_norm"]), 3) for h in hist if "grad_norm" in h]
out["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
out["total_s"] = round(time.time() - T0, 1)
print("CELL " + json.dumps(out), flush=True)
