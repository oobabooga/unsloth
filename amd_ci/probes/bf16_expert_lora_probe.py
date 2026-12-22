#!/usr/bin/env python3
"""Per state: Trainer.train() on a tiny random Qwen3-MoE with automatic bfloat16 expert LoRA. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path

TINY = os.path.abspath(os.environ.get("TINY_DIR", "tiny24996"))

def arm(mode, out):
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    print("TREE", unsloth.__file__, flush=True)
    import unsloth.models.loader as L
    L._auto_bf16_lora_choice = lambda *a, **k: True   # pretend the card is short on memory
    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset
    def build():
        model, tok = FastLanguageModel.from_pretrained(TINY, max_seq_length=128, load_in_4bit=False, dtype=torch.bfloat16)
        model = FastLanguageModel.get_peft_model(model, r=64, lora_alpha=64, random_state=3407,
            target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing=False)
        return model, tok
    ds = Dataset.from_list([{"text": f"Item {i}: the square of {i} is {i*i}. " * 6} for i in range(64)])
    def trainer(steps, optimizer=None):
        torch.manual_seed(3407)
        model, tok = build()
        kw = {}
        if mode == "adamwbf16":
            from unsloth.optimizers.bf16_adamw import AdamWBF16, prepare_bf16_training
            r = prepare_bf16_training(model)
            model = r if r is not None else model
            kw["optimizers"] = (AdamWBF16([p for p in model.parameters() if p.requires_grad], lr=1e-3), None)
        args = SFTConfig(output_dir=out + ".ck", max_steps=steps, per_device_train_batch_size=2, learning_rate=1e-3,
            optim="adamw_4bit_unsloth" if mode != "adamwbf16" else "adamw_torch", logging_steps=1, report_to="none", seed=3407,
            save_steps=4, save_strategy="steps", dataset_text_field="text", max_length=128, bf16=True, warmup_steps=0, dataset_num_proc=1)
        return SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=args, **kw)
    res = {"mode": mode}
    t = trainer(8)
    torch.cuda.reset_peak_memory_stats()
    t.train()
    ps = [p for p in t.model.parameters() if p.requires_grad]
    opt = t.optimizer
    while hasattr(getattr(opt, "optimizer", None), "param_groups"): opt = opt.optimizer
    res.update(peak_gib=torch.cuda.max_memory_allocated()/2**30, dtypes={str(d): sum(p.dtype == d for p in ps) for d in {p.dtype for p in ps}},
        tagged=sum(bool(getattr(p, "_unsloth_auto_bf16_lora", False)) for p in ps), adapter_m=sum(p.numel() for p in ps)/1e6,
        opt=type(opt).__name__, kernel_calls=getattr(opt, "kernel_calls", None), kernel32=getattr(opt, "kernel_32bit_calls", None),
        losses=[h["loss"] for h in t.state.log_history if "loss" in h])
    final = [p.detach().float().cpu() for p in ps]
    del t, ps, opt
    if mode == "adamw4bit":
        t = trainer(8); t.train(resume_from_checkpoint=out + ".ck/checkpoint-4")
        ps = [p for p in t.model.parameters() if p.requires_grad]
        res["resume_losses"] = [h["loss"] for h in t.state.log_history if "loss" in h]
        res["resume_dtypes"] = sorted({str(p.dtype) for p in ps})
        res["resume_max_diff"] = max(float((a - b.detach().float().cpu()).abs().max()) for a, b in zip(final, ps))
    json.dump(res, open(out, "w"))

def rounding():
    import unsloth, torch
    from unsloth.optimizers.adamw_4bit import AdamW4bit
    from unsloth.optimizers.bf16_adamw import AdamWBF16
    out = {}
    for name, cls, shape, bits in (("4bit", AdamW4bit, (256, 256), 4), ("8bit", AdamW4bit, (256, 256), 8), ("32bit", AdamW4bit, (16, 16), 32), ("adamwbf16", AdamWBF16, (256, 256), 32)):
        ps = [torch.nn.Parameter(torch.ones(shape, dtype=torch.bfloat16, device="cuda")) for _ in range(8)]
        o = cls(ps, lr=1e-4, weight_decay=0.0)
        if bits == 8: o._bits = lambda *a, **k: 8
        for _ in range(40):
            for p in ps: p.grad = torch.ones_like(p)
            o.step()
        out[name] = [float(torch.stack([p.detach().float().mean() for p in ps]).mean()), sorted(o.state[ps[0]])]
    print("ROUNDING", json.dumps(out), flush=True)



def make_tiny():
    import torch
    from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
    tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B")
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=len(tok) + 64, hidden_size=1024, intermediate_size=2048, moe_intermediate_size=1024,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=4, head_dim=128, num_experts=32, num_experts_per_tok=4,
        decoder_sparse_step=1, max_position_embeddings=2048, tie_word_embeddings=True)
    Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(TINY); tok.save_pretrained(TINY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    co = str(Path(a.checkout).resolve())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    work = a.out.resolve().parent / f"work_{a.state}"; work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=co + os.pathsep + os.environ.get("PYTHONPATH", ""), TINY_DIR=str(work / "tiny"))
    me = [sys.executable, os.path.abspath(__file__)]
    def run(args, extra=None):
        r = subprocess.run(me + args, env=dict(env, **(extra or {})), cwd=str(work), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print("ARM", a.state, args[:2], "rc", r.returncode, flush=True); print(r.stdout[-6000:], flush=True)
        return r
    obs = {"state": a.state, "checkout": co, "arms": {}}
    r = run(["make_tiny"]); obs["tiny_rc"] = r.returncode
    for label, mode, extra in (("adamw4bit", "adamw4bit", {}), ("adamw4bit_again", "adamw4bit", {}),
            ("rounding_off", "off", {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0"}), ("adamwbf16", "adamwbf16", {}),
            ("adamw4bit_torchpath", "adamw4bit", {"UNSLOTH_ADAMW_4BIT_TRITON": "0"})):
        out = str(work / (label + ".json"))
        r = run([mode, out], extra)
        lines = r.stdout.splitlines()
        o = json.load(open(out)) if os.path.exists(out) else {"error": lines[-1:] }
        o["rc"] = r.returncode
        o["tree"] = [l for l in lines if l.startswith("TREE")]
        o["notes"] = [l[:300] for l in lines if "LoRA adapter" in l or "stay float32" in l or "failed" in l or "ValueError" in l][:8]
        obs["arms"][label] = o
    r = run(["rounding"])
    got = [l for l in r.stdout.splitlines() if l.startswith("ROUNDING ")]
    obs["rounding"] = json.loads(got[0][9:]) if got else {"error": r.stdout[-600:]}
    a.out.write_text(json.dumps(obs, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        if sys.argv[1] == "make_tiny": make_tiny()
        elif sys.argv[1] == "rounding": rounding()
        else: arm(sys.argv[1], sys.argv[2])
    else:
        main()
