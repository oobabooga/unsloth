import argparse
import json
import os
from pathlib import Path
import traceback

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path, required=True)
p.add_argument("--state", required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.parent.mkdir(parents=True, exist_ok=True)
root = a.out.parent.resolve() / ("train_" + a.state)
root.mkdir(exist_ok=True)
os.environ.update(UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE="1",
                  UNSLOTH_COMPILE_LOCATION=str(root / "compiled"),
                  TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
                  TORCHINDUCTOR_COMPILE_THREADS="1", UNSLOTH_DISABLE_AUTO_UPDATES="1")
obs = {}
try:
    import unsloth
    import torch, trl
    from datasets import Dataset
    from trl import GRPOTrainer, GRPOConfig
    obs.update(hip=torch.version.hip, trl=trl.__version__, device=torch.cuda.get_device_name())
    model,tok = unsloth.FastLanguageModel.from_pretrained(
        "trl-internal-testing/tiny-Qwen3ForCausalLM", max_seq_length=512, load_in_4bit=False, dtype=None)
    model = unsloth.FastLanguageModel.get_peft_model(model,r=8,lora_alpha=8,lora_dropout=0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        random_state=3407, use_gradient_checkpointing="unsloth")
    rows=Dataset.from_list([{"prompt":f"Write a sentence with the number {n}."} for n in range(24)])
    def score(completions, **kwargs):
        return [len(s)*0.1+i*0.001 for i,s in enumerate(completions)]
    cfg=GRPOConfig(output_dir=str(root),max_steps=5,per_device_train_batch_size=2,
        gradient_accumulation_steps=1,learning_rate=5e-6,lr_scheduler_type="constant",
        loss_type="dapo",beta=0.04,num_generations=2,max_completion_length=16,
        logging_steps=1,optim="adamw_torch",seed=3407,save_strategy="no",report_to="none",
        bf16=True,fp16=False,use_vllm=False,mask_truncated_completions=False)
    trainer=GRPOTrainer(model=model,processing_class=tok,args=cfg,reward_funcs=[score],train_dataset=rows)
    fn=trainer._generate_and_score_completions
    seen=[]
    def record(*args,**kwargs):
        result=fn(*args,**kwargs)
        if "unsloth_sample_weight" in result:
            seen.append(result["unsloth_sample_weight"].detach().tolist())
        return result
    trainer._generate_and_score_completions=record
    params=[x for x in model.parameters() if x.requires_grad]
    before=[x.detach().clone() for x in params]
    trainer.train()
    steps=[r for r in trainer.state.log_history if "loss" in r]
    obs.update(steps=steps,weights=seen,changed=sum(not torch.equal(x,y) for x,y in zip(before,params)),
               gpu=all(x.is_cuda for x in params),breaks=dict(torch._dynamo.utils.counters["graph_break"]),
               graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"])
except Exception:
    obs["error"]=traceback.format_exc()[-4000:]
    print(obs["error"],flush=True)
finally:
    a.out.write_text(json.dumps(obs,default=str),encoding="utf-8")
