import argparse, json, os, sys
from pathlib import Path as P
parser=argparse.ArgumentParser()
for k in ["checkout","out","state"]:
    parser.add_argument("--"+k,required=True)
opt=parser.parse_args()
arm=opt.state
sys.path.insert(0,opt.checkout)
os.environ["UNSLOTH_COMPILE_LOCATION"]=str(P(os.environ["RUNNER_TEMP"])/("kto_cache_"+arm))
os.environ["UNSLOTH_DISABLE_AUTO_UPDATES"]="1"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"]="1"
import unsloth
from unsloth import FastLanguageModel
import torch,trl,transformers
from datasets import Dataset,disable_progress_bars
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast,LlamaConfig,LlamaForCausalLM,set_seed
from trl import KTOTrainer,KTOConfig
print(arm,unsloth.__file__,torch.cuda.get_device_name(),trl.__version__,transformers.__version__,KTOTrainer)
disable_progress_bars()
set_seed(3407)
words=["<pad>","<unk>","<s>","</s>","q","a","yes","no"]+[str(i) for i in range(128)]
tok=Tokenizer(models.WordLevel({w:i for i,w in enumerate(words)},unk_token="<unk>"))
tok.pre_tokenizer=pre_tokenizers.Whitespace()
t=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token="<pad>",unk_token="<unk>",bos_token="<s>",eos_token="</s>",model_max_length=64)
cfg=LlamaConfig(vocab_size=len(t),hidden_size=128,intermediate_size=256,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,pad_token_id=0,bos_token_id=2,eos_token_id=3)
device_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
fixture=str(P("tiny_"+arm).resolve())
LlamaForCausalLM(cfg).save_pretrained(fixture)
t.model_input_names=["input_ids","attention_mask"]
t.save_pretrained(fixture)
model,t=FastLanguageModel.from_pretrained(fixture,max_seq_length=64,dtype=device_dtype,load_in_4bit=False,use_gradient_checkpointing=False)
model=FastLanguageModel.get_peft_model(model,r=4,lora_alpha=8,target_modules=["q_proj","v_proj"],use_gradient_checkpointing=False,random_state=3407)
rows=Dataset.from_list([dict(prompt=f"q {i} ",completion=f"a {label} {i}",label=label=="yes") for i in range(64) for label in ("yes","no")])
args=KTOConfig(output_dir="out_"+arm,seed=3407,per_device_train_batch_size=2,gradient_accumulation_steps=1,max_steps=3,learning_rate=0.0002,logging_steps=1,report_to="none",save_strategy="no",max_length=32,max_prompt_length=16,gradient_checkpointing=False,fp16=device_dtype==torch.float16,bf16=device_dtype==torch.bfloat16,optim="adamw_torch",disable_tqdm=True,dataset_num_proc=None)
trainer=KTOTrainer(model=model,args=args,processing_class=t,train_dataset=rows,eval_dataset=rows.select(range(8)))
d=trainer.train_dataset
print("columns",d.column_names,d[0])
order=list(d["completion"])
eval_ok=list(trainer.eval_dataset["completion"])==list(rows["completion"][:8])
own=sum(int(r["prompt"].split()[1])==int(t.decode(r["KL_completion_input_ids"],skip_special_tokens=True).split()[-1]) for r in d)

trainer.train()
logs=[v for v in trainer.state.log_history if "grad_norm" in v]
obs=dict(own=own,rows=len(d),eval_ok=eval_ok,seeded=order==list(rows.shuffle(seed=3407)["completion"]),device=str(next(trainer.model.parameters()).device),hip=torch.version.hip,trl=trl.__version__,trainer=str(KTOTrainer),loss=[v["loss"] for v in logs],grad=[v["grad_norm"] for v in logs],graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"],breaks=sum(torch._dynamo.utils.counters["graph_break"].values()))
P(opt.out).write_text(json.dumps(obs),encoding="utf-8")
