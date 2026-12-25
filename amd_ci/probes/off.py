import os,sys,glob,json,shutil,torch,collections
import unsloth.models._utils as U
U.is_integrated_unified_memory_gpu=lambda: False   # host and device memory are the same chips here; the swap code runs as on a discrete card
from unsloth import FastLanguageModel
from transformers import AutoModelForCausalLM
from safetensors.torch import load_file
M=os.environ["M"]; O=os.environ["HOME"]+"/off"; shutil.rmtree(O,ignore_errors=True)
model,tok=FastLanguageModel.from_pretrained(M+"/q4",max_seq_length=256,load_in_4bit=True,offload_layers=14)
model=FastLanguageModel.get_peft_model(model,r=8,lora_alpha=16,random_state=3407)
from datasets import Dataset; from trl import SFTConfig,SFTTrainer
text="The secret word is sloth. Sloths are slow and happy animals."
ds=Dataset.from_dict({"text":[text+tok.eos_token]*64})
r=SFTTrainer(model=model,processing_class=tok,train_dataset=ds,args=SFTConfig(output_dir=O+"_t",dataset_text_field="text",max_steps=20,learning_rate=1e-3,per_device_train_batch_size=2,report_to="none",save_strategy="no",logging_steps=20)).train()
full=tok(text,return_tensors="pt").input_ids
def nll(m):
    m.eval()
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16): return round(float(m(input_ids=full.to("cuda"),labels=full.to("cuda")).loss),4)
print("RESULT train loss",r.training_loss,"nll",nll(model),"layers",type(getattr(model.get_base_model().model.layers,"_unsloth_block_swap",None)).__name__,flush=True)
def step(n,f):
    try: print("RESULT",n,f(),flush=True)
    except BaseException as e: print("RESULT",n,"RAISES",type(e).__name__,str(e)[-300:].replace("\n"," "),flush=True); import traceback; print("\n".join("  File "+l for l in "".join(traceback.format_tb(e.__traceback__)[-6:]).splitlines()),flush=True)
def look(d):
    t={}; [t.update(load_file(f)) for f in glob.glob(d+"/*.safetensors")]; c=json.load(open(d+"/config.json"))
    k=dict(collections.Counter(str(v.dtype) for v in t.values())); z=sum(v.is_floating_point() and not v.any() for v in t.values())
    m=AutoModelForCausalLM.from_pretrained(d,dtype=None if c.get("quantization_config") else torch.bfloat16,device_map={"":0}); return dict(dtypes=k,zero=int(z),quant=(c.get("quantization_config") or {}).get("quant_method"),nll=nll(m))
def lora16(): model.save_pretrained_merged(O+"1",tok,save_method="merged_16bit"); return look(O+"1")
step("LoRA model merged_16bit",lora16)
g=model.merge_and_unload()
step("nll after merge_and_unload",lambda: nll(g))
def m16(): g.save_pretrained_merged(O+"2",tok,save_method="merged_16bit"); return look(O+"2")
step("unloaded merged_16bit",m16)
def f4(): g.save_pretrained_merged(O+"3",tok,save_method="merged_4bit_forced"); return look(O+"3")
step("unloaded merged_4bit_forced",f4)
def gg():
    from unsloth import save as S
    got={}
    def convert(model_directory=None,**kw): got.update(look(model_directory)); raise KeyboardInterrupt
    S.save_to_gguf=convert
    try: g.save_pretrained_gguf(O+"4",tok,quantization_method="q8_0")
    except KeyboardInterrupt: pass
    return got
step("unloaded gguf input",gg)
