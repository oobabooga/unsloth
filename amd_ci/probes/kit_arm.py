"""One arm. env: KIND bnb|fp4, BITS 4|8, FMT nvfp4|mxfp4, TAG"""
import os, glob, json, shutil, torch
E=os.environ.get; tag=E("TAG"); H=os.environ["HOME"]; O=f"{H}/out_{tag}"; shutil.rmtree(O,ignore_errors=True)
import unsloth, unsloth_zoo, transformers
print("PATHS", unsloth.__file__, unsloth_zoo.__file__, transformers.__version__, flush=True)
from unsloth import FastLanguageModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
def written(d):
    o={}
    for f in glob.glob(d+"/*.safetensors"): o.update(load_file(f))
    return o, json.load(open(d+"/config.json"))
def step(name,f):
    try: print("RESULT",name,f(),flush=True)
    except BaseException as e: print("RESULT",name,"RAISES",type(e).__name__,str(e)[-300:].replace("\n"," "),flush=True); import traceback; print("\n".join("  File "+l for l in "".join(traceback.format_tb(e.__traceback__)[-7:]).splitlines()),flush=True)
if E("KIND")=="bnb":
    four=E("BITS","4")=="4"
    name=E("M")+("/q4" if four else "/q16")
    model,tok=FastLanguageModel.from_pretrained(name,max_seq_length=256,load_in_4bit=four,load_in_8bit=not four)
    model=FastLanguageModel.get_peft_model(model,r=8,lora_alpha=16,random_state=3407)
    from datasets import Dataset; from trl import SFTConfig,SFTTrainer
    ds=Dataset.from_dict({"text":["The secret word is sloth. Sloths are slow and happy animals."+tok.eos_token]*64})
    r=SFTTrainer(model=model,processing_class=tok,train_dataset=ds,args=SFTConfig(output_dir=O+"_t",dataset_text_field="text",max_steps=30,learning_rate=1e-3,per_device_train_batch_size=2,report_to="none",save_strategy="no",logging_steps=30)).train()
    print("RESULT train loss",r.training_loss)
    ids=tok("The secret word is",return_tensors="pt").input_ids
    text="The secret word is sloth. Sloths are slow and happy animals."
    full=tok(text,return_tensors="pt").input_ids
    def nll(m): 
        m.eval()
        with torch.no_grad(): return round(float(m(input_ids=full.to(m.device),labels=full.to(m.device)).loss),4)
    print("RESULT nll of the trained LoRA model",nll(model))
    import collections
    print("RESULT weights",dict(collections.Counter(f"{type(p).__name__} {p.dtype} state={getattr(p,'quant_state',None) is not None or getattr(p,'SCB',None) is not None}" for n,p in model.named_parameters() if "_proj" in n and "lora_" not in n)))
    merged=model.merge_and_unload()
    step("nll after merge_and_unload",lambda: nll(merged))
    def m16():
        merged.save_pretrained_merged(O,tok,save_method="merged_16bit")
        t,c=written(O); kinds={}
        for v in t.values(): kinds[str(v.dtype)]=kinds.get(str(v.dtype),0)+1
        m=AutoModelForCausalLM.from_pretrained(O,dtype=torch.float16 if not c.get("quantization_config") else None,device_map={"":0})
        return dict(dtypes=kinds,quant=(c.get("quantization_config") or {}).get("quant_method"),nll=nll(m))
    step("merged_16bit",m16)
    def gg():
        # What the GGUF converter is handed; the conversion itself needs llama.cpp and was not part of the change.
        from unsloth import save as S
        got={}
        def convert(model_directory=None,**kw):
            t,c=written(model_directory); k={}
            for v in t.values(): k[str(v.dtype)]=k.get(str(v.dtype),0)+1
            got.update(dtypes=k,quant=(c.get("quantization_config") or {}).get("quant_method")); raise KeyboardInterrupt
        S.save_to_gguf=convert
        try: merged.save_pretrained_gguf(O+"_gguf",tok,quantization_method="q8_0")
        except KeyboardInterrupt: pass
        return got
    step("gguf",gg)
elif E("KIND")=="fp4":
    d=O+"_src"; torch.manual_seed(0)
    tok=AutoTokenizer.from_pretrained(E("M")+"/q16")
    c=transformers.Qwen3MoeConfig(vocab_size=len(tok)+8,hidden_size=256,intermediate_size=256,moe_intermediate_size=256,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,head_dim=64,num_experts=4,num_experts_per_tok=2,decoder_sparse_step=1,max_position_embeddings=512)
    m=transformers.Qwen3MoeForCausalLM(c).half()
    with torch.no_grad():
        for p in m.parameters(): p.normal_(0,0.005)
    m.save_pretrained(d); tok.save_pretrained(d); del m
    model,tok=FastLanguageModel.from_pretrained(d,max_seq_length=256,dtype=torch.float16,load_in_4bit=E("FMT"))
    q=model.model.layers[0].self_attn.o_proj
    print("RESULT layer",type(q).__name__,"global scale",float(q.weight_global_scale) if hasattr(q,"weight_global_scale") else None)
    def go():
        model.save_pretrained_merged(O,tok,save_method="merged_16bit"); t,_=written(O); s,_=written(d)
        k="model.layers.0.self_attn.o_proj.weight"; z=[n for n,v in t.items() if not v.any()]
        return dict(tensors=len(t),all_zero=len(z),o_proj_error=round(float((t[k].float()-s[k].float()).norm()/s[k].float().norm()),4),dtype=str(t[k].dtype))
    step("merged_16bit",go)
if E("KIND")=="ml":
    # Studio's batched trainer for queued jobs, with the model really loaded with layers (and the embedding) in host RAM.
    import queue, types, sys
    os.environ["UNSLOTH_STUDIO_HOME"]=O+"_home"
    from core.training import multi_lora_trainer as mlt
    from datasets import Dataset
    R=lambda n: Dataset.from_dict({"text":[f"The secret word number {i} is sloth. Sloths are slow and happy animals." for i in range(n)]})
    if E("BASE")=="gguf":
        model,tok=FastLanguageModel.from_pretrained(E("M")+"/gguf",gguf_file="Qwen3-0.6B-Q4_K_M.gguf",max_seq_length=256,load_in_4bit=False,gguf_packed=True,offload_layers=14)
    else:
        torch.manual_seed(0); d=O+"_src"; tok=AutoTokenizer.from_pretrained(E("M")+"/q16")
        c=transformers.LlamaConfig(vocab_size=len(tok)+8,hidden_size=512,intermediate_size=1024,num_hidden_layers=8,num_attention_heads=8,num_key_value_heads=4,tie_word_embeddings=False,max_position_embeddings=512)
        transformers.LlamaForCausalLM(c).half().save_pretrained(d); tok.save_pretrained(d)
        model,tok=FastLanguageModel.from_pretrained(d,max_seq_length=256,load_in_4bit=True,offload_layers=4,**({} if E("EMB","")=="" else {"offload_embedding":True}))
    print("RESULT embedding on",model.get_input_embeddings().weight.device,"layers",type(getattr(model.model.layers,"_unsloth_block_swap",None)).__name__)
    tr=types.SimpleNamespace(model=None,tokenizer=None,should_stop=False,save_on_stop=True,load_in_4bit=False,is_cpt=False,gguf_file=None)
    mlt._new_trainer=lambda: tr; mlt._detect_model=lambda *a: None
    mlt._format_dataset=lambda t,cfg,k,*a: {"dataset":R(8),"final_format":""}
    def load(trainer,config,hf_token,q): trainer.model,trainer.tokenizer=model,tok; return False
    mlt._load_base=load; mlt._start_stop_reader=lambda *a: None
    cfg=lambda r,s: dict(model_name="tiny/x",local_datasets=[r],format_type="",learning_rate=1e-3,num_epochs=1,batch_size=2,lora_r=8,lora_alpha=16,random_seed=s,max_steps=4,optim="adamw_torch",warmup_steps=0,weight_decay=0.0,gradient_accumulation_steps=2,packing=False)
    ev=[]
    class Q:
        def put(self,e): ev.append(e)
    a,b=cfg("a",1),cfg("b",2)
    mlt.run_multi_lora_training(Q(),queue.Queue(),{**a,"max_seq_length":256,"gradient_checkpointing":"unsloth","target_modules":["all-linear"],"batch_members":[{"run_id":"a","config":a},{"run_id":"b","config":b}]})
    err=[str(e.get("error"))[-250:] for e in ev if e.get("type")=="error"]
    print("RESULT batch",dict(kinds=sorted({e.get("type") for e in ev}),losses=[round(e["loss"],3) for e in ev if isinstance(e.get("loss"),(int,float))][:10],error=err[:1]),"peak GB",round(torch.cuda.max_memory_allocated()/2**30,2) if torch.cuda.is_available() else None)
if E("KIND")=="lm":
    # Step time with most layers in host RAM and 4 accumulated micro-batches, optimizer state offloaded or not.
    import time, statistics
    from datasets import Dataset; from trl import SFTConfig,SFTTrainer
    from transformers import TrainerCallback
    model,tok=FastLanguageModel.from_pretrained(E("M")+"/q16",max_seq_length=1024,load_in_4bit=False,offload_layers=24)
    model=FastLanguageModel.get_peft_model(model,r=8,lora_alpha=16,random_state=3407)
    ds=Dataset.from_dict({"text":["The secret word is sloth. Sloths are slow and happy animals. "*90]*200})
    class T(TrainerCallback):
        t=[]
        def on_step_begin(self,*a,**k): torch.cuda.synchronize(); self.t.append(time.perf_counter())
        def on_step_end(self,*a,**k): torch.cuda.synchronize(); self.t[-1]=time.perf_counter()-self.t[-1]
    r=SFTTrainer(model=model,processing_class=tok,train_dataset=ds,callbacks=[T()],args=SFTConfig(output_dir=O+"_t",dataset_text_field="text",max_length=1024,max_steps=14,learning_rate=1e-4,per_device_train_batch_size=1,gradient_accumulation_steps=4,report_to="none",save_strategy="no",logging_steps=1,seed=3407))
    r.train()
    from unsloth_zoo import block_swap_layer_major as z
    print("RESULT lm",dict(windows=z.layer_major_stats().get("windows"),median_s=round(statistics.median(T.t[5:]),3),steps=[round(x,2) for x in T.t],peak=round(torch.cuda.max_memory_allocated()/2**30,2),losses=[h["loss"] for h in r.state.log_history if "loss" in h][-3:]))
