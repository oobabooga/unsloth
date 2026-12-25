import os,sys,torch,traceback,collections
import unsloth; from unsloth import FastLanguageModel
import transformers,peft,bitsandbytes
print("ENV",transformers.__version__,peft.__version__,bitsandbytes.__version__,torch.__version__,unsloth.__file__)
m,tok=FastLanguageModel.from_pretrained((sys.argv[1:] or [os.environ["M"]+"/q4"])[0],max_seq_length=256,load_in_4bit=True)
ids=tok("The secret word is",return_tensors="pt").input_ids.to(m.device)
def go(n,f):
    try: print("RES",n,f())
    except BaseException as e: print("RES",n,"RAISES",type(e).__name__,str(e)[:200]); print("".join(traceback.format_tb(e.__traceback__)[-5:]))
def fwd(x): 
    with torch.no_grad(): return x(input_ids=ids).logits[0,-1,:3].tolist()
go("plain 4bit forward",lambda: fwd(m))
for n,x in m.named_modules():
    if "proj" in n and not hasattr(x.weight,"quant_state"): print("RES dense",n,x.weight.dtype); break
m=FastLanguageModel.get_peft_model(m,r=8,lora_alpha=16,random_state=3407)
for n,p in m.named_parameters():
    if "lora_B" in n: torch.nn.init.normal_(p,0,1e-3)
go("lora forward",lambda: fwd(m))
g=m.merge_and_unload()
print("RES dtypes",collections.Counter(f"{type(p).__name__} {p.dtype} qs={getattr(getattr(p,'quant_state',None),'dtype',None)}" for p in g.parameters()))
go("merged forward",lambda: fwd(g))
go("merged generate",lambda: tok.decode(g.generate(input_ids=ids,max_new_tokens=5)[0]))
def ac():
    with torch.autocast(ids.device.type,dtype=torch.bfloat16): return fwd(g)
go("merged forward autocast",ac)
