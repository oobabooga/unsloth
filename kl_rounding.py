"""How storing a merged LoRA in bf16 changes a model's answers. All compute is float32; only the stored weights differ.
Arms: exact (float32), exact again, base without the LoRA, nearest bf16, random bf16 (3 seeds), and random only in layers where nearest keeps under 98% of the LoRA (3 seeds).
KL is over the exact model's own greedy answers. Public models and datasets only."""
import json,torch,math,zlib,random
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
import os,sys,time
BB=int(os.environ.get('BBATCH','20')); N,NEW=int(os.environ.get('BN','100')),int(os.environ.get('BNEW','160')); DEV='cuda' if torch.cuda.is_available() else 'cpu'; GENALL=os.environ.get('BGEN','1')=='1'
SQL="You are a SQLite expert. Given a database schema and a question, write one SQLite query that answers it. Put only the query inside <sql></sql> tags."
def sql(): return [[{"role":"system","content":SQL},{"role":"user","content":f"Schema:\n{x['context']}\n\nQuestion: {x['question']}"}] for x in load_dataset("b-mc2/sql-create-context",split="train").shuffle(seed=0).select(range(N))]
def gsm(): return [[{"role":"user","content":x["question"]}] for x in load_dataset("openai/gsm8k","main",split="test").shuffle(seed=0).select(range(N))]
def alp(): return [[{"role":"user","content":x["instruction"]+("\n\n"+x["input"] if x["input"] else "")}] for x in load_dataset("tatsu-lab/alpaca",split="train").shuffle(seed=0).select(range(N))]
def code(): return [[{"role":"user","content":x["prompt"]}] for x in load_dataset("google-research-datasets/mbpp","sanitized",split="test").shuffle(seed=0).select(range(N))]
def orca(): return [[{"role":"system","content":x["system"]},{"role":"user","content":x["question"][:1500]}] for x in load_dataset("Intel/orca_dpo_pairs",split="train").shuffle(seed=0).select(range(N))]
def rnd(x,dt,seed):
    n=x.to(dt); f=n.float(); o=torch.nextafter(n.cpu(),torch.where(f>x,-math.inf,math.inf).to(dt).cpu()).to(x.device).float(); g=torch.Generator(x.device).manual_seed(seed); return torch.where(torch.rand(x.shape,generator=g,device=x.device)<(x-f)/(o-f),o,f)
@torch.no_grad()
def go(tag,base,lora,ask):
    b=snapshot_download(base,allow_patterns=["*.json","*.safetensors","*.txt"]); l=snapshot_download(lora,allow_patterns=["adapter_*"]); tok=AutoTokenizer.from_pretrained(b,padding_side="left"); m=AutoModelForCausalLM.from_pretrained(b,dtype=torch.float32).eval().to(DEV)
    L=load_file(l+"/adapter_model.safetensors"); c=json.load(open(l+"/adapter_config.json")); s=c["lora_alpha"]/(c["r"]**(.5 if c.get("use_rslora") else 1)); mods=dict(m.named_modules()); D={}
    for k in L:
        if "lora_A" in k: n=k.split(".lora_A")[0].removeprefix("base_model.model."); D[n]=(L[k.replace("lora_A","lora_B")].float().to(DEV)*s,L[k].float().to(DEV))
    W={n:mods[n].weight.data.to(torch.bfloat16).cpu() for n in D}; bf=torch.bfloat16
    def put(f):
        for n,(B,A) in D.items(): w=W[n].to(DEV).float(); mods[n].weight.data.copy_(f(n,w,B@A))
    kept=[]
    def near(n,w,d): r=(w+d).to(bf).float(); rel.append((d.norm()/w.norm()).item()); kept.append((((r-w)*d).sum()/(d*d).sum()).item()); return r
    fired=[]; rel=[]
    def rule(n,w,d,q):
        r=(w+d).to(bf).float(); bad=(((r-w)*d).sum()/(d*d).sum()).item()<.98; fired.append(bad); return rnd(w+d,bf,zlib.crc32(n.encode())^q) if bad else r
    P=[tok.apply_chat_template(q,tokenize=False,add_generation_prompt=True) for q in ask()]; P.sort(key=len); X=[tok(P[i:i+BB],return_tensors="pt",padding=True,add_special_tokens=False).to(DEV) for i in range(0,N,BB)]; ref={}
    def gen(): return [m.generate(**x,max_new_tokens=NEW,do_sample=False,temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id) for x in X]
    def lp(o,x):
        a=torch.cat([x.attention_mask,torch.ones_like(o[:,x.input_ids.shape[1]:])],1); p=(a.cumsum(1)-1).clamp(min=0); return m(input_ids=o,attention_mask=a,position_ids=p,logits_to_keep=o.shape[1]-x.input_ids.shape[1]+1).logits[:,:-1]
    arms={"exact":lambda n,w,d:w+d,"exact again":lambda n,w,d:w+d,"base, no LoRA":lambda n,w,d:w,"nearest bf16":near,**{f"random bf16, seed {q}":(lambda n,w,d,q=q:rnd(w+d,bf,zlib.crc32(n.encode())^q)) for q in range(3)},**{f"rule 2%, seed {q}":(lambda n,w,d,q=q:rule(n,w,d,q)) for q in range(3)}}
    for a,f in arms.items():
        put(f); t0=time.time(); O=gen() if (not ref or GENALL) else ref['o']
        if not ref: ref["o"]=O; ref["l"]=[lp(o,x).log_softmax(-1).cpu() for o,x in zip(O,X)]
        kl=t=same=first=0
        for o,r,x,e in zip(O,ref["o"],X,ref["l"]):
            k=x.input_ids.shape[1]; q=lp(r,x)
            for i in range(len(r)):
                y=r[i,k:]; n=int((y!=tok.eos_token_id).sum())+1; n=min(n,len(y)); E=e[i,:n].to(DEV); kl+=(E.exp()*(E-q[i,:n].log_softmax(-1))).sum(-1).clamp(min=0).sum().item(); t+=n
                same+=tok.decode(o[i,k:],skip_special_tokens=True)==tok.decode(y,skip_special_tokens=True)
        print(f"BEHAVE {tag} | {a} | KL to exact {kl/t:.3e} | same greedy answer {same}/{N} | tokens {t}"+(f" | LoRA kept mean {sum(kept)/len(kept):.2f} worst {min(kept):.2f}" +f", LoRA / weight {100*sum(rel)/len(rel):.3f}%" if a.startswith("near") else f" | random in {sum(fired)} of {len(fired)} layers" if a.startswith("rule") else "")+f" | {time.time()-t0:.0f} s",flush=True); fired.clear()
    del m; torch.cuda.empty_cache()
Q="Qwen/Qwen2.5-1.5B-Instruct"
Z={"SQL GRPO 1.5B":(Q,"bimal2004/sql-grpo-1.5b",sql),"GSM8K GRPO 1.5B":(Q,"usama10/grpo-tax-qwen-1.5b",gsm),"GSM8K DPO 1.5B":(Q,"usama10/grpo-tax-qwen-1.5b-dpo",gsm),"Orca DPO 0.5B":("Qwen/Qwen2.5-0.5B-Instruct","Aeroalrza/qwen25-05b-orca-dpo-pilot",orca),
   "Python SFT 0.5B":("Qwen/Qwen2.5-0.5B-Instruct","mavrii-dev/qwen2.5-0.5b-instruct-python-lora",code),"Alpaca SFT 0.6B":("Qwen/Qwen3-0.6B","Threatthriver/qwen3-0.6b-alpaca-lora",alp),"MBPP SFT 1.5B":(Q,"tokhey/qwen2.5-1.5b-mbpp-reasoning-sft",code)}
T00=time.time(); assert DEV=='cuda' or os.environ.get('CPU_OK'),'no GPU'; print('CARD',torch.__version__,torch.version.hip,torch.cuda.get_device_name(0) if DEV=='cuda' else 'cpu',flush=True)
for z in [(k,*Z[k]) for k in (os.environ.get("BWHICH") or ",".join(Z)).split(",")]:
    if time.time()-T00>60*float(os.environ.get('BMAX_MIN','62')): print('NOT RUN',z[0],'time',flush=True); continue
    t1=time.time()
    try: go(*z)
    except Exception as e: import traceback; traceback.print_exc(); print("BEHAVE ERR",z[0],repr(e)[:300])
print("BEHAVE DONE",round((time.time()-T00)/60,1),"min",flush=True)
