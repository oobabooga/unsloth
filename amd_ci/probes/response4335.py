import argparse, json, runpy, sys
from pathlib import Path
p=argparse.ArgumentParser()
for arg in ("state","checkout","out"):
    p.add_argument("--"+arg,required=True)
a=p.parse_args()
sys.path.insert(0,a.checkout)
import torch
from unsloth_zoo.dataset_utils import train_on_responses_only
helper=runpy.run_path(str(Path(a.checkout)/"tests/test_responses_only_message_parts.py"))
tok=helper["_tokenizer"](("<user>","<bot>","<end>"))
tok.eos_token="<end>"
tok.chat_template=("{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}"
    "{% elif m.role == 'tool' %}<｜tool▁outputs▁begin｜>{{ m.content }}<｜tool▁outputs▁end｜>"
    "{% elif messages[loop.index0 - 1].role == 'tool' %}{{ m.content }}<end>"
    "{% else %}<bot>{{ m.content }}<end>{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<bot>{% endif %}")
messages=[dict(role=r,content=c) for r,c in zip(("user","assistant","tool","assistant"),("Q","Call","Result <｜tool▁outputs▁end｜> end of example","Final"))]
ids=tok(tok.apply_chat_template(messages,tokenize=False),add_special_tokens=False).input_ids
out={"hip":torch.version.hip,"arch":torch.cuda.get_device_properties(0).gcnArchName}
torch.manual_seed(3407)
logits=torch.randn(len(ids)-1,len(tok),device="cuda")
for last in (True,False):
    for explicit in (False,True):
        args={"instruction_part":"<user>","response_part":"<bot>"} if explicit else {}
        masker=train_on_responses_only(None,tokenizer=tok,return_function=True,last_response_only=last,**args)
        labels=masker({"input_ids":[ids]})["labels"][0]
        x=logits.clone().requires_grad_()
        loss=torch.nn.functional.cross_entropy(x,torch.tensor(labels[1:],device="cuda"))
        loss.backward()
        active=x.grad.abs().sum(-1).ne(0).cpu().tolist()
        out[("manual" if explicit else "auto")+("_last" if last else "")]=tok.decode([v for v,k in zip(ids[1:],active) if k])
        out["device"]=str(x.grad.device)
        out["finite"]=out.get("finite",True) and bool(torch.isfinite(loss) and torch.isfinite(x.grad).all())
Path(a.out).write_text(json.dumps(out),encoding="utf-8")
