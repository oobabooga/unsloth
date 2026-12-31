import argparse, json, logging, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout")
p.add_argument("--out", type=Path)
args = p.parse_args()
sys.path.insert(0, args.checkout)
import torch
from unsloth_zoo import tokenizer_utils as tu
import stop_fixture as f
from unsloth_zoo.dataset_utils import sft_prepare_dataset
from types import SimpleNamespace

def prepare(model, tok, rows):
    ds = f.Dataset.from_list(rows)
    tu.fix_untrained_tokens(model, tok, ds)
    return sft_prepare_dataset(SimpleNamespace(_unsloth_model_ref=model), ds, tok,
        SimpleNamespace(max_length=256,dataset_num_proc=1),False,None,'train')

tok = f.tokenizer.__wrapped__()
ids = tok(f.TEXT, return_tensors="pt")["input_ids"].cuda()
obs = {"hip":torch.version.hip, "device":str(ids.device), "cases":{}}
logs = []
class Capture(logging.Handler):
    def emit(self, record):
        logs.append(record.getMessage())
tu.logger.addHandler(Capture())
for tied in (True, False):
    advice = [f.END] if tied else {"lm_head": [f.END]}
    for trained in (False, True):
        kw = {"trainable_token_indices":advice} if trained else {}
        model = f._lora(f._model(tied), **kw).cuda()
        logs.clear()
        before = [x.detach().clone() for x in model.parameters()]
        prepare(model, tok, [{"input_ids":ids[0].tolist()}])
        same = all(torch.equal(v, x) for v,x in zip(before, model.parameters()))
        train = [v for v in model.parameters() if v.requires_grad]
        opt = torch.optim.AdamW(train, lr=0.03)
        metrics = []
        for i in range(60):
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(train, float("inf"))
            if i in (0,1,2,58,59):
                metrics.append([loss.item(), gn.item()])
            opt.step()
            opt.zero_grad()
        prob = model(input_ids=ids).logits.softmax(-1)[0,-2,f.END].item()
        obs["cases"][str((tied,trained))] = dict(same=same,trained=trained,prob=prob,metrics=metrics,
            advice=str(advice),warnings=[m for m in logs if "trainable_token_indices" in m])
obs["bias"] = {}
for offset in (-15, 15):
    m = f._model(tied=False)
    m.embed_out = m.lm_head
    del m.lm_head
    m.get_output_embeddings = lambda: m.embed_out
    bias = torch.zeros(f.VOCAB)
    bias[f.END] = offset
    m.embed_out.bias = torch.nn.Parameter(bias)
    m = f._lora(m).cuda()
    logs.clear()
    prepare(m, tok, [{"input_ids":ids[0].tolist()}])
    obs["bias"][str(offset)] = [msg for msg in logs if "trainable_token_indices" in msg]
m = f._lora(f._model(False), trainable_token_indices={"embed_tokens":[3],"lm_head":[42]}).cuda()
logs.clear()
prepare(m, tok, [{"input_ids":ids[0].tolist()}])
obs["kept"] = [msg for msg in logs if "trainable_token_indices" in msg]
obs['prepared'] = []
for row, eos, zero in [({'text':'hi yes'},True,False),({'prompt':'hi ','completion':'yes'},True,False),({'text':'hi yes','messages':f.TURNS},False,False),({'input_ids':f.ROW},False,True)]:
    m = f._model(False)
    if zero:
        with torch.no_grad(): m.lm_head.weight[40:].zero_()
    m = f._lora(m).cuda()
    tok.eos_token = '<|im_end|>' if eos else 'w0'
    logs.clear()
    out = prepare(m,tok,[row])
    obs['prepared'].append([out[0]['input_ids'][-1],sum('trainable_token_indices' in msg for msg in logs)])
obs["masked"] = []
for fields in [{"assistant_masks":[0,1,1,0,0]}, {"seq_lengths":[3,2]}, {"labels":[-100,4,41,-100,-100],"assistant_masks":[0,1,0,0,0]}]:
    logs.clear()
    prepare(m,tok,[dict(input_ids=[3,4,41,3,5],**fields)])
    obs["masked"].append(sum('trainable_token_indices' in msg for msg in logs))
logs.clear()
prepare(m,tok,[dict(input_ids=f.ROW,labels=[-100]*6+[42,4,41])])
obs["answer"] = [msg for msg in logs if "trainable_token_indices" in msg]
obs["frozen"] = []
for tied in (True,False):
    m = f._lora(f._model(tied), trainable_token_indices=[41,42] if tied else {"lm_head":[41,42]}).cuda()
    delta = m.get_output_embeddings().token_adapter.trainable_tokens_delta["default"]
    delta.requires_grad_(False)
    for change in (None,1,0):
        if change is not None: delta[change,0] += 2-change
        logs.clear()
        prepare(m,tok,[dict(input_ids=[3,4,41])])
        obs["frozen"].append([msg for msg in logs if "trainable_token_indices" in msg])
args.out.write_text(json.dumps(obs),encoding="utf-8")
