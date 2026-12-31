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
        tu.fix_untrained_tokens(model, tok, [{"input_ids":ids[0].tolist()}])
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
    tu.fix_untrained_tokens(m, tok, [{"input_ids":ids[0].tolist()}])
    obs["bias"][str(offset)] = [msg for msg in logs if "trainable_token_indices" in msg]
m = f._lora(f._model(False), trainable_token_indices={"embed_tokens":[3],"lm_head":[42]}).cuda()
logs.clear()
tu.fix_untrained_tokens(m, tok, [{"input_ids":ids[0].tolist()}])
obs["kept"] = [msg for msg in logs if "trainable_token_indices" in msg]
args.out.write_text(json.dumps(obs),encoding="utf-8")
