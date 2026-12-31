# infer.py ARCH DTYPE TAG DIR : 16 tokens of context, then 200 given tokens one by one with the cache (Unsloth's fast generation); the numbers before the softmax against float32
import os, sys, json, torch; a, dt, tag, d = sys.argv[1:5]; import unsloth; from unsloth import FastLanguageModel as F
m, _ = F.from_pretrained(f"{d}/{a}", max_seq_length = 2048, load_in_4bit = False, dtype = getattr(torch, dt)); F.for_inference(m); g = torch.Generator().manual_seed(5); x = torch.randint(4, 32000, (2, 216), generator = g).cuda(); out = []
with torch.inference_mode():
    o = m(input_ids = x[:, :16], use_cache = True); out.append(o.logits[:, -1:].float().cpu())
    for i in range(16, 216):
        pos = torch.full((2, 1), i, device = "cuda"); o = m(input_ids = x[:, i:i + 1], past_key_values = o.past_key_values, use_cache = True, position_ids = pos, attention_mask = torch.ones(2, i + 1, dtype = torch.long, device = "cuda")); out.append(o.logits[:, -1:].float().cpu())
t = torch.cat(out, 1).double(); r = f"{d}/{a}_logits.pt"
if tag == "ref": torch.save(t, r)
else: w = torch.load(r); t, w = t - t.mean(-1, keepdim = True), w - w.mean(-1, keepdim = True); print("INFER", json.dumps(dict(arch = a, tag = tag, distance_pct = round(100 * float((t - w).norm() / w.norm()), 3), along_pct = round(100 * (float((t * w).sum() / (w * w).sum()) - 1), 3), same_top1 = round(float((t.argmax(-1) == w.argmax(-1)).double().mean()), 4))), flush = True)
os._exit(0)
