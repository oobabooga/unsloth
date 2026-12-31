# ix.py DIR : one prompt above the indexer's budget; at every indexer the picks of the compiled graph, of the same code uncompiled, and of the uncompiled code with weights and inputs in float32, all from the same inputs
import copy, json, os, sys; import unsloth, unsloth_zoo; from unsloth import FastModel as F; import torch
import unsloth_zoo.temporary_patches.qwen4_exp as q4
d = sys.argv[1]; LONG = int(os.environ.get("LONG", 3000)); was = q4._topk_compiled_indexer; rows = []
def grid(ix, width): z = torch.zeros(*ix.shape[:2], width + 1, dtype = torch.bool, device = ix.device); z.scatter_(2, ix.long().clamp(min = -1) + 1, True); return z[..., 1:]
off = lambda a, b: round(100 * float((a & ~b).sum()) / max(1, float(a.sum())), 4)
def patched(module, reference):
    real = was(module, reference)
    def run(self, hs, pe, mask, cache = None, **kw):
        out = real(self, hs, pe, mask, cache = cache, **kw)
        if hs.shape[1] > 1:
            W = hs.shape[1]; plain = reference(self, hs, pe, mask, cache = None, **kw); f = copy.deepcopy(self).float()
            exact = reference(f, hs.float(), tuple(p.float() for p in pe), mask, cache = None, **kw); c, p, e = (grid(x, W) for x in (out, plain, exact))
            rows.append(dict(layer = self.layer_idx, compiled = real is not reference, dtype = str(hs.dtype)[6:], picks = int(p.sum()), queries_that_differ = round(100 * float((c != p).any(-1).float().mean()), 2), compiled_vs_plain = off(c, p), compiled_vs_float32 = off(c, e), plain_vs_float32 = off(p, e))); print("IX", json.dumps(rows[-1]), flush = True)
        return out
    return run
q4._topk_compiled_indexer = patched
m, tok = F.from_pretrained(d, max_seq_length = LONG + 64, load_in_4bit = True, dtype = torch.bfloat16); F.for_inference(m)
for seed in (1, 2):
    ids = torch.randint(10, 30000, (2, LONG), generator = torch.Generator().manual_seed(seed)).cuda()
    with torch.no_grad(): m.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 2, min_new_tokens = 2, do_sample = False)
mean = lambda k: round(sum(r[k] for r in rows) / max(1, len(rows)), 4)
print("SUM", json.dumps(dict(indexers = len(rows), all_compiled = all(r["compiled"] for r in rows), stats = dict(q4.QWEN4_QSA_INDEXER_COMPILE_STATS), percent_of_picks_that_differ = {k: mean(k) for k in ("compiled_vs_plain", "compiled_vs_float32", "plain_vs_float32")}, torch = torch.__version__, card = torch.cuda.get_device_name())), flush = True); print("DONE", flush = True); os._exit(0)
