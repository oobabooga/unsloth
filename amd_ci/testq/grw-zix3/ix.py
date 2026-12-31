# ix.py DIR : prompt above the indexer's budget and new tokens; at every indexer and step the picks for the last token (all tokens of the prompt in the first step) of: the graph generate runs, with its cache; the same code uncompiled over the whole history without a cache; that in float32. The latter two get the same inputs as the first
import collections, copy, json, os, sys; import unsloth, unsloth_zoo; from unsloth import FastModel as F; import torch
import unsloth_zoo.temporary_patches.qwen4_exp as q4
d = sys.argv[1]; LONG, NEW = int(os.environ.get("LONG", 3000)), int(os.environ.get("NEW", 40)); was = q4._topk_compiled_indexer; rows = []; H = {}; EC = {}; STATE = []; F32 = {}; CALLS = collections.Counter()
def grid(ix, width): z = torch.zeros(*ix.shape[:2], width + 1, dtype = torch.bool, device = ix.device); z.scatter_(2, ix.long().clamp(min = -1) + 1, True); return z[..., 1:]
off = lambda a, b: round(100 * float((a & ~b).sum()) / max(1, float(a.sum())), 4)
def patched(module, reference):
    real = was(module, reference)
    def run(self, hs, pe, mask, cache = None, **kw):
        out = real(self, hs, pe, mask, cache = cache, **kw); n = hs.shape[1]; i = self.layer_idx
        now = (hs.detach().clone(), pe[0].expand(hs.shape[0], -1, -1).clone(), pe[1].expand(hs.shape[0], -1, -1).clone()); H[i] = now if n > 1 else tuple(torch.cat(p, 1) for p in zip(H[i], now)); h, c, s = H[i]
        CALLS["compiled" if real is not reference else "plain", "prompt" if n > 1 else "token"] += 1
        if i not in F32: F32[i] = copy.deepcopy(self).float()
        full = torch.arange(h.shape[1] + 1, device = mask.device, dtype = mask.dtype).expand(h.shape[0], -1).contiguous()   # no padding: counts of the tokens so far
        plain, again = (reference(self, h, (c, s), full, cache = None)[:, -n:] for _ in range(2)); exact = reference(F32[i], h.float(), (c.float(), s.float()), full, cache = None)[:, -n:]
        from transformers.cache_utils import DynamicCache
        fresh = lambda: DynamicCache(config = getattr(m.config, "text_config", m.config))
        if n > 1: EC[i] = fresh()
        cached = reference(self, hs, pe, full, cache = EC[i], **kw)[:, -n:]   # uncompiled, with a cache of its own
        k_, f_ = fresh(), fresh(); reference(self, h, (c, s), full, cache = k_); reference(F32[i], h.float(), (c.float(), s.float()), full, cache = f_)
        g_, e_, p_, x_ = (z.layers[i].compressed_states["indexer"].float() for z in (cache, EC[i], k_, f_)); done = h.shape[1] // 4; err = lambda u: (u[:, :done] - x_[:, :done]).norm(dim = -1) / x_[:, :done].norm(dim = -1).clamp_min(1e-6)
        W = int(max(x.max() for x in (out, plain, exact, cached))) + 1; g, p, p2, e, ec = (grid(x[:, -n:], W) for x in (out, plain, again, exact, cached)); w = err(g_)
        rows.append(dict(layer = i, tokens = h.shape[1], step = "prompt" if n > 1 else "token", picks = int(p.sum()) // (p.shape[0] * n), graph_plain = off(g, p), graph_f32 = off(g, e), plain_f32 = off(p, e), cached_plain = off(ec, p), graph_cached = off(g, ec), plain_twice = off(p, p2), cache = type(cache).__name__ + "/" + type(cache.layers[i]).__name__, key_error = dict(graph = round(float(w.max()), 4), cached = round(float(err(e_).max()), 4), plain = round(float(err(p_).max()), 4)), bad_groups = [(r_, q_) for r_, q_ in (w > 0.03).nonzero().tolist()][:6], groups = done))
        return out
    return run
q4._topk_compiled_indexer = patched
m, tok = F.from_pretrained(d, max_seq_length = LONG + NEW + 64, load_in_4bit = True, dtype = torch.bfloat16); F.for_inference(m)
ids = torch.randint(10, 30000, (2, LONG), generator = torch.Generator().manual_seed(1)).cuda()
for r in range(2):
    with torch.no_grad(): o = m.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = NEW, min_new_tokens = NEW, do_sample = False)
    print("TOKENS", r, o[:, LONG:].tolist(), flush = True)
for step in ("prompt", "token"):
    R = [r for r in rows if r["step"] == step]
    if not R: print("IX", step, "never seen here"); continue
    q = lambda k: (round(sum(r[k] for r in R) / len(R), 4), max(r[k] for r in R)); key = lambda k: max(r["key_error"][k] for r in R)
    print("IX", step, json.dumps(dict(calls = len(R), picks_per_token = R[0]["picks"], cache = sorted({r["cache"] for r in R}), percent_different_mean_and_worst = {k: q(k) for k in ("graph_plain", "graph_f32", "plain_f32", "cached_plain", "graph_cached", "plain_twice")}, worst_key_error_to_float32 = {k: key(k) for k in ("graph", "cached", "plain")}, calls_with_bad_keys = sum(bool(r["bad_groups"]) for r in R))), flush = True)
for r in sorted(rows, key = lambda r: -r["graph_plain"])[:5] + [r for r in rows if r["bad_groups"]][:8] + [r for r in rows if r["layer"] == rows[0]["layer"]][1:12]: print("WORST", json.dumps(r))
print("SUM", {" ".join(k): v for k, v in CALLS.items()}, dict(q4.QWEN4_QSA_INDEXER_COMPILE_STATS), torch.__version__, torch.cuda.get_device_name(), flush = True); print("DONE", flush = True); os._exit(0)
