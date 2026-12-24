import json, sys, os, torch, unsloth, topkfix
v = topkfix.apply(); import unsloth.models.deepseek_v41.indexer_score as S
dev = "cuda" if torch.cuda.is_available() else "cpu"; g = torch.Generator().manual_seed(0); R = dict(variant=v, n=0, topk_bad=[], select_bad=[])
def rec(k, x):
    if len(R[k]) < 6: R[k].append(x); print("BAD", k, x, flush=True)
for b in (1, 4):
    for s in (1, 7, 64, 191):
        for n in (1, 2, 3, 5, 8, 17, 64, 191):
            lens = (torch.arange(1, s + 1) * n // s).clamp(1, n).unsqueeze(-1); x = torch.randn(b, s, n, generator=g)
            x = x.masked_fill(torch.arange(n) >= lens, float("-inf")); y, l = x.to(dev), lens.to(dev)
            for k in {1, 2, 3}:
                if k > n: continue
                w = S.lowest_index_topk(x, k, lens); q = S.lowest_index_topk(y, k, l).cpu(); R["n"] += 1
                if int(q.min()) < 0 or int(q.max()) >= n: rec("topk_bad", dict(b=b, s=s, n=n, k=k, out_of_range=[int(q.min()), int(q.max())])); continue
                if not torch.equal(torch.where(w < lens, w, -1), torch.where(q < lens, q, -1)): rec("topk_bad", dict(b=b, s=s, n=n, k=k, differs=int((w != q).sum())))
            print("AT", b, s, n, flush=True)
            w = S.select_candidate_blocks(x, lens, 2, 2); q = S.select_candidate_blocks(y, l, 2, 2).cpu()
            if not torch.equal(w, q): rec("select_bad", dict(b=b, s=s, n=n, differs=int((w != q).sum())))
print("DIAG", json.dumps(R), flush=True)
