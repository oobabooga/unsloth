"""Which torch.topk calls does this GPU build get wrong? Values and index range against the CPU."""
import json, torch
g = torch.Generator().manual_seed(0); d = "cuda" if torch.cuda.is_available() else "cpu"; R = {}
def keys(n, r):
    x = torch.randn(r, n, generator=g).masked_fill(torch.arange(n) >= (torch.arange(r) % n + 1).unsqueeze(-1), float("-inf")); b = (x + 0.0).view(torch.int32); b = torch.where(b < 0, b ^ 0x7FFFFFFF, b)
    return (b.long() << 32) | torch.arange(n - 1, -1, -1)
K = {"score_keys": keys, "counts_0_65536": lambda n, r: torch.randint(0, 65536, (r, n), generator=g), "counts_mostly_zero": lambda n, r: torch.randint(0, 65536, (r, n), generator=g) * (torch.rand(r, n, generator=g) < .05),
     "small_signed": lambda n, r: torch.randint(-1000, 1000, (r, n), generator=g), "positive_wide": lambda n, r: torch.randint(0, 2 ** 62, (r, n), generator=g), "negative_wide": lambda n, r: -torch.randint(1, 2 ** 62, (r, n), generator=g)}
for name, f in K.items():
    for dt in (torch.int64, torch.int32, torch.float32):
        if dt == torch.int32 and ("wide" in name or name == "score_keys"): continue
        for srt in (True, False):
            q = dict(calls=0, wrong_values=0, out_of_range=0, index_value_mismatch=0, first=None)
            for n in (2, 3, 5, 8, 17, 64, 191, 256, 2048, 9000):
                for r in (1, 7, 64):
                    x = f(n, r).to(dt)
                    for k in {1, 2, min(15, n), min(512, n)}:
                        v, i = x.to(d).topk(k, dim=-1, sorted=srt); v, i = v.cpu(), i.cpu(); w = x.topk(k, dim=-1).values; q["calls"] += 1
                        oor = bool((i < 0).any() or (i >= n).any()); bad = not torch.equal(v.sort(-1, descending=True).values, w); mis = oor or not torch.equal(x.gather(-1, i.clamp(0, n - 1)), v)
                        q["out_of_range"] += oor; q["wrong_values"] += bad; q["index_value_mismatch"] += mis
                        if (oor or bad or mis) and not q["first"]: q["first"] = dict(n=n, rows=r, k=k)
            R[f"{name} {str(dt)[6:]} sorted={srt}"] = q
print("INT64 " + json.dumps(R), flush=True)
