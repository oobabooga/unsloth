"""Generation with and without the KV cache of one loaded model. python gencache.py --path P --out J [--dtype float32] [--offload N] [--new 128] [--bs 1,4] [--logits 32]"""
import argparse, json, os, sys, time, traceback
ap = argparse.ArgumentParser(); ap.add_argument("--path", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dtype", default=""); ap.add_argument("--offload", type=int, default=0)
ap.add_argument("--new", default="128"); ap.add_argument("--flags", default="0,1"); ap.add_argument("--bs", default="1,4"); ap.add_argument("--logits", type=int, default=32); ap.add_argument("--reps", type=int, default=3); a = ap.parse_args(); NEWS = [int(x) for x in a.new.split(",")]; FL = a.flags.split(",")
import unsloth, torch
from unsloth import FastLanguageModel
from unsloth.models.deepseek_v41 import modeling as M
from unsloth.models.deepseek_v41.decode_cache import DeepseekV41Cache
import topkfix; topkfix.apply()
CU = torch.cuda.is_available(); dev = "cuda" if CU else "cpu"; sync = torch.cuda.synchronize if CU else (lambda: None)
R = dict(vars(a), core=unsloth.__file__, gpu=torch.cuda.get_device_name(0) if CU else "cpu", env={k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}, gen=[])
def dump(): json.dump(R, open(a.out, "w"), indent=1, default=str)
def graphs():
    from torch._dynamo.utils import counters
    return dict(unique_graphs=counters["stats"].get("unique_graphs", 0), calls=counters["stats"].get("calls_captured", 0), breaks=sum(counters["graph_break"].values()))
try:
    kw = {}
    if a.dtype: kw["dtype"] = getattr(torch, a.dtype)
    if a.offload: kw["offload_layers"] = a.offload
    m, t = FastLanguageModel.from_pretrained(a.path, max_seq_length=2048, load_in_4bit=False, **kw)
    m = FastLanguageModel.get_peft_model(m, r=8, lora_alpha=16, use_gradient_checkpointing="unsloth"); torch.manual_seed(0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n: p.normal_(0, .01)
    FastLanguageModel.for_inference(m); b = m.get_base_model(); cnt = [0]
    ex = [p for n, p in b.named_parameters() if n.endswith("gate_up_proj") or ".gate_up_proj." in n and "lora" not in n][0]
    R["experts"] = f"{type(ex).__name__} {ex.dtype}"; R["norm_dtype"] = str(b.dtype); R["swap"] = type(getattr(m, "_unsloth_block_swap", None) or getattr(b, "_unsloth_block_swap", None)).__name__
    print("MODEL", R["core"], R["experts"], R["norm_dtype"], "swap", R["swap"], flush=True)
    b.model.register_forward_pre_hook(lambda mod, ar, k: cnt.__setitem__(0, cnt[0] + (k.get("input_ids") if k.get("input_ids") is not None else ar[0]).shape[1]), with_kwargs=True)
    V = min(100000, b.config.get_text_config().vocab_size - 20); pad = t.pad_token_id if t.pad_token_id is not None else 0
    G = torch.Generator().manual_seed(1); ids = torch.randint(5, V, (4, 160), generator=G); mask = torch.ones_like(ids)
    for r, k in ((1, 37), (3, 5)): ids[r, :k] = pad; mask[r, :k] = 0
    ids, mask = ids.to(dev), mask.to(dev)
    if a.logits:  # the same text: cached logits against the whole prefix; row 0 alone against row 0 in the batch = rounding between two uncached runs
        c = None; n0 = 120; E = {n: [0., 0., 0., 0, 0] for n in ("cache", "batch")}
        with torch.no_grad():
            for k in range(n0, n0 + a.logits):
                o = b(input_ids=ids[:, :k] if c is None else ids[:, k - 1:k], attention_mask=mask[:, :k], past_key_values=c, use_cache=True, logits_to_keep=1); c = M.output_cache(o); assert isinstance(c, DeepseekV41Cache), type(c)
                f = b(input_ids=ids[:, :k], attention_mask=mask[:, :k], use_cache=False, logits_to_keep=1).logits[:, -1].float(); x = o.logits[:, -1].float()
                one = b(input_ids=ids[:1, :k], attention_mask=mask[:1, :k], use_cache=False, logits_to_keep=1).logits[:, -1].float()
                for n, u, v in (("cache", x, f), ("batch", one, f[:1])):
                    e = E[n]; e[0] += float((u - v).pow(2).sum()); e[1] += float(v.pow(2).sum()); e[2] = max(e[2], float((u - v).abs().max())); e[3] += int((u.argmax(-1) != v.argmax(-1)).sum()); e[4] += v.shape[0]
        R["logits"] = {n: dict(rel_rms=(e[0] / e[1]) ** .5, worst=e[2], top_differs=e[3], tokens=e[4]) for n, e in E.items()}; print("LOGITS", json.dumps(R["logits"]), flush=True); dump()
    def once(bs, new, rep, flag, pi, pm):
        os.environ["UNSLOTH_DSV41_KV_CACHE"] = flag; cnt[0] = 0; g0 = graphs(); base = 0
        if CU: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        s = time.perf_counter(); o = m.generate(input_ids=pi, attention_mask=pm, max_new_tokens=new, min_new_tokens=new, do_sample=False, pad_token_id=pad); sync(); s = time.perf_counter() - s
        r = dict(bs=bs, new=new, rep=rep, cache=flag, s=round(s, 3), tokens_per_row=cnt[0], new_graphs=graphs()["unique_graphs"] - g0["unique_graphs"], peak_over_model_gb=round((torch.cuda.max_memory_allocated() - base) / 1e9, 3) if CU else None, peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if CU else None)
        want = 64 + new - 1 if flag == "1" else sum(range(64, 64 + new)); assert cnt[0] == want, (cnt[0], want)
        R["gen"].append(r); print("GEN", json.dumps(r), flush=True); dump(); return o.cpu()
    for bs in [int(x) for x in a.bs.split(",")]:   # rep 0 = first call of this batch size, then every length warm
        pi, pm = (ids[1:2, :64], mask[1:2, :64]) if bs == 1 else (ids[:bs, :64], mask[:bs, :64]); T = {}; new = max(NEWS)
        for rep in range(a.reps):
            for flag in FL if rep % 2 == 0 else FL[::-1]: T.setdefault(flag, []).append(once(bs, new, rep, flag, pi, pm))
        for n in [x for x in NEWS if x != new] if a.reps > 1 else []:
            for rep in (1, 2):
                for flag in FL if rep % 2 == 0 else FL[::-1]: once(bs, n, rep, flag, pi, pm)
        if len(T) == 2:
            A, B = T["0"][0], T["1"][0]; same = (A == B).all(1).tolist(); first = [int((A[i] != B[i]).nonzero()[0]) - 64 if not same[i] else -1 for i in range(bs)]
            R[f"same_bs{bs}"] = dict(rows_equal=sum(same), rows=bs, first_difference=first, off_repeats_equal=all(torch.equal(A, x) for x in T["0"]), on_repeats_equal=all(torch.equal(B, x) for x in T["1"])); print("SAME", bs, json.dumps(R[f"same_bs{bs}"]), flush=True); dump()
    R["graphs"] = graphs(); R["stats"] = {k: v for k, v in M.DSV41_STATS.items() if v}; dump(); print("RESULT", json.dumps(dict(graphs=R["graphs"], stats=R["stats"])), flush=True)
except BaseException:
    R["error"] = traceback.format_exc()[-3500:]; dump(); print(R["error"], flush=True); sys.exit(1)
