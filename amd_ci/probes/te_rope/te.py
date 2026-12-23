"""Ideogram 4 text features on 8 JSON captions: table rounded (main), exact (fix), exact with fp32 compute (ref)."""
import json, os, sys, time
be, out = sys.argv[1], sys.argv[2]
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [be, H]; os.chdir(be)
import torch
from common32 import fp32_compute
REPO = os.environ.get("IDEO_REPO", "ideogram-ai/ideogram-4-fp8")
def features(DP, tok, te, prompts, dev):
    dp = DP.__new__(DP); dp.tokenizer = tok; dp.text_encoder = te; r = []
    for p in prompts:
        with torch.no_grad():
            pe, pos, seg, ind = DP.encode_prompt(dp, p, 1, 1, 2048, torch.device(dev))
        n = int((ind[0] != 0).sum()) - 1
        r.append(pe[0, 2048 - n:2048].float().cpu())
    return r
def rel(a, b): return float((a - b).norm() / b.norm())
def run(te, tok, DP, prompts, dev):
    """The fix branch is installed: its loader must leave the table exact; "main" is the same encoder with the table rounded as main does."""
    lm = te.language_model; rot = lm.rotary_emb; fresh = type(rot)(lm.config)
    rec = {"loaded_dtype": {n: str(b.dtype) for n, b in te.named_buffers() if n.endswith("inv_freq")}, "attn": lm.config._attn_implementation}
    assert rot.inv_freq.dtype == torch.float32 and torch.equal(fresh.inv_freq.cpu(), rot.inv_freq.cpu()), rec
    F = {"fix": features(DP, tok, te, prompts, dev), "fix_again": features(DP, tok, te, prompts, dev)}
    keep = {n: b for n, b in rot._buffers.items()}
    rot._buffers.update({n: b.to(torch.bfloat16) for n, b in keep.items()})
    F["main"] = features(DP, tok, te, prompts, dev)
    rot._buffers.update(keep)
    fp32_compute(te, lm.layers)
    F["ref"] = features(DP, tok, te, prompts, dev)
    rec["rows"] = []
    for i in range(len(prompts)):
        r = F["ref"][i]; L = r.shape[1] // 13 if r.shape[1] % 13 == 0 else None
        row = {"i": i, "tokens": r.shape[0], "aa": rel(F["fix_again"][i], F["fix"][i]), "main": rel(F["main"][i], r), "fix": rel(F["fix"][i], r), "main_vs_fix": rel(F["main"][i], F["fix"][i])}
        # error per token (norm over features), quarter by quarter of the caption: rope error grows with the position
        e = lambda a: ((a - r).norm(dim=1) / r.norm(dim=1)).chunk(4)
        row["main_q"] = [round(float(x.mean()), 4) for x in e(F["main"][i])]; row["fix_q"] = [round(float(x.mean()), 4) for x in e(F["fix"][i])]
        rec["rows"].append(row); print("ROW", json.dumps(row), flush=True)
    for k in ("aa", "main", "fix", "main_vs_fix"): rec["mean_" + k] = sum(r[k] for r in rec["rows"]) / len(rec["rows"])
    return rec, F
if __name__ == "__main__":
    from core.inference import diffusion_ideogram4 as ide
    from core.inference.diffusion_krea2 import load_krea2_tokenizer
    from diffusers.pipelines.ideogram4.pipeline_ideogram4 import Ideogram4Pipeline as DP
    ide._patch_create_causal_mask(); t = time.time(); tk = os.environ.get("HF_TOKEN")
    te = ide.load_ideogram4_text_encoder(REPO, torch.bfloat16, hf_token=tk).eval().to("cuda"); print("loaded", round(time.time() - t), "s", flush=True)
    tok = load_krea2_tokenizer(REPO, hf_token=tk)
    rec, F = run(te, tok, DP, json.load(open(H + "/prompts_json.json")), "cuda")
    json.dump(rec, open(out + "/te.json", "w"), indent=1); torch.save(F, out + "/te_features.pt")
    print("TE", json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
