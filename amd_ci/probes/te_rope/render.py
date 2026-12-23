"""One Studio process (Auto plan, image models as on main): each caption with the text features of main / fix / ref."""
import json, os, sys, time
be_dir, out = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, be_dir); os.chdir(be_dir)
import torch
STEPS, LIMIT = int(os.environ.get("STEPS", 20)), float(os.environ.get("RENDER_BUDGET_S", 5400))
def inject(embeds, feats, grid):
    """Text sits right-aligned before the grid's image tokens; everything else stays Studio's own."""
    n, end = feats.shape[0], embeds.shape[1] - grid
    new = embeds.clone(); old = new[0, end - n:end]
    assert bool((new[0, :end - n] == 0).all()) and bool((old != 0).any()), "caption length differs"
    diff = float((old.float().cpu() - feats).norm() / feats.norm()); new[0, end - n:end] = feats.to(new.device, new.dtype)
    return new, diff
def main():
    P = json.load(open(H + "/prompts_json.json")); F = torch.load(out + "/te_features.pt")
    from core.inference.diffusion import get_diffusion_backend
    be = get_diffusion_backend(); t = time.time(); be.load_pipeline(os.environ.get("IDEO_REPO", "ideogram-ai/ideogram-4-fp8"), hf_token=os.environ.get("HF_TOKEN")); pipe = be._state.pipe; st = be.status()
    tab = lambda m: sorted({str(b.dtype) for n, b in m.named_buffers() if n.endswith("inv_freq")})
    rec = {"load_s": time.time() - t, "status": {k: st.get(k) for k in ("offload_policy", "transformer_quant", "speed_mode", "attention_backend", "text_encoder_quant")}, "tables": {k: tab(getattr(pipe, k)) for k in ("transformer", "unconditional_transformer", "text_encoder")}, "images": {}}
    print("LOADED", json.dumps(rec), flush=True)
    # the image models must be main's (rounded table); the encoder is the fixed one
    assert rec["tables"]["transformer"] == rec["tables"]["unconditional_transformer"] == ["torch.bfloat16"] and rec["tables"]["text_encoder"] == ["torch.float32"], rec["tables"]
    cur = {}; enc, prep = pipe.encode_prompt, pipe.prepare_latents
    def encode(*a, **k):
        r = enc(*a, **k)
        if cur.get("f") is None: return r
        e, cur["old_vs_new"] = inject(r[0], cur["f"], 64 * 64); cur["n"] += 1
        return (e, *r[1:])
    def latents(*a, **k):
        r = prep(*a, **k); cur["noise"] = float(r.double().abs().sum()); return r
    pipe.encode_prompt, pipe.prepare_latents = encode, latents; os.makedirs(out + "/png", exist_ok=True)
    def shot(arm, i, prompt, seed, feats):
        cur.clear(); cur.update(f=feats, n=0); t = time.time()
        img = be.generate(prompt=prompt, width=1024, height=1024, steps=STEPS, guidance=7.0, seed=seed, batch_size=1)["images"][0]
        assert cur["n"] == (feats is not None), "features were not used"
        r = {"s": round(time.time() - t, 1), "noise": cur.get("noise"), "old_vs_new": cur.get("old_vs_new")}; print(arm, i, r, flush=True)
        if i >= 0: img.save(f"{out}/png/{arm}_{i:02d}.png"); rec["images"][f"{arm}_{i}"] = r; json.dump(rec, open(out + "/render.json", "w"), indent=1)
    T = time.time(); global STEPS
    if os.environ.get("FIT_S"):   # steps that let 8 captions x 3 arms + 1 fit: from the time of 2 and 6 steps
        g = lambda n: (time.time(), be.generate(prompt="a plain grey wall", width=1024, height=1024, steps=n, guidance=7.0, seed=7, batch_size=1), time.time()); g(2); a, b = g(2), g(6)
        per = ((b[2] - b[0]) - (a[2] - a[0])) / 4; STEPS = max(8, min(20, int((float(os.environ["FIT_S"]) / 26 - (a[2] - a[0]) + 2 * per) / per))); print("FIT", round(per, 1), "s/step ->", STEPS, "steps", flush=True)
    else:
      for w in range(2): shot("warm", -1, "a plain grey wall", 7 + w, None)   # Auto compiles from the third picture on
    for i, p in enumerate(P[:int(os.environ.get("N", 8))]):
        if time.time() - T > LIMIT: print("BUDGET", i); break
        for arm in ("main", "fix", "ref"): shot(arm, i, p, 1000 + i, F[arm][i])
        if i < int(os.environ.get('NATIVE_N', 2)): shot("fix_native", i, p, 1000 + i, None)   # Studio's own encode with the branch: must equal "fix"
        assert len({rec["images"][f"{a}_{i}"]["noise"] for a in ("main", "fix", "ref")}) == 1, "noise differs"
    print("RENDER DONE", flush=True)
if __name__ == "__main__": main()
