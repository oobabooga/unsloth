"""G565a reload: fresh process, from_pretrained(adapter_dir) alone, logits vs the trained model's saved reference."""
import json, os, sys, time, traceback
os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
api, ad, ref_path, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
load = sys.argv[5] if len(sys.argv) > 5 else "4bit"
R = {"api": api, "adapter": ad}
try:
    import torch
    from unsloth import FastModel, FastLanguageModel, FastVisionModel
    API = {"fm": FastModel, "flm": FastLanguageModel, "fvm": FastVisionModel}[api]
    t = time.time()
    kw = dict(max_seq_length=1024, load_in_4bit=load == "4bit")
    if load == "16bit": kw["load_in_16bit"] = True
    model, tok = API.from_pretrained(ad, **kw)
    R["load_s"] = round(time.time() - t, 1); R["model_class"] = type(model).__name__
    R["is_peft"] = hasattr(model, "peft_config")
    API.for_inference(model)
    ref = torch.load(ref_path)
    inp = {k: v.cuda() for k, v in ref["inputs"].items()}
    with torch.no_grad():
        lg = model(**inp).logits[:, -8:].float().cpu()
    d = (lg - ref["logits"]).abs().max().item()
    R["max_abs_diff"] = d; R["ref_absmax"] = ref["logits"].abs().max().item()
    R["argmax_equal"] = bool((lg.argmax(-1) == ref["logits"].argmax(-1)).all())
    R["status"] = "OK"
except Exception as e:
    R["status"] = "FAIL"; R["error"] = f"{type(e).__name__}: {str(e)[:800]}"; R["tb"] = traceback.format_exc()[-2500:]
print("RELOAD", json.dumps({k: v for k, v in R.items() if k != "tb"}), flush=True)
json.dump(R, open(out, "w"), indent=1)
