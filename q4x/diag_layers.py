"""Q4X: localise Unsloth's GPU forward divergence on qwen4_moe (16-bit), per decoder layer and sublayer.

usage: diag_layers.py ref MODEL_DIR OUT.pt          stock transformers, GPU bf16 + CPU fp32 captures (no unsloth import)
       diag_layers.py arm NAME MODEL_DIR REF.pt OUT.json [train]   Unsloth FastModel 16-bit on GPU, same captures, compared
Captures: every decoder layer output and the outputs of self_attn / linear_attn / mlp / ple / hyper-connection modules,
for two inputs (the 13-token prompt and a 300-token row)."""
import json, os, re, sys
import torch

torch.set_num_threads(8)
mode = sys.argv[1]
PROMPT = "The quick brown fox jumps over the lazy dog. Seven bright stars"
SUB = re.compile(r"language_model\.layers\.(\d+)(\.(self_attn|linear_attn|mlp|ple|attn_hyper_connection|mlp_hyper_connection|mlp\.experts|mlp\.shared_expert|mlp\.gate|ple\.ple_embedding|ple\.conv1d|ple\.key_proj|ple\.value_proj|ple\.norm_key|ple\.norm_query|ple\.norm_conv))?$")


def inputs(tok):
    a = tok(PROMPT, return_tensors="pt").input_ids
    g = torch.Generator().manual_seed(0)
    b = torch.randint(100, 20000, (1, 300), generator=g)
    return {"short": a, "long": b}


def capture(model, ids, device):
    out, hooks = {}, []
    for name, mod in model.named_modules():
        n = name.replace("base_model.model.", "").replace("model.model.", "model.")
        if n.endswith("language_model.embed_tokens") or n.endswith("language_model.norm"):
            m = None
            key = "embed" if n.endswith("embed_tokens") else "final_norm"

            def hook(mod, a, o, key=key):
                t = o[0] if isinstance(o, (tuple, list)) else o
                if torch.is_tensor(t):
                    out[key] = t.detach().float().cpu()
            hooks.append(mod.register_forward_hook(hook))
            continue
        m = SUB.search(n)
        if m and "mtp" not in n and "visual" not in n:
            key = f"L{m.group(1)}" + (f".{m.group(3)}" if m.group(3) else "")

            def hook(mod, a, o, key=key):
                t = o[0] if isinstance(o, (tuple, list)) else o
                if torch.is_tensor(t):
                    out[key] = t.detach().float().cpu()
            hooks.append(mod.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        lg = model(input_ids=ids.to(device)).logits
    out["logits"] = lg.detach().float().cpu()
    for h in hooks:
        h.remove()
    return out


def rel(a, b):
    if a.shape != b.shape:
        return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    return round(float((a - b).norm() / (b.norm() + 1e-12)), 5)


if mode == "ref":
    model_dir, out = sys.argv[2], sys.argv[3]
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer-compat"))
    X = inputs(tok)
    R = {"ids": X}
    m = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32)
    R["cpu32"] = {k: capture(m, v, "cpu") for k, v in X.items()}
    R["buffers"] = {n: (b.detach().cpu().clone(), str(b.dtype)) for n, b in m.named_buffers() if ".ple." in n or "ngram" in n}
    R["ple_params"] = {n: p.detach().float().cpu().clone() for n, p in m.named_parameters() if ".ple." in n and "shard" not in n}
    del m
    m = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16).cuda()
    R["gpu16"] = {k: capture(m, v, "cuda") for k, v in X.items()}
    torch.save(R, out)
    print("REF saved", {k: list(v.keys())[:6] for k, v in R["gpu16"].items()})
else:
    name, model_dir, ref_path, out = sys.argv[2:6]
    R = torch.load(ref_path)
    import unsloth  # noqa: F401
    from unsloth import FastModel
    m, tok = FastModel.from_pretrained(model_dir, load_in_4bit=False, load_in_16bit=True, max_seq_length=1024)
    res = {"name": name, "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}
    ub = {n.split("language_model.", 1)[-1]: b for n, b in m.named_buffers()}
    bres = {}
    for n, (b, dt) in R["buffers"].items():
        key = n.split("language_model.", 1)[-1]
        u = ub.get(key)
        bres[key] = "missing" if u is None else {"ref_dtype": dt, "unsloth_dtype": str(u.dtype), "equal": bool(torch.equal(u.detach().cpu().to(b.dtype), b)),
                                              "ref": b.flatten()[:4].tolist(), "unsloth": u.detach().cpu().flatten()[:4].tolist()}
    res["buffers"] = bres
    up = {n.split("language_model.", 1)[-1]: p for n, p in m.named_parameters()}
    pres = {}
    for n, p in R["ple_params"].items():
        key = n.split("language_model.", 1)[-1]
        u = up.get(key)
        if u is None:
            u = next((q for k2, q in up.items() if k2.endswith(key) or key.endswith(k2)), None)
        pres[key] = "missing" if u is None else rel(u.detach().float().cpu(), p)
    res["ple_params"] = pres
    print(name, "BUFFERS", json.dumps(bres)[:1500])
    print(name, "PLE_PARAMS", json.dumps(pres)[:1500])
    for k, ids in R["ids"].items():
        cap = capture(m, ids, "cuda")
        rows = {}
        for key in sorted(set(R["cpu32"][k]) | set(cap), key=lambda s: (s != "logits", s)):
            if key in cap and key in R["cpu32"][k]:
                rows[key] = {"vs_cpu32": rel(cap[key], R["cpu32"][k][key]), "gpu16_vs_cpu32": rel(R["gpu16"][k][key], R["cpu32"][k][key])}
            else:
                rows[key] = "missing in " + ("unsloth" if key not in cap else "ref")
        res[k] = rows
    try:
        from unsloth_zoo.temporary_patches import gdn_causal_conv1d as _gcc
        res["_conv_stats"] = {k: v for k, v in dict(_gcc.GDN_CAUSAL_CONV1D_STATS).items()}
        print(name, "CONV_STATS fallback", res["_conv_stats"], "disabled", _gcc._disabled())
    except Exception as e:
        print(name, "CONV_STATS fallback unavailable", e)
    json.dump(res, open(out, "w"), indent=1)
    for k in R["ids"]:
        print(name, k, "logits", res[k].get("logits"))
        for key, v in res[k].items():
            if isinstance(v, dict) and isinstance(v["vs_cpu32"], float) and v["vs_cpu32"] > max(0.05, 3 * (v["gpu16_vs_cpu32"] if isinstance(v["gpu16_vs_cpu32"], float) else 0)):
                print("   DIVERGES", key, v)
                break
