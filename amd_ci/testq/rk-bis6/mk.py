# mk.py HEAD.st.xz OUT : a published checkpoint cut to a few layers, written with random weights: same tensor names, dtypes, packing and quantization config. mk.py HEAD.xz:QUANT OUT makes the GGUF (gguf_fam.py)
import json, lzma, os, pickle, re, sys, time, torch
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok = True); t0 = time.time()
if ".st.xz" not in src:
    path, q = src.split(":"); d = pickle.loads(lzma.open(path).read())[q]; tmp = out + "/" + os.path.basename(path)[:-3] + "_one.xz"; open(tmp, "wb").write(lzma.compress(pickle.dumps(d), preset = 0)); sys.argv = ["gguf_fam.py", tmp, out + "/m.gguf"]; exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_fam.py")).read(), "gguf_fam", "exec"), {"__name__": "x"}); os.remove(tmp); sys.exit()
import numpy as np, tokenizers, transformers; from safetensors.torch import save_file
d = pickle.loads(lzma.open(src).read()); c, T, real = d["config"], d["tensors"], d["real"]; t = c.get("text_config", c); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
if "ngram_vocab_size_base" in t: t["ngram_vocab_size_base"] = 9973   # the n-gram table small
t["max_position_embeddings"] = min(4096, t.get("max_position_embeddings", 4096)); json.dump(c, open(out + "/config.json", "w"), indent = 1)
D = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64, "I32": torch.int32, "BOOL": torch.bool}
shapes, ints = {}, {}
if "ngram_vocab_size_base" in t:
    cfg = transformers.AutoConfig.from_pretrained(out); q_ = cfg.__dict__.pop("quantization_config", None); cls = getattr(transformers, c["architectures"][0])
    with torch.device("meta"): shapes = {n: tuple(p.shape) for n, p in cls(cfg).state_dict().items() if "ngram" in n}
    whole = next(v for n, v in shapes.items() if n.endswith("ngram_embedding.weight")); parts = sum("ngram_embedding.shard_" in n for n, *_ in T); assert whole[0] % parts == 0, (whole, parts); shapes.update({n: (whole[0] // parts, whole[1]) for n, *_ in T if "ngram_embedding.shard_" in n})
    tc = cfg.text_config; small = dict(hidden_size = 256, num_experts = 8, moe_intermediate_size = 64, head_dim = 32, num_attention_heads = 8, hc_lowrank = 32, ple_embed_dim = 256, linear_num_key_heads = 4, linear_num_value_heads = 8, linear_key_head_dim = 32, linear_value_head_dim = 32)
    [setattr(tc, a, b) for a, b in small.items() if hasattr(tc, a)]; vc = getattr(cfg, "vision_config", None); [setattr(vc, a, 256) for a in ("out_hidden_size",) if hasattr(vc, a)]
    try: ints = {n: b.clone() for n, b in cls(cfg).state_dict().items() if not b.is_floating_point()}
    except Exception as e: print("NO INTS", type(e).__name__, str(e)[:200])
mean = {}
for n, b in real.items():
    x = next(x for x in T if x[0] == n)
    if len(b): mean[re.sub(r"\.\d+\.", ".N.", n) + x[1]] = float(torch.frombuffer(bytearray(b), dtype = D[x[1]]).float().mean()) if x[1] != "BOOL" else 0
names = {n for n, *_ in T}; index, shard, k, size, done = {}, {}, 0, 0, 0
def flush():
    global shard, k, size
    if shard: k += 1; f = f"model-{k:05d}.safetensors"; save_file(shard, f"{out}/{f}", metadata = {"format": "pt"}); index.update({x: f for x in shard}); shard, size = {}, 0
for n, dt, s in T:
    kind = re.sub(r"\.\d+\.", ".N.", n) + dt; f = D[dt]; s = list(shapes.get(n, s)); base = re.sub(r"\.(weight|weight_packed)$", "", n)
    if n in ints and list(ints[n].shape) == s: x = ints[n]
    elif n in real: x = torch.frombuffer(bytearray(real[n]), dtype = f).reshape(s).clone()
    elif dt == "F8_E4M3" and n.endswith("weight"):   # FP8 weight beside its scale: standard deviation 0.02 after scaling
        x = (torch.randn(s, device = dev) * 60).to(f).cpu()
    elif re.search(r"scale|absmax", n) and kind in mean and dt not in ("U8", "I8"): x = torch.full(s, mean[kind], dtype = torch.float32).to(f)
    elif dt == "U8" and n.endswith("_scales"): x = torch.randint(122, 127, s, dtype = torch.uint8)   # MXFP4 exponents
    elif dt == "U8" and n.endswith("absmax"): x = torch.randint(116, 140, s, dtype = torch.uint8)   # codes of the block scales: near their mean, as in the published files
    elif dt in ("U8", "I8"): x = torch.randint(0, 256, s, dtype = torch.uint8, device = dev).cpu().to(torch.uint8).view(f)
    elif not f.is_floating_point: x = torch.zeros(s, dtype = f); print("ZEROS", n, s)
    elif len(s) < 2: x = (torch.zeros if "bias" in n else torch.ones)(s, dtype = f)
    elif re.search(r"norm|std|scale", n) and 1 in s: x = torch.ones(s, dtype = f)
    else: x = (torch.randn(s, device = dev, dtype = torch.bfloat16 if dt != "F32" else torch.float32) * 0.02).to(f).cpu()
    if dt == "F8_E4M3" or not n.endswith(("scale",)): pass
    shard[n] = x.contiguous(); b = x.numel() * x.element_size(); size += b; done += b
    if size > 2 * 2**30: flush()
flush(); json.dump(dict(metadata = {}, weight_map = index), open(out + "/model.safetensors.index.json", "w"))
# an FP8 or NVFP4 weight whose scale is not beside it in the published form would give other sizes: say what the weights come to
v = min(32000, t["vocab_size"]); tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, v)}}, unk_token = "<unk>")); tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tk = transformers.PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>", padding_side = "left", model_input_names = ["input_ids", "attention_mask"])
tk.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}x9 {% endif %}"; tk.save_pretrained(out)
print("MADE", os.path.basename(src), len(index), "tensors", round(done / 2**30, 2), "GiB in", round(time.time() - t0), "s", {a[-60:]: round(b, 6) for a, b in list(mean.items())[:3]}, flush = True)
