"""First layers of a large model with their real weights: downloads only the files that hold them. argv: OUT REPO LAYERS FOLDER"""
import json, os, re, shutil, sys
from huggingface_hub import hf_hub_download as get, HfApi
from safetensors import safe_open
from safetensors.torch import save_file
out, repo, n, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; os.makedirs(dst, exist_ok = True)
files = HfApi().list_repo_files(repo); drop = [x for x in os.environ.get("DROP", "").split(",") if x]; keep = lambda k: not any(re.search(x, k) for x in drop) and (not (m := re.search(r"\.layers\.(\d+)\.", k)) or int(m[1]) < n)
try: where = json.load(open(get(repo, "model.safetensors.index.json")))["weight_map"]
except Exception:
    with safe_open(get(repo, "model.safetensors"), "pt") as f: where = {k: "model.safetensors" for k in f.keys()}
where = {k: v for k, v in where.items() if keep(k)}; idx, size = {}, 0
for i, s in enumerate(sorted(set(where.values()))):
    p = get(repo, s); t = {}
    with safe_open(p, "pt") as f: t = {k: f.get_tensor(k) for k, v in where.items() if v == s}
    name = f"model-{i + 1:05d}-of-{len(set(where.values())):05d}.safetensors"; save_file(t, f"{dst}/{name}", metadata = {"format": "pt"}); idx.update({k: name for k in t}); size += sum(v.nbytes for v in t.values()); os.path.realpath(p) != p and os.path.getsize(p) > 2**30 and os.remove(os.path.realpath(p))
json.dump({"metadata": {"total_size": size}, "weight_map": idx}, open(f"{dst}/model.safetensors.index.json", "w"))
for f in sorted(files, key = lambda f: f.startswith("tokenizer-compat/")):   # Qwen4 keeps its plain tokenizer in a folder: it wins, no remote code
    n_ = f.removeprefix("tokenizer-compat/")
    if "/" not in n_ and re.search(r"^(tokenizer|vocab|merges|special|chat|generation|added)", n_): shutil.copy(get(repo, f), f"{dst}/{n_}")
c = json.load(open(get(repo, "config.json"))); t = c.get("text_config") or c; t["num_hidden_layers"] = n
for k in ("layer_types", "max_window_layers"):
    if isinstance(t.get(k), list): t[k] = t[k][:n]
if "ple_layer_ids" in t: t.update(ple_layer_ids = [], mtp_num_hidden_layers = 0); t.pop("mtp", None)   # Qwen4 without its n-gram table (46 GB) and draft layer
for f in ("preprocessor_config.json", "video_preprocessor_config.json"):   # the image side with transformers' own classes, never the repository's code
    if f in files: j = json.load(open(get(repo, f))); j.pop("auto_map", None); j.pop("processor_class", None); json.dump(j, open(f"{dst}/{f}", "w"))
json.dump(c, open(f"{dst}/config.json", "w"), indent = 1); json.dump({"ok": True, "gb": round(size / 2**30, 2), "tensors": len(idx)}, open(out, "w")); print("TRUNC", repo, n, "layers", round(size / 2**30, 2), "GB", len(idx), "tensors", flush = True)
