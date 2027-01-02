"""toks.py MODELS: the real tokenizers of the small models, public repos at a fixed revision."""
import json, shutil, sys
from pathlib import Path
T5 = ("google-t5/t5-small", "main", ""); X = ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b"); W = ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b", "tokenizer")
SRC = {"sdxl": {"tokenizer": (*X, "tokenizer"), "tokenizer_2": (*X, "tokenizer_2")}, "flux.1": {"tokenizer": (*X, "tokenizer"), "tokenizer_2": T5}, "chroma": {"tokenizer": T5}, "wan2.1-t2v-1.3b": {"tokenizer": W}, "wan2.1-t2v-14b": {"tokenizer": W}, "lumina-2": {"tokenizer": ("Alpha-VLLM/Lumina-Image-2.0", "53504abd8178b30685b6c4c7a4cd181ff78b73e9", "tokenizer")}, "qwen-image": {"tokenizer": ("Qwen/Qwen-Image", "75e0b4be04f60ec59a75f475837eced720f823b6", "tokenizer")}, "moss-image": {"tokenizer": ("OpenMOSS-Team/MOSS-Image-SFT", "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9", "tokenizer")}, "z-image": {"tokenizer": ("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6", "tokenizer")}}
KEEP = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "spiece.model", "tokenizer.model", "added_tokens.json", "chat_template.jinja")
def main():
    from huggingface_hub import snapshot_download
    for fam, parts in SRC.items():
        for part, (repo, rev, sub) in parts.items():
            d = Path(snapshot_download(repo, revision=rev, allow_patterns=[f"{sub}/{k}" if sub else k for k in KEEP])); o = Path(sys.argv[1]) / fam / part; o.mkdir(parents=True, exist_ok=True); n = [shutil.copyfile(d / sub / k, o / k) for k in KEEP if (d / sub / k).exists()]
            if repo.startswith("google-t5"): c = json.loads((o / "tokenizer_config.json").read_text()); c["model_max_length"] = 512; c["tokenizer_class"] = "T5TokenizerFast"; (o / "tokenizer_config.json").write_text(json.dumps(c))
            print("TOKENIZER", fam, part, len(n), flush=True); assert n
if __name__ == "__main__": main()
