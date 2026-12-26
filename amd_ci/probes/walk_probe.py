#!/usr/bin/env python3
"""Probe: every prompt Studio's tool loop makes in a small window, rendered with many families' own templates. A scripted model, no weights but one tiny GGUF. Observes only."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
KEEP = ["tokenizer*", "special_tokens_map.json", "config.json", "added_tokens.json", "tekken.json", "tiktoken.model", "*.py", "vocab.json", "merges.txt"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--open-diff", default=""); ap.add_argument("--only", default=""); ap.add_argument("--scenes", default="sites,ownsys,temp,chat,chatsys,cont,contspace"); ap.add_argument("--open-scenes", default=""); ap.add_argument("--wide-scenes", default="fits")
    a = ap.parse_args(); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); out = a.out.resolve(); d = out.parent / f"walk_{a.state}"; d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf"))
    from huggingface_hub import hf_hub_download, snapshot_download
    gguf = hf_hub_download("unsloth/SmolLM2-135M-Instruct-GGUF", "SmolLM2-135M-Instruct-Q4_K_M.gguf"); fams = d / "templates"
    for name, x in json.loads((HERE / "walk_templates.json").read_text(encoding="utf-8")).items():
        if a.only and name not in a.only.split(","): continue
        t = fams / name; t.mkdir(parents=True, exist_ok=True); (t / "T.jinja").write_text(x["template"], encoding="utf-8")
        if x.get("repo"):
            try: snapshot_download(x["repo"], allow_patterns=KEEP, ignore_patterns=["*.safetensors", "*.gguf", "modeling*", "*/*"], local_dir=t)
            except Exception as e: print(name, "tokenizer download", type(e).__name__, str(e)[:100], flush=True)
    arms = [(a.state, a.checkout.resolve(), a.scenes)]
    if a.open_diff and a.state == "head":
        tree = d / "tree"; shutil.copytree(a.checkout.resolve(), tree, symlinks=True, ignore=shutil.ignore_patterns("node_modules", ".git", "*.gguf"))
        subprocess.run(["git", "init", "-q"], cwd=tree, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / a.open_diff)], cwd=tree, check=True)
        arms.append(("open", tree, a.scenes + ("," + a.open_scenes if a.open_scenes else "")))
    rows, rc = [], 0
    for arm, tree, scenes in arms:
        for ctx, sc in (("4096", scenes), ("8192", a.wide_scenes)):
            f = d / f"{arm}_{ctx}.jsonl"; env = dict(os.environ, STUDIO_BACKEND=str(tree / "studio" / "backend"), UNSLOTH_STUDIO_HOME=str(d / f"home_{arm}"), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", TOKENIZERS_PARALLELISM="false"); Path(env["UNSLOTH_STUDIO_HOME"]).mkdir(exist_ok=True)
            p = subprocess.run([sys.executable, str(HERE / "template_walk.py"), "--templates", str(fams), "--gguf", gguf, "--arm", arm, "--ctx", ctx, "--scenes", sc, "--out", str(f)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            rc = rc or p.returncode; keep = [l for l in p.stdout.splitlines() if l.startswith(("ROW", "TREE", "Traceback")) or "LOAD" in l or " tokenizer " in l]
            print(f"=== {arm} {ctx} rc {p.returncode}\n" + "\n".join(x[:400] for x in keep) + ("" if p.returncode == 0 else p.stdout[-3000:]), flush=True)
            rows += [dict(json.loads(l), ctx=int(ctx)) for l in open(f)] if f.exists() else []
    shutil.rmtree(d / "tree", ignore_errors=True); shutil.rmtree(fams, ignore_errors=True)
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "rows": rows}, ensure_ascii=False), encoding="utf-8"); return 0


if __name__ == "__main__": sys.exit(main())
