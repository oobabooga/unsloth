#!/usr/bin/env python3
"""Probe: does Studio's own code carry on a half-written call in every model family's format? Base has no such code and only says so. Observes only."""
import argparse, glob, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
MODELS = """gemma-4-E2B-it-GGUF:gemma-4-E2B-it-Q4_K_M.gguf gemma-4-12b-it-GGUF:gemma-4-12b-it-Q4_K_M.gguf Llama-3.1-8B-Instruct-GGUF:Llama-3.1-8B-Instruct-Q4_K_M.gguf Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q4_K_M.gguf gpt-oss-20b-GGUF:gpt-oss-20b-Q4_K_M.gguf
GLM-4.7-Flash-GGUF:GLM-4.7-Flash-UD-IQ1_S.gguf Devstral-Small-2-24B-Instruct-2512-GGUF:Devstral-Small-2-24B-Instruct-2512-UD-IQ1_S.gguf NVIDIA-Nemotron-3-Nano-4B-GGUF:NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf DeepSeek-R1-0528-Qwen3-8B-GGUF:DeepSeek-R1-0528-Qwen3-8B-UD-IQ1_S.gguf Qwen3-Coder-30B-A3B-Instruct-GGUF:Qwen3-Coder-30B-A3B-Instruct-UD-IQ1_S.gguf
Inkling-2-Mini-GGUF:Inkling-2-Mini-UD-IQ1_S.gguf Qwen2.5-Coder-7B-Instruct-GGUF:Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf Qwen3.5-0.8B-GGUF:Qwen3.5-0.8B-Q4_K_M.gguf Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf Ministral-3-3B-Instruct-2512-GGUF:Ministral-3-3B-Instruct-2512-Q4_K_M.gguf granite-4.0-h-1b-GGUF:granite-4.0-h-1b-Q4_K_M.gguf""".split()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
    if a.state == "base": a.out.write_text(json.dumps({"state": "base", "rc": 0, "runs": [{"model": "main has no such code", "case": "-", "parses": False}]})); return 0
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
    from compact_model_eval import pin_llama_cpp
    root = pin_llama_cpp(); server = sorted(glob.glob(os.path.join(root, "**", "llama-server"), recursive=True))[0]
    d = a.out.resolve().parent / "formats2"; d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), UNSLOTH_STUDIO_HOME=str(d / "home")); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(d))) / "hf")); log = a.out.resolve().with_suffix(".log.txt")
    with open(log, "w") as f: rc = subprocess.run([sys.executable, str(HERE / "formats_real.py"), "--server", server, "--models", ",".join("unsloth/" + m for m in MODELS), "--ngl", "99", "--out", str(d / "formats.jsonl")], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=d).returncode
    print(log.read_text(errors="replace")[-15000:])
    rows = [json.loads(l) for l in open(d / "formats.jsonl")] if (d / "formats.jsonl").exists() else []
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "runs": rows}, ensure_ascii=False), encoding="utf-8"); return 0
if __name__ == "__main__": sys.exit(main())
