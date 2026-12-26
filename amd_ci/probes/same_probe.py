#!/usr/bin/env python3
"""Probe: same_core.py on Studio's own load."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--model", required=True); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--ctx", type=int, default=32768); ap.add_argument("--limit-min", type=float, default=150); ap.add_argument("--drive", type=int, default=0); ap.add_argument("--child", default=""); a = ap.parse_args()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); home = a.out.resolve().parent / f"samehome_{a.state}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin_llama_cpp(), UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    p = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--child", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    print("\n".join(x[:400] for x in p.stdout.splitlines() if x.startswith(("ROW", "ERR", "LOADED", "BUDGET", "SAMPLING")))); print(p.stdout[-3000:] if p.returncode else ""); d = json.loads(a.out.read_text()) if a.out.exists() else dict(rows=[]); d.update(state=a.state, ran=[f"{a.model} rc {p.returncode}"]); a.out.write_text(json.dumps(d, indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
from huggingface_hub import hf_hub_download
from core.inference import tools as T_
from core.inference.llama_cpp import GgufLoadIntent
from core.inference.chat_template_helpers import turns_the_template_takes
from utils.inference import load_inference_config
import routes.inference as R, same_core
repo, file = a.model.split(":"); path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend(); c = load_inference_config(repo); S = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; print("SAMPLING", S)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, b._effective_context_length); assert ok
T = getattr(b, "_chat_template_override", None) or getattr(b, "_chat_template", None); OWN = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("web_search", "python", "terminal", "edit_file")]
half = json.loads((HERE / "same_states.json").read_text()); half = half[0::2] if a.state == "base" else half[1::2]   # both sides run the same code, so each takes half of the states
save = lambda rows: a.out.write_text(json.dumps(dict(rows=rows)))
if a.drive: save(same_core.drive(f"http://127.0.0.1:{b._port}", getattr(b, "_auth_headers", None) or {}, repo, OWN, S, a.drive, save, a.limit_min * 60, fix=lambda m: turns_the_template_takes(m, T), after=("terminal",), first=1 if a.state == "base" else 101)); b.unload_model(); os._exit(0)
save(same_core.run(f"http://127.0.0.1:{b._port}", getattr(b, "_auth_headers", None) or {}, repo, half, OWN, S, a.seeds, save, a.limit_min * 60, lambda m: turns_the_template_takes(m, T))); b.unload_model(); os._exit(0)
