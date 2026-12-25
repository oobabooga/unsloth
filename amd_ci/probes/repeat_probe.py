#!/usr/bin/env python3
"""Probe: ONE answer at recorded prompts where a call was repeated: the notice as today, the earlier result given again, and that with a short sentence. No tool runs."""
import argparse, copy, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--base-models", default=""); ap.add_argument("--head-models", default=""); ap.add_argument("--models", default=""); ap.add_argument("--seeds", type=int, default=12); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--limit-min", type=float, default=95); ap.add_argument("--child", default=""); ap.add_argument("--tree", default="main"); ap.add_argument("--bodies", default=""); ap.add_argument("--isolate", type=int, default=0)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    import shutil
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); pin = pin_llama_cpp(); out = a.out.resolve().parent; rows, logs, bodies = [], [], {}
    models = [m for m in (a.models or getattr(a, a.state + "_models")).split(",") if m]
    for i, m in enumerate(models):
        for tree, where in (("main", a.checkout.resolve()),):
            home = out / f"repeathome_{a.state}_{i}_{tree}"; home.mkdir(parents=True, exist_ok=True); f = out / f"repeat_{a.state}_{i}_{tree}.json"
            env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
            left = (a.limit_min - (time.time() - T0) / 60) / (len(models) - i)
            p = subprocess.run([sys.executable, __file__, "--child", "1", "--state", a.state, "--checkout", str(where), "--out", str(f), "--models", m, "--seeds", str(a.seeds), "--ctx", str(a.ctx), "--limit-min", str(left), "--tree", tree, "--isolate", str(a.isolate), "--bodies", str(out / f"repeat_{a.state}_{i}_before.json")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            print("\n".join(x[:700] for x in p.stdout.splitlines() if x.startswith(("LOADED", "TREE", "BUDGET", "ROW", "ERR", "BODY", "SAMPLING")))[-60000:], flush=True)
            if p.returncode: print(p.stdout[-3000:])
            logs.append(f"{m} {tree} rc {p.returncode}"); d = json.loads(f.read_text()) if f.exists() else {}; rows += d.get("rows", []); bodies[f"{m} {tree}"] = d.get("bodies", {})
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows, bodies=bodies), indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend(); print("TREE", L_.__file__)
def page_sampling(repo):
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(repo)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), flush=True); assert ok
REAL = f"http://127.0.0.1:{b._port}"
from core.inference.chat_template_helpers import turns_the_template_takes
TEMPLATE = getattr(b, "_chat_template_override", None) or getattr(b, "_chat_template", None)
STATES = json.loads((HERE / "repeat_states.json").read_text()); NAMES = ("web_search", "python", "terminal", "edit_file"); OWN = [t for t in T_.ALL_TOOLS if t["function"]["name"] in NAMES]
SAME = "(This is the same call as before. The result is unchanged.)"
def norm(name, args):
    try: args = json.loads(args) if isinstance(args, str) else args
    except ValueError: pass
    return name, json.dumps({k: v.strip() if isinstance(v, str) else v for k, v in args.items() if v not in ("", None, 0)}, sort_keys=True).lower() if isinstance(args, dict) else str(args)
def forms(s):
    m, c, r = s["messages"], s["call"], s["result"]; again = [{"role": "assistant", "content": "", "tool_calls": [{**c, "id": "repeated1"}]}]
    if m and m[-1]["role"] == "assistant" and not m[-1].get("tool_calls"): again[0]["content"] = m[-1].get("content") or ""; m = m[:-1]
    return {"i today": [*s["messages"], {"role": "user", "content": s["note"]}], "ii result again": [*m, *again, {**r, "tool_call_id": "repeated1"}], "iii result again + sentence": [*m, *again, {**r, "tool_call_id": "repeated1", "content": f"{r['content']}\n\n{SAME}"}]}
rows = []; C = httpx.Client(timeout=900, headers=getattr(b, "_auth_headers", None) or {})
for seed in range(1, a.seeds + 1):
    for s in STATES:
        if s["group"] != "asked" and seed > a.seeds // 2: continue
        for form, messages in forms(s).items():
            if time.time() - T0 > a.limit_min * 60: print("BUDGET at seed", seed); break
            req = dict(messages=turns_the_template_takes(messages, TEMPLATE), tools=s["tools"] or OWN, stream=False, seed=seed, max_tokens=500, chat_template_kwargs=dict(enable_thinking=False), **SAMPLE)
            r = C.post(REAL + "/v1/chat/completions", json=req); d = r.json()
            if r.status_code != 200: print("ERR", s["id"], form, r.status_code, str(d)[:300]); rows.append(dict(model=repo, state=s["id"], form=form, seed=seed, what="error", error=str(d)[:200])); continue
            m = d["choices"][0]["message"]; calls = [(x["function"]["name"], x["function"]["arguments"]) for x in m.get("tool_calls") or []]; text = m.get("content") or ""; old = norm(s["call"]["function"]["name"], s["call"]["function"]["arguments"])
            made = {norm(c["function"]["name"], c["function"]["arguments"]) for x in s["messages"] for c in x.get("tool_calls") or []}
            what = "same call" if any(norm(*x) == old for x in calls) else "an earlier call" if any(norm(*x) in made for x in calls) else "other call" if calls else "cut" if d["choices"][0].get("finish_reason") == "length" else "text" if text.strip() else "empty"
            good = what == "text" if s.get("next") == "TEXT" else what == "other call" and bool(re.search(s["next"], str(calls[0]))) if s.get("next") else what == "text" and s["gold"] in text.lower() if s.get("gold") else what in ("other call", "text")
            rows.append(dict(model=repo, state=s["id"], group=s["group"], form=form, seed=seed, what=what, good=good, calls=[(n, x[:160]) for n, x in calls], written=(d.get("usage") or {}).get("completion_tokens"), prompt=(d.get("usage") or {}).get("prompt_tokens"), text=text[:500])); print("ROW", json.dumps(rows[-1])[:420], flush=True)
    a.out.write_text(json.dumps(dict(rows=rows)))
b.unload_model(); os._exit(0)
