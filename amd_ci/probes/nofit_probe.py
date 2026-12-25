#!/usr/bin/env python3
"""Probe: requests of an API client that ask for no compaction, with a short and a long earlier thought."""
import argparse, copy, json, os, random, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--ctx", default="8192"); ap.add_argument("--seeds", default="1,2"); ap.add_argument("--cases", default="code,orders,thought,plain,control")
ap.add_argument("--head-env", default=""); ap.add_argument("--base-env", default=""); ap.add_argument("--child", default=""); ap.add_argument("--extra", default=""); ap.add_argument("--second-arm", default=""); ap.add_argument("--chat-steps", type=int, default=0); ap.add_argument("--secret", type=int, default=1); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); rows = []; logs = []; pin = pin_llama_cpp(); todo = [(m.split("@")[0], x, arm, (m.split("@") + ["", ""])[2]) for x in a.ctx.split(",") for m in a.models.split(",") if "@" not in m or m.split("@")[1] == x for arm in ([a.state] + (["part2"] if a.state == "head" and a.second_arm and a.second_arm in m else []))]; todo.sort(key=lambda x: bool(x[3])); weight = [x[3].count(":") or 15 for x in todo]; second = []
    full = (a.seeds, a.extra)
    for i, (m, a.ctx, arm, only) in enumerate(todo):
        a.seeds, a.extra = ("", only.replace("+", ",")) if only else full
        home = a.out.resolve().parent / f"keephome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        env.update(x.split("=", 1) for x in (a.head_env if a.state == "head" else a.base_env).split(",") if x); env.update(P_ARM=arm, P_ORDER="0" if arm == "part2" else "1")
        f = a.out.resolve().parent / f"keep_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) * weight[i] / sum(weight[i:])
        cmd = [sys.executable, __file__, "--child", "1", "--out", str(f), "--models", m, "--limit-min", str(left)] + [x for k in ("state", "checkout", "ctx", "seeds", "cases", "extra", "chat_steps", "secret") for x in ("--" + k.replace("_", "-"), str(getattr(a, k)))]
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:500] for x in p.stdout.splitlines() if x.startswith(("LOADED", "SAMPLING", "TREE", "BUDGET", "ROW", "ERR")))[-60000:], flush=True)
        if p.returncode: print(p.stdout[-3000:])
        logs.append(f"{m} {a.ctx} {arm} rc {p.returncode}"); (second if arm == "part2" else rows).extend(json.loads(f.read_text()) if f.exists() else [])
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows, rows_part2=second), indent=1)); sys.exit(0)
if os.environ.get("P_ARM") == "part2":  # the same checkout with the other rule's files
    import shutil
    other = a.checkout.resolve().parent / "checkout_keep"
    if not other.exists():
        shutil.copytree(a.checkout, other, ignore=shutil.ignore_patterns(".git", "node_modules", "dist"), symlinks=True)
        for f in (HERE / "keep_tree").rglob("*.src"): shutil.copy(f, other / f.relative_to(HERE / "keep_tree").with_suffix(""))
    a.checkout = other
a.ctx = int(a.ctx); B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); parts = int((re.findall(r"-00001-of-(\d+)", file) or [1])[0]); [hf_hub_download(repo, file.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(2, parts + 1)]; rows = []; b = R.get_llama_cpp_backend(); print("TREE", L_.__file__, flush=True)
from core.inference.chat_templates import resolve_effective_chat_template_override as own
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1, chat_template_override=own(model_identifier=repo, user_override=None))); assert ok
KEEP = bool(b.preserve_thinking_default) if b.supports_preserve_thinking else None
print("LOADED", repo, b._effective_context_length, "default", KEEP, flush=True)
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: True; C = TestClient(app)
rng = random.Random(3); W = "sum order lamp chair price check again line total carpet shelf minus plus then so keep table clock number wait".split()
TOOL = {"type": "function", "function": {"name": "lookup", "description": "Look up a word.", "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}}}
for size, words in (("short thought", 600), ("long thought", 4200)):
    t = " ".join(rng.choice(W) for _ in range(words)); H = [{"role": "user", "content": "Pick a colour."}, {"role": "assistant", "content": "Blue.", "reasoning_content": t}, {"role": "user", "content": "Say only that colour again."}]
    chat = dict(model=repo, messages=H, max_tokens=700, temperature=0.0, enable_thinking=True)
    resp = dict(model=repo, stream=True, max_output_tokens=700, temperature=0.0, tools=[{"type": "function", **TOOL["function"]}], input=[H[0], {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": t}]}, {"role": "assistant", "content": "Blue."}, H[2]], chat_template_kwargs={"enable_thinking": True})
    for name, route, body in (("chat", "chat/completions", chat), ("chat stream", "chat/completions", {**chat, "stream": True, "stream_options": {"include_usage": True}}), ("own tools", "chat/completions", {**chat, "tools": [TOOL]}), ("own tools stream", "chat/completions", {**chat, "tools": [TOOL], "stream": True, "stream_options": {"include_usage": True}}), ("studio tools stream", "chat/completions", {**chat, "enable_tools": True, "enabled_tools": ["python"], "permission_mode": "off", "stream": True, "stream_options": {"include_usage": True}}), ("responses stream", "responses", resp)):
        r = C.post("/v1/" + route, json=body); x = r.text; pt = [int(v) for v in re.findall(r'"(?:prompt|input)_tokens":\s*(\d+)', x)]
        rows.append(dict(model=repo, ctx=a.ctx, case=name, seed=size, status=r.status_code, prompt=max(pt or [0]), refused=int(r.status_code != 200 or "context_length_exceeded" in x or '"response.failed"' in x or '"error":' in x.replace('"error": null', "").replace('"error":null', "")), blue=int("blue" in x.lower()), text=x[-400:]))
        print("ROW", rows[-1]["case"], size, rows[-1]["status"], rows[-1]["prompt"], "refused", rows[-1]["refused"], x[-200:].replace("\n", " ") if rows[-1]["refused"] else "", flush=True)
a.out.write_text(json.dumps(rows)); b.unload_model(); os._exit(0)
