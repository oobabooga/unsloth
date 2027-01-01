"""bars_probe.py --model REPO:FILE --arm NAME --out F: Studio's real route and tools; commands that draw progress bars, and controls without one."""
import argparse, functools, glob, json, os, random, re, socket, sys, tempfile, threading, time
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--think", type=int, default=0); ap.add_argument("--limit-min", type=float, default=60); a = ap.parse_args(); START = time.time()
py_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))
for r_ in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), py_home, os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
    if r_ and glob.glob(os.path.join(r_, "llama.cpp", "**", "llama-server*"), recursive=True): os.environ.setdefault("UNSLOTH_LLAMA_CPP_PATH", os.path.join(r_, "llama.cpp")); break
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="barshome_"); shim = tempfile.mkdtemp(prefix="shim_")
for n in ("python", "python3"): open(f"{shim}/{n}", "w").write(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'); os.chmod(f"{shim}/{n}", 0o755)
os.environ["PATH"] = f"{shim}:{os.environ['PATH']}"; sys.path.insert(1, os.environ["STUDIO_BACKEND"])
import httpx, uvicorn
from core.inference import tools as T_
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
from utils.inference import load_inference_config
import routes.inference as R
assert hasattr(R, "_TOOL_WHOLE_TASK_TIP") == (a.arm == "head")
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
assert os.path.realpath(T_.__file__).startswith(os.path.realpath(os.environ["STUDIO_BACKEND"])); print("TREE", a.arm, T_.__file__, "repair", hasattr(T_, "_without_redraws"), flush=True); pass
repo, file = a.model.split(":"); path = hf_hub_download(repo, file); [hf_hub_download(repo, file.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(2, int((re.search(r"-00001-of-(\d{5})", file) or [0, 1])[1]) + 1)]; b = R.get_llama_cpp_backend(); c = load_inference_config(repo); SAMPLE = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, SAMPLE, flush=True); assert ok
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import orders_tasks as O
def free_port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False
port = free_port(); threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="error"), daemon=True).start(); time.sleep(3); out = open(a.out, "a")
def chat(name, q, files, want, seed):
    tid = f"bars-{a.arm}-{name}-{seed}"; folder = os.path.realpath(tempfile.mkdtemp(prefix="myproject_")); [(os.makedirs(os.path.dirname(os.path.join(folder, n)), exist_ok=True), open(os.path.join(folder, n), "w").write(t)) for n, t in files.items()]; st = os.stat(folder); pid = f"p-{a.arm}-{name}-{seed}"
    studio_db.upsert_chat_project({"id": pid, "name": "My project", "instructions": "", "archived": False, "createdAt": 1, "updatedAt": 1}, working_folder=(folder, (st.st_dev, st.st_ino))); assert T_.session_runs_in_user_folder(f"project-{pid}"), "not a project folder"
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "projectId": pid, "createdAt": 1}); studio_db.upsert_chat_message({"id": f"{tid}-u0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": q}], "createdAt": 2})
    body = dict(model=repo, stream=True, messages=([{"role": "system", "content": f"<agents_md>\n{rules_text(pid)}\n</agents_md>"}] if rules_text(pid) else []) + [{"role": "user", "content": q}], thread_id=tid, session_id=f"project-{pid}", user_message_id=f"{tid}-u0", permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=True, context_overflow="truncate_oldest", enable_thinking=bool(a.think), enable_tools=True, enabled_tools=["python", "terminal", "edit_file", "view_image", "update_todos"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=300, seed=seed, max_tokens=a.ctx, stream_options={"include_usage": True}, **SAMPLE)
    t0 = time.time(); calls, said, res, args, usage, err, acts = 0, "", [], [], None, "", []
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}, timeout=httpx.Timeout(600, connect=30)) as r:
            for line in r.iter_lines():
                if time.time() - t0 > 2400: err = "over 2400 s"; break
                if not line.startswith("data: {"): continue
                e = json.loads(line[6:]); usage = e.get("usage") or usage
                if e.get("type") == "tool_start": args.append(json.dumps(e.get("arguments"))[:300]); acts.append((e.get("tool_name"), "\n".join(str(v) for v in (e.get("arguments") or {}).values())))
                if e.get("type") == "tool_end": said = ""; calls += 1; res.append(str(e.get("result") or ""))
                for ch in e.get("choices") or []: said += (ch.get("delta") or {}).get("content") or ""
    except Exception as e: err = repr(e)[:200]
    text = re.sub(r"(?s)<think>.*?</think>", "", said); plain = text.replace(",", ""); J = O.judge(folder, name, acts, text); right = J["done"] == 6
    row = dict(model=repo, arm=a.arm, ctx=a.ctx, think=a.think, task=name, seed=seed, right=right, calls=calls, seconds=round(time.time() - t0, 1), usage=usage, err=err, said=text[-1500:], judge=J, tools=[t for t, _ in acts], args=args[:60], results=[x[:300] + " ... " + x[-500:] if len(x) > 800 else x for x in res[:12]], sizes=[len(x) for x in res])
    out.write(json.dumps(row) + "\n"); out.flush(); print("ROW", a.arm, name, seed, "RIGHT" if right else "wrong", f"{calls} calls {row['seconds']} s", row["sizes"][:6], err, flush=True)
def rules_text(pid):
    from core.agents_md import agents_md_text
    return agents_md_text(studio_db.get_chat_project(pid)).strip()
for seed in range(1, a.seeds + 1):
    for name in ("store_rules", "logs_rules", "store", "logs"):
        if time.time() - START > a.limit_min * 60: print("BUDGET", flush=True); break
        try: chat(name, O.ASK, O.files(name), [], seed)
        except Exception as e: print("ERR", name, seed, repr(e)[:300], flush=True)
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
