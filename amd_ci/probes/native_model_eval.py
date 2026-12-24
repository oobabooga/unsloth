"""Real MLX or transformers model, real Studio tool loop, one user message, many full windows. Per request: which facts were in the prompt, which reach the answer?
usage: STUDIO_BACKEND=<tree>/studio/backend python mlx_model_eval.py --repo R --arm base|head --out rows.jsonl [--temporary]"""
import argparse, functools, json, os, re, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--kind", default="mlx", choices=("mlx", "hf")); ap.add_argument("--ctx", default="4096,8192"); ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--tasks", default="six_facts,one_fact_after_chat,six_sites"); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=float, default=300); ap.add_argument("--arm", default="base"); ap.add_argument("--temporary", action="store_true"); ap.add_argument("--budget-min", type=float, default=100)
    a = ap.parse_args(); t_start = time.time()
    os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="evalhome_")
    sys.path.insert(0, os.environ["STUDIO_BACKEND"]); sys.path.insert(1, HERE)
    from compact_model_eval import build_tasks, norm
    from p0_evidence_trace import fixture
    from core.inference import tools as T_
    from core.inference.orchestrator import InferenceOrchestrator
    from storage import studio_db
    from utils.models.model_config import ModelConfig
    print("SERVER", a.kind, "TREE", sys.modules["core.inference.orchestrator"].__file__, flush=True)
    tasks, current = build_tasks(fixture), {"pages": {}}

    def download(url, **k):
        body = current["pages"].get(url.rstrip("/"))
        return ("text", url, body) if body else "Failed to fetch URL: HTTP 404"
    T_._download_page = download
    T_._ddgs_text = lambda *x, **k: []  # no live web
    real_exec, ran = T_.execute_tool, []

    @functools.wraps(real_exec)
    def spy_exec(name, arguments, *x, **k):
        res = real_exec(name, arguments, *x, **k)
        ran.append([name, arguments, len(str(res)), k.get("result_budget_tokens")]); return res
    T_.execute_tool = spy_exec
    offered = [T_.WEB_SEARCH_TOOL, T_.SEARCH_CONVERSATION_TOOL]
    everyday = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("web_search", "python", "terminal", "edit_file", "render_html")] + [T_.SEARCH_CONVERSATION_TOOL]
    out = open(a.out, "a", encoding="utf-8")
    config = ModelConfig.from_identifier(a.repo)
    for ctx in map(int, a.ctx.split(",")):
        be = InferenceOrchestrator()
        ok = be.load_model(config, max_seq_length=ctx, load_in_4bit=False)
        info = be.models.get(be.active_model_name) or {}
        print("LOADED", ok, a.repo, "asked", ctx, "window", info.get("context_length"), "is_mlx", info.get("is_mlx"), "counts", info.get("counts_prompts"), "cuts at its window", info.get("truncates_past_window"), flush=True)
        if not ok or bool(info.get("is_mlx")) != (a.kind == "mlx") or info.get("context_length") != ctx:
            raise SystemExit(f"FATAL: not a {a.kind} model at the window asked for")
        seen, real = [], be.generate_chat_response

        def spy(**k):
            seen.append(list(k["messages"])); return real(**k)
        be.generate_chat_response = spy
        for name in a.tasks.split(","):
            pages, q, facts, hist = tasks[name]; current["pages"] = pages
            for seed in map(int, a.seeds.split(",")):
                if time.time() - t_start > a.budget_min * 60: print("BUDGET reached, stopping", flush=True); return
                tid = f"{name}-{ctx}-{seed}"; msgs = [dict(m) for m in hist] + [{"role": "user", "content": q}]
                if not a.temporary:
                    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
                    for i, m in enumerate(msgs): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": i + 2})
                seen.clear(); ran.clear(); stop = threading.Event(); timer = threading.Timer(a.limit, stop.set); timer.start(); t0, answer, fits, err = time.time(), "", [], ""
                try:
                    for e in be.generate_chat_completion_with_tools(messages=msgs, tools=everyday if name in ("six_commands", "six_reports") else offered, thread_id=None if a.temporary else tid, session_id=tid, temperature=0.6, seed=seed, context_overflow="truncate_oldest", context_policy="checkpoint", permission_mode="off", enable_thinking=False, cancel_event=stop):
                        if e.get("type") == "content": answer = e.get("text") or ""
                        elif e.get("type") == "context_truncated": fits.append([bool(e.get("checkpoint_started")), e.get("prompt_tokens_before"), e.get("prompt_tokens_after"), e.get("fits")])
                except Exception as exc: err = f"{type(exc).__name__}: {str(exc)[:300]}"
                timer.cancel(); esc = lambda s: json.dumps(s, ensure_ascii=False)[1:-1]
                blobs = [json.dumps(m, ensure_ascii=False) for m in seen]; final = blobs[-1] if blobs else ""; na = norm(re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", re.sub(r"<think>.*?</think>", "", answer, flags=re.S)))
                rows = [dict(ever=any(esc(x) in t or esc(esc(x)) in t for t in blobs), final=esc(x) in final or esc(esc(x)) in final, answered=norm(w) in na) for _, w, x in facts]
                rec = dict(think="0", lost=sum(r["ever"] and not r["final"] and not r["answered"] for r in rows), ignored=sum(r["final"] and not r["answered"] for r in rows), unread=sum(not r["ever"] and not r["answered"] for r in rows), resets=len(fits), repeats=len(ran) - len({json.dumps(r[:2], sort_keys=True) for r in ran}), reached=None, temporary=a.temporary, arm=a.arm, model=a.repo, ctx=ctx, task=name, seed=seed, n=len(facts), correct=sum(r["answered"] for r in rows), ever=sum(r["ever"] for r in rows), final=sum(r["final"] for r in rows), calls=len(ran), rounds=len(seen), fits_n=len(fits), empty_results=sum((r[3] or 0) < 64 for r in ran), secs=round(time.time() - t0, 1), timeout=stop.is_set(), err=err, fits=fits, call_args=[r[:2] for r in ran], results=[r[2:] for r in ran], answer=answer[-1200:])
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
                print("ROW", {k: rec[k] for k in ("arm", "temporary", "ctx", "task", "seed", "n", "correct", "ever", "final", "calls", "rounds", "fits_n", "empty_results", "secs", "timeout", "err")}, flush=True)
        be.unload_model(be.active_model_name)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
