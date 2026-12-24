"""One open-ended writing request on a real MLX or transformers model through the real Studio tool loop. One row per model reply: what it held, where it stopped.
usage: STUDIO_BACKEND=<tree>/studio/backend python native_write.py --repo R --kind hf|mlx --arm base|head --out rows.jsonl"""
import argparse, json, os, sys, tempfile, threading, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--kind", default="mlx", choices=("mlx", "hf")); ap.add_argument("--ctx", default="4096"); ap.add_argument("--seeds", default="1")
    ap.add_argument("--prompt", default="Create a Flappy Bird game in HTML and fix bugs"); ap.add_argument("--out", required=True); ap.add_argument("--arm", default="base")
    ap.add_argument("--limit", type=float, default=1500); ap.add_argument("--think", default="1"); ap.add_argument("--effort", default=""); ap.add_argument("--tasks", default="", help="scored tasks of long_write.py instead of --prompt")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import long_write as LW
    os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="writehome_")
    sys.path.insert(0, os.environ["STUDIO_BACKEND"])
    from core.inference import tools as T_
    from core.inference.orchestrator import InferenceOrchestrator
    from storage import studio_db
    from utils.models.model_config import ModelConfig
    print("SERVER", a.kind, "TREE", sys.modules["core.inference.orchestrator"].__file__, flush=True)
    by_name = {t["function"]["name"]: t for t in T_.ALL_TOOLS}
    offered = [by_name[n] for n in ("web_search", "python", "terminal", "edit_file", "search_conversation") if n in by_name]
    print("TOOLS", [t["function"]["name"] for t in offered], flush=True)
    config, out = ModelConfig.from_identifier(a.repo), open(a.out, "a", encoding="utf-8")
    for ctx in map(int, a.ctx.split(",")):
        be = InferenceOrchestrator(); ok = be.load_model(config, max_seq_length=ctx, load_in_4bit=False); info = be.models.get(be.active_model_name) or {}
        print("LOADED", ok, a.repo, "asked", ctx, "window", info.get("context_length"), "is_mlx", info.get("is_mlx"), "counts", info.get("counts_prompts"), flush=True)
        if not ok or bool(info.get("is_mlx")) != (a.kind == "mlx") or info.get("context_length") != ctx: raise SystemExit(f"FATAL: not a {a.kind} model at the window asked for")
        replies, real = [], be.generate_chat_response

        def spy(**k):
            row = dict(n=len(replies), t=round(time.time() - t0, 1), prompt_ends=k["messages"][-1]["role"], continues=bool(k.get("continue_final_message")), last=json.dumps(k["messages"][-1], ensure_ascii=False)[-700:]); replies.append(row); text = ""
            for part in real(**k):
                if isinstance(part, str): text = part
                yield part
            stats = (k.get("stats_holder") or {}).get("stats") or {}; row.update(finish=stats.get("finish_reason"), usage=stats.get("usage"), chars=len(text), open_thought=text.rfind("<think>") > text.rfind("</think>"), head=text[:300], tail=text[-300:], whole=text if stats.get("truncated") or stats.get("finish_reason") == "length" else "", stopped=[stats.get("truncated"), stats.get("finish_reason")])
            print("REPLY", ctx, {q: row.get(q) for q in ("n", "t", "prompt_ends", "continues", "finish", "usage", "chars", "open_thought")}, flush=True)
        be.generate_chat_response = spy
        for task, seed in [(t, int(x)) for x in a.seeds.split(",") for t in a.tasks.split(",")]:
            a.prompt = LW.TASKS[task]["prompt"] if task else a.prompt; tid = f"write-{task}{ctx}-{a.arm}-{seed}"; replies.clear(); stop = threading.Event(); timer = threading.Timer(a.limit, stop.set); timer.start(); t0, answer, events, err = time.time(), "", [], ""
            studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}); studio_db.upsert_chat_message({"id": tid + "-0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": a.prompt}], "createdAt": 2})
            try:
                for e in be.generate_chat_completion_with_tools(messages=[{"role": "user", "content": a.prompt}], tools=offered, thread_id=tid, session_id=tid, temperature=0.6, seed=seed, context_overflow="truncate_oldest", context_policy="checkpoint", permission_mode="off", sandbox_level="low", enable_thinking=a.think == "1", reasoning_effort=a.effort or None, max_tool_iterations=200, cancel_event=stop):
                    if e.get("type") == "content": answer = e.get("text") or ""
                    elif e.get("type") in ("tool_start", "tool_end", "context_truncated"): events.append([round(time.time() - t0, 1), e["type"], json.dumps({q: v for q, v in e.items() if q != "type"}, ensure_ascii=False, default=str)[:1500]])
            except Exception as exc: err = f"{type(exc).__name__}: {str(exc)[:400]}"
            timer.cancel(); made = {}
            try:
                w = T_._get_workdir(tid)
                for d, _, fs in os.walk(w):
                    for f in fs:
                        p = os.path.join(d, f); rel = os.path.relpath(p, w)
                        if not rel.startswith(".") and os.path.getsize(p) < 400_000: made[rel] = open(p, errors="replace").read()
            except Exception as exc: made["error"] = repr(exc)
            points = {}
            if task:
                try: points = LW.score(task, T_._get_workdir(tid))
                except Exception as exc: points = dict(right=0, there=0, of=14, error=repr(exc)[:200])
                print("SCORE", task, seed, points, flush=True)
            rec = dict(task=task, score=points, arm=a.arm, model=a.repo, ctx=ctx, seed=seed, secs=round(time.time() - t0, 1), timeout=stop.is_set(), err=err, requests=len(replies), cut=sum(bool(r.get("whole")) for r in replies), taken_up=sum(r["continues"] for r in replies), tools=sum(e[1] == "tool_end" for e in events), resets=sum(e[1] == "context_truncated" for e in events), files=made, answer=answer[-3000:], replies=replies, events=events)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print("ROW", {q: rec[q] for q in ("arm", "ctx", "seed", "secs", "timeout", "err", "requests", "cut", "taken_up", "tools", "resets")}, "files", {q: len(v) for q, v in made.items()}, flush=True)
        be.unload_model(be.active_model_name)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
