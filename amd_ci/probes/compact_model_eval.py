"""Real GGUF, real Studio tool loop, one user message, many resets. Per request: which facts were in the prompt?"""
import argparse, json, os, re, sys, tempfile, threading, time, random

HERE = os.path.dirname(os.path.abspath(__file__))


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def build_tasks(fixture):
    """task -> (pages {url: text}, question, facts [(label, value, evidence string)], history)"""
    page, facts = fixture(30000)
    pick = [facts[int(len(facts) * q)] for q in (0.03, 0.2, 0.4, 0.6, 0.8, 0.97)]
    url = "https://example.org/awards"
    ev = lambda w: f'Winner: "{w}"'
    tasks = {}
    tasks["six_facts"] = ({url: page}, f"Read {url} to the end, then tell me who won each of these: " + ", ".join(c for c, _ in pick) + ".",
                          [(c, w, ev(w)) for c, w in pick], [])
    invoice = [{"role": "user", "content": "Write a tiny HTML invoice page for a bakery with a header, a table and a footer."},
               {"role": "assistant", "content": "<!doctype html><html><body>" + "".join(f"<tr><td>Loaf {k}</td><td>{k}.50</td></tr>" for k in range(200)) + "</body></html>"}]
    c, w = facts[int(len(facts) * 0.3)]
    tasks["one_fact_after_chat"] = ({url: page}, f"What won {c} at the awards? The full list is at {url}. Read the whole page before you answer.", [(c, w, ev(w))], invoice)
    rng = random.Random(11)
    towns = ["Arlow", "Benwick", "Corrin", "Dunmere", "Eastvale", "Farrow"]
    pages, tf = {}, []
    for t in towns:
        v = rng.randrange(1000, 9999)
        body = [f"# {t} annual report\n"]
        for k in range(38):
            body.append(f"Section {k+1}. The council of {t} reviewed item {rng.randrange(100,999)} and carried it forward to the next meeting without changes to the budget.")
            if k == 19:
                body.append(f"Registered bicycles in {t}: {v}")
        pages[f"https://example.org/{t.lower()}"] = "\n".join(body)
        tf.append((t, str(v), f"Registered bicycles in {t}: {v}"))
    tasks["six_sites"] = (pages, "Read these six reports and give the number of registered bicycles for every town, then name the town with the most: " + " ".join(pages) + " .", tf, [])
    return tasks


def pin_llama_cpp():
    """The eval uses its own scratch home, so point Studio at the installed llama.cpp by name, or stop."""
    import glob
    if os.environ.get("UNSLOTH_LLAMA_CPP_PATH"):
        return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    py_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))
    for root in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), py_home, os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
        if root and glob.glob(os.path.join(root, "llama.cpp", "**", "llama-server*"), recursive=True):
            os.environ["UNSLOTH_LLAMA_CPP_PATH"] = os.path.join(root, "llama.cpp")
            return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    raise SystemExit(f"FATAL: no installed llama-server found (python {sys.executable}, home {py_home})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True)
    ap.add_argument("--ctx", default="4096,8192"); ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--tasks", default="six_facts,one_fact_after_chat,six_sites")
    ap.add_argument("--think", default="0"); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=float, default=300)
    ap.add_argument("--arm", default="base"); ap.add_argument("--temporary", action="store_true"); ap.add_argument("--budget-min", type=float, default=100)
    a = ap.parse_args()
    t_start = time.time()
    print("LLAMA_CPP", pin_llama_cpp(), flush=True)
    os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="evalhome_")
    sys.path.insert(0, os.environ["STUDIO_BACKEND"]); sys.path.insert(1, HERE)
    from p0_evidence_trace import fixture
    from huggingface_hub import hf_hub_download
    from core.inference import tools as T_
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from storage import studio_db
    path = hf_hub_download(a.repo, a.file)
    print("SERVER", LlamaCppBackend._find_llama_server_binary(), "TREE", LlamaCppBackend.__module__, sys.modules["core.inference.llama_cpp"].__file__, flush=True)
    tasks = build_tasks(fixture)
    current = {"pages": {}}

    def download(url, **k):
        body = current["pages"].get(url.rstrip("/"))
        return ("text", url, body) if body else "Failed to fetch URL: HTTP 404"
    T_._download_page = download
    import functools
    real_exec, ran = T_.execute_tool, []

    @functools.wraps(real_exec)
    def spy_exec(name, arguments, *x, **k):
        res = real_exec(name, arguments, *x, **k)
        ran.append([name, arguments, len(str(res)), k.get("result_budget_tokens")])
        return res
    T_.execute_tool = spy_exec
    offered = [T_.WEB_SEARCH_TOOL, T_.SEARCH_CONVERSATION_TOOL]
    out = open(a.out, "a", encoding="utf-8")
    for ctx in map(int, a.ctx.split(",")):
        b = LlamaCppBackend()
        ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1))
        print("LOADED", ok, a.repo, "asked", ctx, "effective", b._effective_context_length, "tools", b.supports_tools, "gpu_offload", getattr(b, "_gpu_offload_active", None), flush=True)
        if not ok or not b.supports_tools:
            raise SystemExit("FATAL: model did not load with tool support")
        seen = []
        real = b._stream_with_retry

        def spy(client, url, payload, *x, **k):
            seen.append(payload["messages"])
            return real(client, url, payload, *x, **k)
        b._stream_with_retry = spy
        for name in a.tasks.split(","):
            pages, q, facts, hist = tasks[name]
            current["pages"] = pages
            for think in a.think.split(","):
                for seed in map(int, a.seeds.split(",")):
                    if time.time() - t_start > a.budget_min * 60:
                        print("BUDGET reached, stopping", flush=True); return
                    tid = f"{name}-{ctx}-{think}-{seed}"
                    msgs = [dict(m) for m in hist] + [{"role": "user", "content": q}]
                    if not a.temporary: studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
                    for i, m in enumerate([] if a.temporary else msgs):
                        studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": i + 2})
                    seen.clear(); ran.clear()
                    stop = threading.Event()
                    timer = threading.Timer(a.limit, stop.set); timer.start()
                    t0, answer, calls, fits, err, results = time.time(), "", [], [], "", []
                    try:
                        for e in b.generate_chat_completion_with_tools(messages=msgs, tools=offered, thread_id=None if a.temporary else tid, session_id=tid, temperature=0.6, seed=seed,
                                context_overflow="truncate_oldest", context_policy="checkpoint", permission_mode="off", enable_thinking=think == "1", cancel_event=stop):
                            k = e.get("type")
                            if k == "content": answer = e.get("text") or ""
                            elif k == "context_truncated": fits.append([bool(e.get("checkpoint_started")), e.get("prompt_tokens_before"), e.get("prompt_tokens_after"), e.get("recalled_chunks"), e.get("fits")])
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {str(exc)[:300]}"
                    timer.cancel()
                    calls, results = [r[:2] for r in ran], [r[2:] for r in ran]
                    blobs = [json.dumps(m, ensure_ascii=False) for m in seen]
                    esc = lambda s: json.dumps(s, ensure_ascii=False)[1:-1]
                    final = blobs[-1] if blobs else ""
                    na = norm(re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", re.sub(r"<think>.*?</think>", "", answer, flags=re.S)))
                    rows = [dict(label=c, ever=any(esc(x) in t or esc(esc(x)) in t for t in blobs), final=esc(x) in final or esc(esc(x)) in final, answered=norm(w) in na) for c, w, x in facts]
                    keys = [json.dumps(c, sort_keys=True) for c in calls]
                    rec = dict(temporary=a.temporary, arm=a.arm, model=a.repo, ctx=b._effective_context_length, task=name, think=think, seed=seed, n=len(facts), correct=sum(r["answered"] for r in rows),
                               ever=sum(r["ever"] for r in rows), final=sum(r["final"] for r in rows), lost=sum(r["ever"] and not r["final"] and not r["answered"] for r in rows),
                               ignored=sum(r["final"] and not r["answered"] for r in rows), unread=sum(not r["ever"] and not r["answered"] for r in rows),
                               calls=len(calls), repeats=len(keys) - len(set(keys)), resets=sum(f[0] for f in fits), secs=round(time.time() - t0, 1), timeout=stop.is_set(), err=err,
                               fits=fits, call_args=calls, result_chars=results, answer=answer[-1500:], first_sys=str(seen[-1][0].get("content"))[:200] if seen else "")
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
                    print("ROW", {k: rec[k] for k in ("arm", "ctx", "task", "think", "seed", "n", "correct", "ever", "final", "lost", "ignored", "unread", "calls", "repeats", "resets", "secs", "timeout", "err")}, flush=True)
        b._stream_with_retry = real
        b.unload_model()


if __name__ == "__main__":
    main()
