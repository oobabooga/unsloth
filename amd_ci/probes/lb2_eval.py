"""LongBench v2 through a small window: the document lies behind an address, the model reads it page by page and picks A, B, C or D."""
import argparse, json, os, re, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
URL = "https://example.org/document"


def questions(lo, hi, part, parts):
    from huggingface_hub import hf_hub_download
    rows = json.load(open(hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset"), encoding="utf-8"))
    rows = sorted((r for r in rows if lo <= len(r["context"]) < hi), key=lambda r: r["_id"])
    return rows[part::parts]


def picked(answer):
    said = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    found = re.findall(r"[Aa]nswer(?: is)?\W{0,6}([ABCD])\b", said) or re.findall(r"\(([ABCD])\)|\*\*([ABCD])\b|^\s*([ABCD])\W*$", said, flags=re.M)
    last = found[-1] if found else ""
    return last if isinstance(last, str) else "".join(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="8192"); ap.add_argument("--arm", default="base")
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=2); ap.add_argument("--chars", default="40000,80000"); ap.add_argument("--think", default="0")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=float, default=420); ap.add_argument("--budget-min", type=float, default=95); ap.add_argument("--most", type=int, default=99)
    a = ap.parse_args(); start = time.time()
    from compact_model_eval import pin_llama_cpp
    print("LLAMA_CPP", pin_llama_cpp(), flush=True)
    os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="evalhome_")
    sys.path.insert(0, os.environ["STUDIO_BACKEND"])
    from huggingface_hub import hf_hub_download, snapshot_download
    from core.inference import tools as T
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from storage import studio_db
    if "-of-" in a.file:
        where = snapshot_download(a.repo, allow_patterns=[re.sub(r"\d{5}-of-", "*-of-", a.file)]); path = os.path.join(where, a.file)
    else: path = hf_hub_download(a.repo, a.file)
    asked = questions(*map(int, a.chars.split(",")), a.part, a.parts)[: a.most]
    page = {}
    T._download_page = lambda url, **k: ("text", url, page["text"]) if url.rstrip("/") == URL else "Failed to fetch URL: HTTP 404"
    T._ddgs_text = lambda *x, **k: []
    real, ran = T.execute_tool, []
    import functools

    @functools.wraps(real)
    def spy(name, arguments, *x, **k):
        res = real(name, arguments, *x, **k); ran.append([name, arguments, len(str(res))]); return res
    T.execute_tool = spy
    out = open(a.out, "a", encoding="utf-8")
    for ctx in map(int, a.ctx.split(",")):
        from routes.inference import get_llama_cpp_backend
        b = get_llama_cpp_backend()  # the app's own: results are measured with its tokenizer
        ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1))
        print("LOADED", ok, "asked", ctx, "effective", b._effective_context_length, "TREE", sys.modules["core.inference.llama_cpp"].__file__, flush=True)
        if not ok or not b.supports_tools: raise SystemExit("FATAL: model did not load with tool support")
        if T._loaded_token_counter(b._effective_context_length) is None: raise SystemExit("FATAL: results would be cut by a guess, not measured")
        print("MEASURED", T._loaded_token_counter(b._effective_context_length)("The quick brown fox jumps over 1234 dogs."), flush=True)
        for r in asked:
            if time.time() - start > a.budget_min * 60: print("BUDGET reached, stopping", flush=True); return
            page["text"] = r["context"]; ran.clear()
            q = (f"The document at {URL} is long. Read all of it, then answer this question about it.\n\n{r['question']}\n(A) {r['choice_A']}\n(B) {r['choice_B']}\n(C) {r['choice_C']}\n(D) {r['choice_D']}\n\n"
                 "End your reply with one line: Answer: and the letter.")
            tid = f"lb-{r['_id']}-{ctx}"; studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
            studio_db.upsert_chat_message({"id": tid + "-0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": q}], "createdAt": 2})
            stop = threading.Event(); timer = threading.Timer(a.limit, stop.set); timer.start(); t0 = time.time(); answer = err = ""; fits = []
            try:
                for e in b.generate_chat_completion_with_tools(messages=[{"role": "user", "content": q}], tools=[T.WEB_SEARCH_TOOL, T.SEARCH_CONVERSATION_TOOL], thread_id=tid, session_id=tid, temperature=0.6, seed=1,
                        context_overflow="truncate_oldest", context_policy="checkpoint", permission_mode="off", enable_thinking=a.think == "1", cancel_event=stop):
                    if e.get("type") == "content": answer = e.get("text") or ""
                    elif e.get("type") == "context_truncated": fits.append(bool(e.get("checkpoint_started")))
            except Exception as exc: err = f"{type(exc).__name__}: {str(exc)[:300]}"
            timer.cancel()
            rec = dict(arm=a.arm, ctx=ctx, id=r["_id"], domain=r["domain"], chars=len(r["context"]), gold=r["answer"], said=picked(answer), calls=[c[:2] for c in ran], read=sum(c[2] for c in ran), resets=sum(fits), secs=round(time.time() - t0, 1),
                       timeout=stop.is_set(), err=err, answer=answer[-700:])
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print("ROW", a.arm, ctx, r["_id"], r["answer"], rec["said"], "calls", len(ran), "resets", rec["resets"], rec["secs"], err[:80], flush=True)
        b.unload_model()


if __name__ == "__main__":
    main()
