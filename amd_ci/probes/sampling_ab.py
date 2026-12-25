"""Thinking on, no tools: questions with a checkable answer and long texts, several at a time on a raw llama-server; only temperature and presence penalty differ."""
import argparse, concurrent.futures as cf, json, os, re, subprocess, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser()
for k, d in dict(server=None, repo=None, file=None, arm="", sampling="0.6-1.5", out=None, qseeds="1,2", tseeds="1,2,3,4,5,6").items(): ap.add_argument("--" + k, default=d)
ap.add_argument("--questions", type=int, default=32); ap.add_argument("--budget-min", type=float, default=50); ap.add_argument("--slot-ctx", type=int, default=16384); ap.add_argument("--max-tokens", type=int, default=14000, help="0: only the window ends a reply"); ap.add_argument("--wait", type=int, default=1500); ap.add_argument("--no-texts", action="store_true")
a = ap.parse_args(); T0 = time.time(); from html_write import measure; from huggingface_hub import hf_hub_download
t, p = map(float, a.sampling.split("-")); SAMPLE = dict(temperature=t, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=p, repeat_penalty=1.0)
PROBLEMS = [x for x in json.load(open(os.path.join(HERE, "thought_problems.json"))) if x["id"].startswith("math_test")][12:12 + a.questions]  # the first twelve were used for other work
TEXTS = {"guide": "Write a guide of about 2,000 words for people who want to keep bees for the first time. Use ten numbered sections with a heading each, and end with a line that says END OF GUIDE.", "story": "Write a story of about 2,000 words about a lighthouse keeper who finds a letter from the future. Use eight numbered chapters with a title each, and end with a line that says THE END."}
SLOTS = 6; model = hf_hub_download(a.repo, a.file); port = 18890 + os.getpid() % 700
srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", str(SLOTS), "-c", str(SLOTS * a.slot_ctx), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(a.out + ".server.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def ask(job):
    kind, name, q, want, seed = job; row = dict(arm=a.arm, model=a.repo, kind=kind, task=name, seed=seed, sampling=SAMPLE); t0 = time.time()
    if (t0 - T0) / 60 > a.budget_min: return None
    try:
        r = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(dict(messages=[dict(role="user", content=q)], seed=seed, **(dict(max_tokens=a.max_tokens) if a.max_tokens else {}), chat_template_kwargs=dict(enable_thinking=True), **SAMPLE)).encode(), {"Content-Type": "application/json"}), timeout=a.wait).read()); c = r["choices"][0]; m = c["message"]; said = m.get("content") or ""; th = m.get("reasoning_content") or ""
        row.update(prompt_tokens=r["usage"]["prompt_tokens"], limit=a.max_tokens, window=a.slot_ctx, finish=c["finish_reason"], tokens=r["usage"]["completion_tokens"], text=measure(f"<think>{th}</think>{said}"), said=said[-700:] if kind == "question" else said[-12000:], thought_end=th[-300:], empty=not said.strip())
        if kind == "question": last = re.findall(r"ANSWER:\s*(.+)", said); num = lambda x: re.sub(r"[^\d\-./]", "", x.replace(",", "")).rstrip("."); row.update(n=1, correct=int(bool(last) and num(last[-1]) == num(str(want))), want=str(want))
        else: heads = {int(x) for x in re.findall(r"(?m)^\W{0,6}(?:chapter|section)?\s*(\d{1,2})\b[.:) ]", said, re.I)}; row.update(n=2, correct=int(set(range(1, want[0] + 1)) <= heads) + int(want[1].lower() in said[-200:].lower()))
    except Exception as e: row.update(error=f"{type(e).__name__} {str(e)[:200]}", n=1 if kind == "question" else 2, correct=0)
    row["secs"] = round(time.time() - t0, 1); return row
try:
    for _ in range(400):
        assert srv.poll() is None, "server died"
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
        except Exception: time.sleep(2)
    # Seed by seed, so that a run out of time loses the last seeds and not one kind of work.
    qs, ts = [list(map(int, x.split(","))) for x in (a.qseeds, a.tseeds)]; jobs = []; per = -(-len(ts) // len(qs))
    for i, s in enumerate(qs): jobs += ([] if a.no_texts else [("text", n, q, w, t) for t in ts[i * per:(i + 1) * per] for (n, q), w in zip(TEXTS.items(), ((10, "END OF GUIDE"), (8, "THE END")))]) + [("question", x["id"], x["q"] + "\n\nThink it through, then finish with a line `ANSWER: ` and the answer.", x["a"], s) for x in PROBLEMS]
    with cf.ThreadPoolExecutor(SLOTS) as pool, open(a.out, "a", encoding="utf-8") as f:
        for r in (f_.result() for f_ in cf.as_completed([pool.submit(ask, j) for j in jobs])):  # as they end: one long thought holds nothing back
            if r: f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
    print(f"RAW {a.arm} {a.sampling} {(time.time() - T0) / 60:.1f} min", flush=True)
finally: srv.terminate(); srv.wait()
