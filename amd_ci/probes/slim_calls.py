"""P0: where does a fact go? Real loop, pager, fit, archive, recall, template; scripted decoder + network."""
import argparse, contextlib, copy, hashlib, json, math, os, random, re, sys, tempfile, threading

URL = "https://example.org/awards"
W = ["Amber","Birch","Cobalt","Delta","Ember","Fjord","Garnet","Harbor","Indigo","Juniper","Krill","Lumen","Marble","Nectar","Onyx","Pepper","Quartz","Raven","Saffron","Tundra","Umber","Velvet","Willow","Xenon","Yarrow","Zephyr"]
GENRES = ["R&B","Rock","Pop","Jazz","Folk","Latin","Gospel","Country","Metal","Dance","Classical","Reggae","Blues","Rap","Opera","Ambient"]
KINDS = ["Song","Album","Performance","Arrangement","Producer","Newcomer","Video","Engineer","Remix","Duo"]


def fixture(chars, seed=3407):
    """An awards bulletin: each category has one unique winner and four nominees."""
    rng = random.Random(seed)
    cats = [f"Best {g} {k}" for g in GENRES for k in KINDS]
    if chars > 32000:
        cats += [f"{r} {c}" for r in ("Northern", "Southern", "Eastern", "Western") for c in list(cats)]
    rng.shuffle(cats)
    page, facts, used = ["# National Music Awards 2026: full list of winners\n"], [], set()

    def name():
        while True:
            x, y = rng.choice(W), rng.choice(W)
            if len(used) >= 600 and chars > 32000:  # 650 two-word names exist
                y = f"{y} {rng.choice(W)}"
            if x != y and (x, y) not in used:
                used.add((x, y))
                return f"{x} {y}"
    i = 0
    while sum(map(len, page)) < chars and i < len(cats):
        w, noms = name(), [name() for _ in range(3)]
        page.append(f"## {i+1}. {cats[i]}\nWinner: \"{w}\"\nNominees: " + ", ".join(f'"{n}"' for n in noms)
                    + "\nThe jury noted the strength of this year's field and thanked every entrant for taking part.\n")
        facts.append((cats[i], w))
        i += 1
    return "\n".join(page), facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True); ap.add_argument("--tok", required=True)
    ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--chars", type=int, default=30000)
    ap.add_argument("--prior", type=int, default=0); ap.add_argument("--embed", default="stub")
    ap.add_argument("--temporary", action="store_true"); ap.add_argument("--all-tools", action="store_true"); ap.add_argument("--dump", default=""); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="p0home_", dir=os.environ["P0_TMP"])
    sys.path.insert(0, a.backend)
    import jinja2
    from tokenizers import Tokenizer
    T = Tokenizer.from_file(a.tok + "/tokenizer.json")
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

    def boom(m):
        raise ValueError(m)
    env.globals["raise_exception"] = boom
    template_text = open(a.tok + "/chat_template.jinja", encoding="utf-8").read()
    TPL = env.from_string(template_text)
    from core.inference import tools as T_
    from core.inference.llama_cpp import LlamaCppBackend
    from core.rag import config, embeddings
    from storage import studio_db, rag_db
    if a.embed == "stub":
        config.EMBED_BACKEND = "sentence-transformers"

        def vec(t):
            s = hashlib.sha256(t.encode()).digest()
            r = [s[i % 32] / 255 for i in range(32)]
            n = math.sqrt(sum(x * x for x in r))
            return [x / n for x in r]
        embeddings.encode = lambda texts, **k: [vec(t) for t in texts]
        embeddings.dim = lambda model_name=None: 32
        embeddings.max_tokens = lambda model_name=None: None
        embeddings.token_counter = lambda model_name=None: (lambda t: len(T.encode(t).ids))

    def render(messages, tools=None):
        ms = copy.deepcopy(messages)
        for m in ms:
            for c in m.get("tool_calls") or []:
                f = c["function"]
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"] or "{}")
        return TPL.render(messages=ms, tools=tools or None, add_generation_prompt=True, enable_thinking=False)

    def ntok(txt):
        return len(T.encode(txt, add_special_tokens=False).ids)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compact_model_eval as C
    rec = next(r for r in json.load(open(os.environ["OBS"]))["rows"] if (r["task"], r["ctx"], r["seed"]) == (os.environ["TASK"], a.ctx, int(os.environ["SEED"])))
    PAGES, Q, FACTS, CHAT = C.build_tasks(fixture)[os.environ["TASK"]]; PAGE = ""; URL = Q[:60]; CALLS = rec["call_args"]
    Q += (" For context, here is the note from my colleague: " + " ".join(f"Item {k}: the desk by the window was booked for week {k} and the key is with the porter." for k in range(1, 999)))[:int(os.environ.get("PASTE") or 0)]
    probe = [(f[0], f[1]) for f in FACTS]
    def page(url, **k):
        body = PAGES.get(url.rstrip("/")); return ("text", url, body) if body else "Failed to fetch URL: HTTP 404"
    T_._download_page = page; T_._ddgs_text = lambda *x, **k: []
    T_._loaded_token_counter = lambda ctx: (lambda s, *_: ntok(s)); T_._loaded_context_tokens = lambda: a.ctx
    trace, st = [], {"n": 0, "cursor": 0, "finished": False}
    SAY = os.environ.get("SAYTEXT", "")

    def sse(d, fin=None):
        return "data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": fin}]}) + "\n"

    def scripted(payload):
        ms = payload["messages"]
        txt = render(ms, payload.get("tools"))
        calls = [json.loads(c["function"]["arguments"]).get("start", 0) for m in ms
                 for c in (m.get("tool_calls") or []) if c["function"]["name"] == "web_search"]
        trace.append(dict(
            step=st["n"], tok=ntok(txt), vis=[int(w in txt) for _, w in probe], reads_shown=calls,
            question=any(URL in str(m.get("content")) and m["role"] == "user" for m in ms),
            carried="<carried_forward>" in txt, transcript="saved as a transcript" in txt,
            recall="<recalled_conversation>" in txt or "conv_recall_" in json.dumps(ms),
            roles="".join(m["role"][0] for m in ms), tools=[t["function"]["name"] for t in payload.get("tools") or []]))
        if a.dump:
            open(f"{a.dump}.{st['n']}.txt", "w", encoding="utf-8").write(txt)
        if not payload.get("tools") or st["n"] >= len(CALLS):
            return [sse({"content": "FINAL"}), sse({}, "stop"), "data: [DONE]\n"]
        name, args = CALLS[st["n"]]; cid = f"call_{st['n']}"; st["n"] += 1
        return [*([sse({"content": SAY})] if SAY else []), sse({"tool_calls": [{"index": 0, "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}), sse({}, "tool_calls"), "data: [DONE]\n"]
    if os.environ.get("DEBUGUNITS"):
        import core.inference.turn_record as R3
        o_u = R3._units
        def units_(dropped, source_of, wanted, visible={}):
            out = o_u(dropped, source_of, wanted, visible); L = os.environ["DEBUGUNITS"]
            print("UNITS", st["n"], "n", len(out), "| in results", [(e.name, str(e.arguments)[:60], len(e.text), L in e.text, e.page) for e in dropped], "| in units", sum(L in u.text for u in out), "| visible", sum(L in v for v in visible), "wanted", len(wanted)); [print("   U", st["n"], u.source, u.own, round(u.rare,2), sorted(map(str,u.features)), repr(u.text[:90])) for u in out if L in u.text or "hotel" in u.features]
            return out
        R3._units = units_
    if os.environ.get("DEBUGRANK"):
        import core.inference.turn_record as R2
        o_r, o_s, o_t = R2._ranked, R2._standing_out, R2._telling
        def ranked(units, items):
            out, leads = o_r(units, items)
            print("RANK", st["n"], "units", len(units), "results", len({u.source for u in units}), "items", [sorted(map(str, i)) for i in items], "telling", sorted(map(str, o_t(units))), "leads", leads)
            for u in out[:12]: print("   R", u.source, round(u.rare, 2), sorted(map(str, u.features)), repr(u.text[-110:]))
            return out, leads
        def standing(units):
            out = o_s(units); print("STAND", st["n"], len(out), [repr(u.text[-60:]) for u in out[:4]]); return out
        R2._ranked, R2._standing_out = ranked, standing
    if os.environ.get("DEBUGREC"):
        import core.inference.turn_record as R_, core.inference.checkpoint as K_
        o_open, o_att, o_fit = R_.TurnRecord.open, R_._Draft.attach, K_.fit_checkpoint_context
        show = lambda ms: " ".join(m["role"][0] + ("*" if m.get("tool_calls") else "") + str(len(str(m.get("content")))) for m in ms)
        def open_(self, messages, source):
            d = o_open(self, messages, source); print("OPEN", st["n"], show(messages), "->", d and len(d.exchanges), "question", R_._followup_index(messages, source)); return d
        def att(self, kept, projected, tokens, **k):
            out = o_att(self, kept, projected, tokens, **k); d, l = self._split(kept); print("ATTACH", st["n"], "kept", show(kept), "| projected", show(projected), "tokens", tokens, "room", k.get("room"), "dropped", len(d), "live", len(l), "at", self._position(kept, projected), "->", show(out[0]), out[1]); return out
        R_.TurnRecord.open, R_._Draft.attach = open_, att
        import core.inference.llama_cpp as L_
        o_fc = L_._fit_context
        def fc(messages, **k):
            import traceback
            out = o_fc(messages, **k); t = out[1]
            print("FITCALL", st["n"], "line", traceback.extract_stack()[-2].lineno, show(messages), "can_reset", k.get("can_reset"), "record", k.get("turn_record") is not None, "->", show(out[0]), t and {x: t.get(x) for x in ("fits", "prompt_tokens_before", "prompt_tokens_after", "checkpoint", "checkpoint_started", "prompt_target", "irreducible_tokens")}); return out
        L_._fit_context = fc
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._process, b._healthy, b._port, b._api_key, b._effective_context_length = object(), True, 48847, None, a.ctx
    b._supports_reasoning = b._reasoning_always_on = b._supports_preserve_thinking = False
    b._reasoning_style, b._chat_template, b._supports_tools = "enable_thinking", template_text, True
    type(b).supports_tools = property(lambda self: True)
    b._crash_reload_done = threading.Event()
    b._crash_reload_done.set()

    @contextlib.contextmanager
    def stream(_c, _u, payload, _e, headers=None, first_token_deadline=None):
        yield type("R", (), {"status_code": 200, "chunks": scripted(copy.deepcopy(payload)), "close": lambda s: None})()

    def it(r, _e, first_token_deadline=None):
        yield from r.chunks
    b._stream_with_retry, b._iter_text_cancellable = stream, it
    b._maybe_recover_from_mtp_crash = lambda *x, **k: False
    b.count_chat_tokens = lambda messages, system=None, tools=None, *x, **k: ntok(render(messages, tools))
    tid, hist = "p0thread", []
    if a.prior:
        hist = [{"role": "user", "content": "Write a tiny HTML invoice page for a bakery with a header, a table and a footer. Always answer in British English."},
                {"role": "assistant", "content": "<!doctype html><html><body>" + "".join(f"<tr><td>Loaf {k}</td><td>{k}.50</td></tr>" for k in range(220)) + "</body></html>"}]
    msgs = CHAT + hist + [{"role": "user", "content": Q}]
    if not a.temporary: studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "local-model", "createdAt": 1})
    for k, m in enumerate(msgs if not a.temporary else []):
        studio_db.upsert_chat_message({"id": f"{tid}-{k}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": k + 2})
    everyday = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("web_search", "python", "terminal", "edit_file", "render_html")] + [T_.SEARCH_CONVERSATION_TOOL]
    offered = everyday if os.environ["TASK"] in ("six_commands", "six_reports") or os.environ["TASK"] in C.FILES else [T_.WEB_SEARCH_TOOL, T_.SEARCH_CONVERSATION_TOOL]
    if os.environ.get("ALLTOOLS"):
        from core.inference.task_list import TOOL as TASKS
        from core.inference.tool_tasks import with_background_tools
        from routes import inference as RT
        import core.chat_memory as M_
        want = ("web_search", "python", "terminal", "edit_file", "render_html")
        offered = with_background_tools([t for t in T_.ALL_TOOLS if t["function"]["name"] in want] + [TASKS, T_.READ_SKILL_TOOL, T_.SEARCH_CONVERSATION_TOOL]) + [M_.TOOL, T_.ASK_USER_TOOL]
        try:
            from core.inference.brief_tools import fit_tool_descriptions
            offered = fit_tool_descriptions(offered, a.ctx)
        except ImportError: pass
        msgs = [{"role": "system", "content": RT._build_tool_action_nudge(tools=offered, model_name=rec["model"])}] + msgs
    for f, text in C.FILES.get(os.environ["TASK"], {}).items():
        f = os.path.join(T_._get_workdir(tid), f); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write(text)
    events = list(b.generate_chat_completion_with_tools(
        messages=msgs, tools=offered, thread_id=tid, session_id=tid, max_tool_iterations=200,
        context_overflow="truncate_oldest", context_policy="checkpoint", permission_mode="off"))
    tr = [e for e in events if e.get("type") == "context_truncated"]
    arch = ""
    c = rag_db.get_connection()
    for (tbl,) in list(c.execute("select name from sqlite_master where type='table'")):
        cols = [r[1] for r in c.execute(f"pragma table_info({tbl})")]
        if "text" in cols and "vec" not in tbl and "fts" not in tbl:
            arch += "\n".join(str(r[0]) for r in c.execute(f"select text from {tbl}"))
    c.close()
    fin = trace[-1]
    if not a.quiet:
        for t in trace:
            print(json.dumps(t))
    print("RESULT", json.dumps(dict(
        ctx=a.ctx, chars=len(PAGE), prior=a.prior, temporary=a.temporary, chars_read=st['cursor'], reads=st["n"], resets=sum(bool(t.get("checkpoint_started")) for t in tr),
        fits=[(t.get("prompt_tokens_before"), t.get("prompt_tokens_after"), t.get("recalled_chunks"), t.get("archived_messages")) for t in tr],
        facts=len(probe), ever_visible=sum(any(t["vis"][k] for t in trace) for k in range(len(probe))),
        in_archive=sum(w in arch for _, w in probe), in_final=sum(fin["vis"]),
        final=dict(tok=fin["tok"], roles=fin["roles"], reads_shown=fin["reads_shown"], carried=fin["carried"], transcript=fin["transcript"], recall=fin["recall"]))))


if __name__ == "__main__":
    main()
