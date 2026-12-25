"""Studio's real tool loop and real llama-server templates, a scripted model.  Every prompt that Studio sends is rendered by the
engine with the family's own template (and by Studio's transformers path with the family's own tokenizer) and checked:
no error, no text lost, no text twice."""
import argparse, glob, http.server, json, os, re, sys, tempfile, threading, time, urllib.error, urllib.request, collections
ap = argparse.ArgumentParser(); ap.add_argument("--templates", required=True); ap.add_argument("--only", default=""); ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True); ap.add_argument("--arm", default="?")
ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--scenes", default="sites,ownsys,temp,chat,chatsys,cont,contspace"); ap.add_argument("--native", default="1"); ap.add_argument("--dump", default="")
a = ap.parse_args(); sys.path.insert(0, os.environ["STUDIO_BACKEND"]); os.environ.setdefault("UNSLOTH_STUDIO_HOME", tempfile.mkdtemp(prefix="walk_"))
from core.inference import tools as T_
import core.inference.llama_cpp as L
from core.inference.llama_cpp import GgufLoadIntent
from storage import studio_db
print("TREE", L.__file__, flush=True)
W = "amber basil cedar delta ember fjord grove hazel inlet jetty kiosk ledge maple nylon ochre pearl quartz raven sable tulip umbra velvet willow xenon yarrow zephyr".split()
def lines(tag, n):  # every line is unique, so it can be counted
    return "\n".join(f"{tag} row {k} notes the {W[k % 26]} {W[(k * 7 + 3) % 26]} near gate {k * 37 % 991}." for k in range(n))
TOWNS = ["Arlow", "Benwick", "Corrin", "Dunmere", "Eastvale", "Farrow"]
PAGES = {f"https://example.org/{t.lower()}": f"# {t} annual report\n{lines(t, 60)}\nRegistered bicycles in {t}: {1000 + 37 * i}\n{lines(t + ' annex', 30)}" for i, t in enumerate(TOWNS)}
T_._download_page = lambda url, **k: ("text", url, PAGES[url.rstrip("/")]) if url.rstrip("/") in PAGES else "Failed to fetch URL: HTTP 404"
T_._ddgs_text = lambda *x, **k: []
state = {}
class Proxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): pass
    def fwd(self, body):
        r = urllib.request.Request(f"http://127.0.0.1:{state['real']}{self.path}", body, {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization")}, method=self.command)
        try:
            with urllib.request.urlopen(r, timeout=600) as x: return x.status, x.headers.get("Content-Type", "application/json"), x.read()
        except urllib.error.HTTPError as e: return e.code, e.headers.get("Content-Type", "application/json"), e.read()
    def send(self, code, kind, data):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self): self.send(*self.fwd(None))
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/v1/chat/completions": return self.send(*self.fwd(body))
        pay = json.loads(body); keep = {k: pay[k] for k in ("messages", "tools", "chat_template_kwargs", "continue_final_message", "add_generation_prompt", "reasoning_format") if k in pay}
        self.path = "/apply-template"; code, kind, data = self.fwd(json.dumps(keep).encode())
        rec = dict(payload=keep, code=code, prompt=json.loads(data).get("prompt") if code == 200 else None, error=None if code == 200 else data.decode()[:400], choice=pay.get("tool_choice")); state["seen"].append(rec)
        if code != 200: return self.send(code, kind, data)
        n = len(self.server_tokens(rec["prompt"])); rec["tokens"] = n; step = state["script"](pay, len([r for r in state["seen"] if r["code"] == 200]) - 1)
        if step.get("n") == -1: step["n"] = max(1, a.ctx - n)
        chunks = [{"delta": {"role": "assistant"}}]
        if step.get("think"): chunks.append({"delta": {"reasoning_content": step["think"]}})
        if step.get("text"): chunks.append({"delta": {"content": step["text"]}})
        for i, (name, args) in enumerate(step.get("calls") or []): chunks.append({"delta": {"tool_calls": [{"index": i, "id": f"c{len(state['seen']):03d}{i}abcde"[:9], "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}]}})
        chunks.append({"delta": {}, "finish_reason": step.get("finish") or ("tool_calls" if step.get("calls") else "stop")})
        out = "".join("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "finish_reason": None, **c}]}) + "\n\n" for c in chunks)
        out += "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [], "usage": {"prompt_tokens": n, "completion_tokens": step.get("n", 60), "total_tokens": n + step.get("n", 60)}}) + "\n\ndata: [DONE]\n\n"
        self.send(200, "text/event-stream", out.encode())
    def server_tokens(self, text):
        r = urllib.request.Request(f"http://127.0.0.1:{state['real']}/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json", **{k: v for k, v in self.headers.items() if k.lower() == "authorization"}})
        return json.loads(urllib.request.urlopen(r, timeout=600).read())["tokens"]
proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy); threading.Thread(target=proxy.serve_forever, daemon=True).start()
def text_of(c): return c if isinstance(c, str) else "\n".join(p.get("text") or "" for p in c or [] if isinstance(p, dict))
def checks(messages, prompt):
    """Lines of the messages the prompt lacks, has more often than the messages, and thoughts it lacks."""
    said = collections.Counter(); thought = collections.Counter(); where = {}
    for m in messages:
        for l in text_of(m.get("content")).split("\n"):
            l = l.strip()
            if len(l) >= 24 and "<" not in l and '"' not in l and "\\" not in l: said[l] += 1; where.setdefault(l, m["role"])
    lost, twice = [], []
    esc = json.dumps(prompt)
    for l, n in said.items():
        have = prompt.count(l); more = sum(text_of(m.get("content")).count(l) for m in messages) + sum(json.dumps(m.get("tool_calls") or "").count(l) + (m.get("reasoning_content") or "").count(l) for m in messages)
        if have == 0 and json.dumps(l, ensure_ascii=False)[1:-1] not in prompt and json.dumps(l)[1:-1] not in prompt: lost.append([where[l], l[:80]])
        elif have > more: twice.append([where[l], l[:80], have, more])
    calls = [c["function"] for m in messages for c in m.get("tool_calls") or []]; lostcalls = 0
    for f in calls:
        try: v = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
        except ValueError: v = {}
        for x in v.values():
            if isinstance(x, str) and len(x) < 80 and "\n" not in x and x not in prompt and json.dumps(x)[1:-1] not in prompt: lostcalls += 1
    return dict(lost=lost[:6], nlost=len(lost), twice=twice[:6], ntwice=len(twice), lostcalls=lostcalls)
def roles(ms): return "".join({"system": "s", "developer": "d", "user": "u", "assistant": "A" if m.get("tool_calls") else "a", "tool": "t"}[m["role"]] for m in ms)
CODE = "\n".join(f"# step {k}: the {W[k % 26]} count goes to shelf {k * 13 % 97}" for k in range(170))
def scene(name, plain):
    """(history + question, script, tools, extra keywords)"""
    sys_ = [{"role": "system", "content": "You are the archive clerk. Always answer in plain words and give the numbers."}]
    urls = list(PAGES); q = "Read these six reports and give the number of registered bicycles for every town: " + " ".join(urls) + " ."
    old = [m for k in range(9) for m in ({"role": "user", "content": f"Rule {k}: file every {W[k]} report under the letter {W[k][0]} and remember that shelf {k * 11 + 3} is mine."}, {"role": "assistant", "content": f"Noted rule {k}. " + lines(f"Talk {k}", 22)})]
    web, conv = T_.WEB_SEARCH_TOOL, T_.SEARCH_CONVERSATION_TOOL; every = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("web_search", "python", "terminal")] + [conv]
    def reader(pay, n):
        if n < 6 and (pay.get("tools") or n < 6) and pay.get("tool_choice") != "none": return dict(think=f"Step {n}: open the page of {TOWNS[n]} next." if n % 2 else "", text="" if n % 3 else f"Opening report {n}.", calls=[("web_search", {"url": urls[n]})])
        return dict(text="The answer: " + ", ".join(f"{t} {1000 + 37 * i}" for i, t in enumerate(TOWNS)) + ".")
    def coder(pay, n):
        if pay.get("tool_choice") == "none" or n > 3: return dict(text="All steps ran.")
        return dict(think=lines(f"Plan {n}", 60 if n % 2 else 4), calls=[("python", {"code": CODE.replace("step", f"step{n}") + f"\nfor k in range(40): print('run {n} line', k, 'holds', k * {n + 7})"})], n=2200)
    if name == "sites": return [dict(role="user", content=q)], reader, [web, conv], {}
    if name == "ownsys": return sys_ + old + [dict(role="user", content="Run the four steps with python, one after the other, and say when all have run.")], coder, every, {}
    if name == "temp": return old[:4] + [dict(role="user", content=q)], reader, [web], dict(temp=True)
    if name == "fits": return sys_ + [dict(role="user", content=q)], lambda pay, n: reader(pay, n) if n < 2 else dict(text="Two are read."), [web, conv], {}
    if name.startswith("cut"):
        whole = CODE + "\nprint('all steps done')"; ask = [dict(role="user", content="Write the steps as one python program and run it." if name == "cutcall" else "Explain the plan at length.")]
        def cutter(pay, n):
            last = pay["messages"][-1]; goes = last["role"] == "assistant" and pay.get("continue_final_message"); body = text_of(last.get("content")) + (last.get("reasoning_content") or "")
            if goes and "context is almost full" in body: return dict(text="Shelf plan holds, the last part is open.", n=20)
            if name == "cutthink": return dict(think=lines("Idea", 190), finish="length", n=-1) if n == 0 else dict(think="So the plan holds.", text="The plan has nine parts.")
            if name == "cutsay": return dict(text=lines("Part", 190), finish="length", n=-1) if n == 0 else dict(text="\nThat was the last part of the plan.")
            raw = json.dumps({"code": whole})
            if n == 0: return dict(text="I write it now.", calls=[("python", raw[: int(len(raw) * 0.8)])], finish="length", n=-1)
            if goes: return dict(calls=[("python", raw[int(len(raw) * 0.8):])])
            return dict(text="The program ran.") if any(m["role"] == "tool" for m in pay["messages"]) else dict(calls=[("python", {"code": "print('all steps done')"})])
        return ask, cutter, every if name == "cutcall" else [web, conv], {}
    said = lambda pay, n: dict(text="Shelf 14 is yours.")
    if name in ("chat", "chatsys"): return (sys_ if name == "chatsys" else []) + old + [dict(role="user", content="Which shelf did I say is mine in rule 1?")], said, None if plain else [web, conv], {}
    part = "The first shelf is number three, and the second one" + (" " if name == "contspace" else "")
    return old[:2] + [dict(role="user", content="Name my shelves."), dict(role="assistant", content=part)], lambda pay, n: dict(text="is number fourteen."), None if plain else [web, conv], dict(continue_final_message=True)
def native(tokenizer, rec):
    from core.inference.chat_template_helpers import apply_chat_template_for_generation as render
    p = rec["payload"]; ms = json.loads(json.dumps(p["messages"]))
    return render(tokenizer, ms, tools=p.get("tools"), **({"continue_final_message": True} if p.get("continue_final_message") else {}))
from routes.inference import get_llama_cpp_backend
b = get_llama_cpp_backend(); real_popen_port = None; out = open(a.out, "a")
for d in sorted(glob.glob(os.path.join(a.templates, "*"))):
    fam = os.path.basename(d); tpl = open(d + "/T.jinja").read() if os.path.exists(d + "/T.jinja") else ""
    if not tpl or a.only and fam not in a.only.split(","): continue
    try: ok = b.load_model(GgufLoadIntent(model_identifier="walk/" + fam, gguf_path=a.gguf, n_ctx=a.ctx, disable_vision=True, n_parallel=1, chat_template_override=tpl))
    except Exception as e: ok = False; print(fam, "LOAD", type(e).__name__, str(e)[:300], flush=True)
    if not ok: out.write(json.dumps(dict(arm=a.arm, fam=fam, scene="load", err="load failed")) + "\n"); out.flush(); continue
    state["real"] = b._port; b._port = proxy.server_address[1]; plain = not b.supports_tools; tok = None
    if a.native == "1" and os.path.exists(d + "/tokenizer_config.json"):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(d); tok.chat_template = tpl
        except Exception as e: print(fam, "tokenizer", type(e).__name__, str(e)[:120], flush=True)
    for name in a.scenes.split(","):
        if plain and name in ("sites", "ownsys", "temp"): continue
        msgs, script, tools, extra = scene(name, plain); extra = dict(extra); temp = extra.pop("temp", False); tid = f"{a.arm}-{fam}-{name}-{time.time():.0f}"; state.update(seen=[], script=script); answer, err, resets, notes = "", "", 0, 0
        if not temp:
            studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
            for i, m in enumerate([m for m in msgs if m["role"] != "system"]): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": i + 2})
        kw = dict(messages=[dict(m) for m in msgs], thread_id=None if temp else tid, temperature=0.0, seed=1, context_overflow="truncate_oldest", context_policy="checkpoint", enable_thinking=True, cancel_event=threading.Event(), **extra); t0 = time.time()
        try:
            gen = b.generate_chat_completion(**kw) if tools is None else b.generate_chat_completion_with_tools(tools=tools, session_id=tid, permission_mode="off", **kw)
            for e in gen:
                if isinstance(e, str): answer = e
                elif e.get("type") == "content": answer = e.get("text") or ""
                elif e.get("type") == "context_truncated": resets += 1
        except Exception as e: err = f"{type(e).__name__}: {str(e)[:300]}"
        bad = []; nat = collections.Counter(); naterr = set()
        for i, r in enumerate(state["seen"]):
            ms = r["payload"]["messages"]; notes += sum(any(x in text_of(m.get("content")) for x in ("[Removed to save room]", "[Cut to save room]", "[Compacted to save room", "carried_forward")) for m in ms)
            if r["code"] != 200: bad.append(dict(i=i, roles=roles(ms), code=r["code"], error=r["error"])); continue
            c = checks(ms, r["prompt"])
            if c["nlost"] or c["ntwice"] or c["lostcalls"]: bad.append(dict(i=i, roles=roles(ms), **c))
            if tok is not None:
                try:
                    p = native(tok, r); c = checks(ms, p); nat["ok"] += 1
                    if c["nlost"]: nat["lost"] += 1; naterr.add("lost " + str(c["lost"][:1]))
                    if c["ntwice"]: nat["twice"] += 1; naterr.add("twice " + str(c["twice"][:1]))
                    if c["lostcalls"]: nat["lostcalls"] += 1
                except Exception as e: nat["error"] += 1; naterr.add(f"{type(e).__name__}: {str(e)[:140]} roles {roles(ms)}")
            if a.dump: open(os.path.join(a.dump, f"{a.arm}_{fam}_{name}_{i}.txt"), "w").write(r["prompt"])
        rec = dict(arm=a.arm, fam=fam, scene=name, plain=plain, requests=len(state["seen"]), resets=resets, notes=notes, refused=sum(r["code"] != 200 for r in state["seen"]), bad=bad[:5], nbad=len(bad), native=dict(nat), naterr=sorted(naterr)[:4], err=err, answer=answer[-300:], roles=[roles(r["payload"]["messages"]) + (">" if r["payload"].get("continue_final_message") else "") for r in state["seen"]][-8:], tokens=[r.get("tokens") for r in state["seen"]], hashes=[__import__("hashlib").md5((r["prompt"] or "").encode()).hexdigest()[:8] for r in state["seen"]], tails=[(r["prompt"] or "")[-500:] for r in state["seen"] if r["payload"].get("continue_final_message")][-2:], secs=round(time.time() - t0, 1))
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); print("ROW", {k: rec[k] for k in ("fam", "scene", "requests", "resets", "notes", "refused", "nbad", "native", "err", "secs")}, flush=True)
    b._port = state["real"]; b.unload_model()
