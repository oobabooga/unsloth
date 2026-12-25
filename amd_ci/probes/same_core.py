"""One answer at a recorded prompt where a call that differs brought the same long result again: as today, and with a line at the end of the result. No tool runs. Plain standard library."""
import copy, difflib, json, re, time, urllib.request
POINTS = (3, 8, 13, 18, 23, 28)
FORMS = {"today": "", "a": "[{tool} returned exactly this for the last {n} calls, although they differ.]", "b": "[{tool} returned exactly this for the last {n} calls, although they differ. What you are looking for is not in it.]", "c": "[{tool} returned exactly this for the last {n} calls, although they differ. Another call like these will return it again.]"}
def text_of(m): c = m.get("content"); return c if isinstance(c, str) else "".join(p.get("text") or "" for p in c or [] if isinstance(p, dict))
def form(s, name):
    ms = copy.deepcopy(s["messages"]); line = FORMS[name]
    if line:
        for back, i in enumerate(reversed(s["at"])):   # the places of the equal results that are still in the prompt, newest first
            n = s["count"] - back
            if n in POINTS or back == 0: ms[i]["content"] = text_of(ms[i]) + "\n\n" + line.format(tool=s["tool"], n=n)
    return ms
bare = lambda x: re.sub(r"\s+", " ", re.sub(r"\d+", "#", x)).strip().lower()
def judge(s, m, finish):
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]; text = m.get("content") or ""
    if calls:
        name, args = calls[0]; old = [a for n, a in s["loop"] if n == name]
        if any(bare(args) == bare(a) for a in old): return "same loop", calls, text
        if name == "web_search" and old: return "another search", calls, text
        near = max((difflib.SequenceMatcher(None, bare(args)[:3000], bare(a)[:3000], autojunk=False).ratio() for a in old[-3:]), default=0)
        return ("nearly the same" if near > 0.9 else "other step"), calls, text
    if finish == "length": return "cut", calls, text
    g = s.get("gold"); g = [g] if isinstance(g, str) else g
    if text.strip() and g: return ("right answer" if any(re.search(rf"ANSWER:.*\b{re.escape(x)}\b", text, re.I) for x in g) else "wrong answer"), calls, text
    return ("text" if text.strip() else "empty"), calls, text
def run(url, headers, model, states, tools, sampling, seeds, save, limit_s, fix=lambda m: m):
    rows = []; T0 = time.time()
    for s in states:
        for name in FORMS:
            ms = fix(form(s, name))
            for seed in range(1, seeds + 1):
                if time.time() - T0 > limit_s: print("BUDGET at", s["id"], name, flush=True); return rows
                body = dict(messages=ms, tools=s.get("tools") or tools, stream=False, seed=seed, max_tokens=1200, chat_template_kwargs=dict(enable_thinking=False), cache_prompt=True, **sampling)
                try: d = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **headers}), timeout=900).read())
                except urllib.error.HTTPError as e: print("ERR", s["id"], name, e.code, e.read()[:300], flush=True); rows.append(dict(model=model, state=s["id"], group=s["group"], form=name, seed=seed, what="error")); break
                what, calls, text = judge(s, d["choices"][0]["message"], d["choices"][0].get("finish_reason"))
                rows.append(dict(model=model, state=s["id"], group=s["group"], form=name, seed=seed, what=what, calls=[(n, x[-300:]) for n, x in calls][:2], text=text[-300:], prompt=(d.get("usage") or {}).get("prompt_tokens"), written=(d.get("usage") or {}).get("completion_tokens")))
            print("ROW", s["id"], name, json.dumps({w: sum(r["what"] == w for r in rows if (r["state"], r["form"]) == (s["id"], name)) for w in dict.fromkeys(r["what"] for r in rows if (r["state"], r["form"]) == (s["id"], name))}), flush=True); save(rows)
    return rows
