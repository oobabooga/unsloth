"""One answer at a recorded prompt where a call that differs brought the same long result again: as today, and with a line at the end of the result. No tool runs. Plain standard library."""
import copy, difflib, json, re, time, urllib.error, urllib.request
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
ROW_TOOL = [{"type": "function", "function": {"name": "mcp__shop__update_price", "description": "Set the price of one article in the shop.", "parameters": {"type": "object", "properties": {"article": {"type": "string"}, "price": {"type": "number"}}, "required": ["article", "price"]}}}]
SAVED = "The price was saved and is visible in the shop now. The change is written to the history of the shop, where it can be undone for 30 days. Nothing else in the shop was changed by this call. Prices are shown with tax. This message was made by version 4 of the shop's interface."
def drive(url, headers, model, tools, sampling, seeds, save, limit_s, rows=None, fix=lambda m: m, count=20, after=("mcp", "terminal"), first=1):
    """The model really does a list of 20 changes, each confirmed with the same long text: does it do them all?"""
    rows = rows or []; T0 = time.time(); items = [(f"A-{101 + 7 * i}", round(3.5 + 1.25 * i, 2)) for i in range(count)]; table = "\n".join(f"{i}. {a}: {p:.2f}" for i, (a, p) in enumerate(items, 1))
    want = {"mcp": f"Set the new prices of these {count} articles in the shop, one article per call, one call per step: wait for the confirmation before the next one.\n\n{table}\n\nWhen all are done, say so in one sentence.",
            "terminal": f"Set the new prices of these {count} articles in the shop with the terminal, one command per article and one command per step: wait for the confirmation before the next one. In this form:\ncurl -s -X POST http://shop.local/price -d article=NAME -d price=PRICE\n\n{table}\n\nWhen all are done, say so in one sentence."}
    for seed in range(first, first + seeds):
        for kind in after:
            for name, line in FORMS.items():
                if time.time() - T0 > limit_s: print("BUDGET at drive seed", seed, flush=True); return rows
                broken = 0; replies = 0; ms = [{"role": "system", "content": "The current date is 2026-12-25.\n\nTools are available when they materially improve the answer."}, {"role": "user", "content": want[kind]}]; got = []; n = 0; end = "50 requests"; noted = 0
                for turn in range(50):
                    body = dict(messages=fix(copy.deepcopy(ms)), tools=ROW_TOOL if kind == "mcp" else tools, stream=False, seed=seed * 1000 + turn, max_tokens=1500, chat_template_kwargs=dict(enable_thinking=False), cache_prompt=True, **sampling)
                    try: d = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **headers}), timeout=900).read())
                    except urllib.error.HTTPError as e:   # a call the server could not read: asked again with another seed
                        print("ERR drive", kind, name, seed, turn, e.code, e.read()[:300], flush=True); broken += 1; continue
                    m = d["choices"][0]["message"]; calls = m.get("tool_calls") or []; replies += bool(calls)
                    if not calls: end = "answer: " + (m.get("content") or "")[-160:]; break
                    ms.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
                    for c in calls:
                        a = c["function"]["arguments"]; hits = [x for x, _ in items if x in a]; got += hits; n += 1; tool = c["function"]["name"]; text = SAVED + (f"\n\n{line.format(tool=tool, n=n)}" if line and n in POINTS else ""); noted += line != "" and n in POINTS
                        ms.append({"role": "tool", "tool_call_id": c["id"], "name": tool, "content": text})
                rows.append(dict(model=model, state=f"20 changes, {kind}", group="changes", form=name, seed=seed, what="all 20" if len(set(got)) == count else "stopped early", done=len(set(got)), calls_made=n, twice=len(got) - len(set(got)), noted=noted, replies=replies, broken=broken, end=end)); print("ROW", json.dumps(rows[-1])[:390], flush=True); save(rows)
    return rows
