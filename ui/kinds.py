"""Every way a temporary chat ends, one after the other in one Studio: what lies on disk before and after."""
import asyncio, json, re, time
from drive import OUT, log, open_page, dismiss, wait_done, new_thread

LONG = "Use the python tool to run exactly this code once, then tell me the last line it printed:\nfor i in range(1, 30001): print(i, i * i)"
CSV = "Use the python tool to run exactly this code once, then say done:\nopen('report.csv', 'w').write('a,b\\n1,2\\n')"
SLOW = "Use the python tool to run exactly this code once, then tell me the last line it printed:\nimport time; time.sleep(25)\nfor i in range(1, 30001): print(i, i + 7)"


def disk(st):
    root = st.home / "sandbox"; r = {}
    for d in sorted(root.glob("*")) if root.exists() else []:
        if d.is_dir():
            for f in sorted(d.rglob("*")):
                if f.is_file() and f.name != ".unsloth_sandbox": r[f"{d.name}/{f.relative_to(d).as_posix()}"] = f.stat().st_size
    return r


async def send(page, st, text, limit=300):
    box = page.get_by_role("textbox", name="Message input").first
    await box.click(); await box.fill(text); await box.press("Enter")
    return await wait_done(page, time.time(), limit, quiet_s=5) if limit else None


async def turn_on(page):
    b = page.get_by_role("button", name="Turn on temporary chat").first
    if await b.count(): await b.click(); await page.wait_for_timeout(700)


async def new_chat(page):
    await page.get_by_role("button", name="New chat", exact=True).or_(page.get_by_role("link", name="New chat", exact=True)).first.click(); await page.wait_for_timeout(1500)


async def temp_chat(page, st, texts=(LONG,)):
    """A new temporary chat with a long tool result; returns the files it left."""
    await new_chat(page); await turn_on(page); before = disk(st)
    for t in texts:
        for _ in range(3):
            await send(page, st, t)
            if len(new := {k: v for k, v in disk(st).items() if k not in before}) >= texts.index(t) + 1: break
    return new


async def temp_outputs(pw, st, sc, tag):
    """Rows: name -> files of that chat before and after."""
    rows, notes, forms_ = {}, {}, {}
    st.api("PUT", "/api/chat/settings", {"codeToolsEnabled": True, "toolsEnabled": False, "reasoningEnabled": False, "permissionMode": "off", "autoTitle": False})
    br, page = await open_page(pw, st, {"unsloth_chat_code_tools_enabled": "true"}, "/chat", 1200, 900); ctx = page.context

    async def after(name, had, wait=4, also=""):
        await asyncio.sleep(wait); now = disk(st); rows[name + also] = {"before": had, "after": {k: now[k] for k in had if k in now}}; log(tag, name + also, json.dumps(rows[name + also]))

    async def fresh():
        p = await ctx.new_page(); await p.goto(st.base + "/chat", wait_until="domcontentloaded")
        await p.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await p.wait_for_timeout(3000); await dismiss(p); return p

    async def row(name, run):
        nonlocal page
        try: await run()
        except Exception as e:
            notes[name + " error"] = repr(e)[:400]; log(tag, name, repr(e)[:400])
            try: await page.screenshot(path=str(OUT / f"{tag}_{re.sub('[^a-z]', '_', name)}.png"))
            except Exception: pass
            page = await fresh()

    async def r_new():
        had = await temp_chat(page, st); await page.screenshot(path=str(OUT / f"{tag}_chat.png")); await after("still open", had, 20); await new_chat(page); await after("new chat", had)

    async def r_reload():
        had = await temp_chat(page, st); await page.reload(wait_until="domcontentloaded"); await page.wait_for_timeout(3000); await after("page reloaded", had)

    async def r_close():
        nonlocal page
        had = await temp_chat(page, st); await page.close(run_before_unload=True); await after("page closed", had); page = await fresh(); await after("page closed", had, 3, ", next start")

    async def r_crash():
        nonlocal page
        had = await temp_chat(page, st)
        try: await page.goto("chrome://crash", timeout=5000)
        except Exception: pass
        await after("page crashed", had); await page.close(); page = await fresh(); await after("page crashed", had, 3, ", next start")

    async def r_window():
        had = await temp_chat(page, st); second = await fresh(); await after("open in another window, second window started", had); await new_chat(second); await new_chat(second); await after("open in another window, new chat in the second", had); await second.close(); await after("open in another window, second closed", had); await new_chat(page); await after("open in another window, then new chat in the first", had)

    async def r_switch():
        had = await temp_chat(page, st); await page.get_by_text("Saved example").first.click(); await page.wait_for_timeout(2500); await after("switched to a saved chat", had)
        urls = [page.url]; await page.go_back(); await page.wait_for_timeout(3000); urls.append(page.url); notes["back"] = {"urls": urls, "shows the temporary chat": "30001" in await page.locator("body").inner_text(), "messages": await page.locator("[data-role=user]").count()}; await page.screenshot(path=str(OUT / f"{tag}_back.png")); await after("switched to a saved chat, back", had, 1)
        await new_chat(page); await after("switched, back, new chat", had)

    async def r_off():
        had = await temp_chat(page, st); await page.get_by_role("button", name="Turn off temporary chat").first.click(); await page.wait_for_timeout(1500); await after("temporary chat turned off", had)

    def forms(form, end):
        """A temporary chat opened in one way, a switch to the saved chat, Back, then one end; what is visible and what is on disk at each step."""
        async def run():
            nonlocal page
            await page.close(); page = await fresh()
            if form != "page start": await new_chat(page)
            await turn_on(page); before = disk(st)
            for _ in range(3):
                await send(page, st, LONG); had = {k: v for k, v in disk(st).items() if k not in before}
                if had: break
            if form == "new chat, other page visited":
                await page.get_by_text("Model hub", exact=True).first.click(); await page.wait_for_timeout(2500); await page.go_back(); await page.wait_for_timeout(2500)
            steps = []

            async def step(name):
                await page.wait_for_timeout(3000); shown = await page.locator("[data-role=user]").filter(has_text="30001").count()
                steps.append([name, {"chat on screen": bool(shown), "files": sum(k in had for k in disk(st))}])
            await step("open"); await page.get_by_text("Saved example").first.click(); await step("switched to a saved chat")
            if end != "close": await page.go_back(); await step("Back")
            if end == "again": await page.get_by_text("Saved example").first.click(); await step("switched again"); await page.go_back(); await step("Back again")
            if end in ("new", "again"): await new_chat(page); await step("New chat"); await page.go_back(); await step("Back after New chat")
            else:
                await page.close(run_before_unload=True); await asyncio.sleep(4); steps.append(["page closed", {"files": sum(k in had for k in disk(st))}]); page = await fresh()
            forms_[f"{form} / {end}"] = {"had": len(had), "steps": steps}; log(tag, form, end, json.dumps(steps))
        return run

    async def r_saved():
        had = await temp_chat(page, st, (LONG,)); await page.locator('button[aria-label="Chat options"]:not(.sidebar-row-action)').first.click(); await page.wait_for_timeout(500)
        await page.get_by_role("menuitem").filter(has_text=re.compile("Save", re.I)).first.click(); await page.wait_for_timeout(1500)
        ok = page.get_by_role("dialog").get_by_role("button", name=re.compile("Save", re.I)).or_(page.get_by_role("alertdialog").get_by_role("button", name=re.compile("Save", re.I)))
        if await ok.count(): await ok.last.click(); await page.wait_for_timeout(3000)
        notes["saved toast"] = [await t.inner_text() for t in await page.locator("[data-sonner-toast]").all()]
        await new_chat(page); await after("turned into a saved chat, new chat", had); await page.reload(); await page.wait_for_timeout(3000); await after("turned into a saved chat, page reloaded", had)

    async def r_files():
        had = await temp_chat(page, st, (LONG, CSV)); await new_chat(page); await after("also wrote report.csv, new chat", had)

    async def r_running():
        await new_chat(page); await turn_on(page); before = disk(st); await send(page, st, SLOW, 0); await page.wait_for_timeout(8000); await new_chat(page); t = time.time(); seen = {}; log_ = []
        while time.time() - t < 150:
            now = {k: v for k, v in disk(st).items() if k not in before}
            if not log_ or log_[-1][1] != len(now): log_.append((round(time.time() - t), len(now)))
            seen.update(now); await asyncio.sleep(1)
        notes["left while the tool ran: seconds after leaving, files"] = log_; await after("left while the tool ran, output written later", seen, 0)

    async def r_kept():
        await new_chat(page); before = disk(st); await send(page, st, LONG); had = {k: v for k, v in disk(st).items() if k not in before}; await new_chat(page); await after("a saved chat, new chat", had); await page.reload(); await page.wait_for_timeout(3000); await after("a saved chat, page reloaded", had)

    try:
        tid = new_thread(st, "Saved example"); now = int(time.time() * 1000)
        for i, (role, words) in enumerate((("user", "Hello"), ("assistant", "Hello! How can I help?"))):
            st.api("PUT", f"/api/chat/threads/{tid}/messages/{tid}-{i}", dict(id=f"{tid}-{i}", threadId=tid, parentId=f"{tid}-{i - 1}" if i else None, role=role, content=[{"type": "text", "text": words}], createdAt=now + i))
        for name, run in (("new chat", r_new), ("reload", r_reload), ("close", r_close), ("window", r_window), ("switch", r_switch), ("off", r_off), *((f"{f} {e}", forms(f, e)) for f in ("page start", "new chat", "new chat, other page visited") for e in ("new", "again", "close", "back, close")), ("saved", r_saved), ("files", r_files), ("running", r_running), ("kept", r_kept), ("crash", r_crash)):
            await row(name, run)
    finally:
        await br.close()
    left = lambda n: rows.get(n, {}).get("after")
    return {"right": left("new chat") == {}, "rows": rows, "forms": forms_, **notes}


INJECT = {"New": (r"async switchToNewThread\(\)\s*\{", "__failNew"), "": (r"async switchToThread\([^)]*\)\s*\{", "__failOld")}


async def review_fixes(pw, st, sc, tag):
    """The three faults the review found, in the app. Switches are made to fail by an error put into the page's own script."""
    st.api("PUT", "/api/chat/settings", {"codeToolsEnabled": True, "toolsEnabled": False, "reasoningEnabled": False, "permissionMode": "off", "autoTitle": False})
    br, page = await open_page(pw, st, {"unsloth_chat_code_tools_enabled": "true"}, "/chat", 1200, 900); ctx = page.context; r, hits = {}, {"New": 0, "": 0}

    async def patched(route):
        got = await route.fetch(); body = await got.text()
        for k, (rx, flag_) in INJECT.items():
            body, n = re.subn(rx, lambda m: f"{m.group(0)}if(window.{flag_})throw new Error('switch failed (test)');", body); hits[k] += n
        await route.fulfill(status=got.status, headers={k: v for k, v in got.headers.items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")}, body=body)

    async def fresh():
        p = await ctx.new_page(); await p.goto(st.base + "/chat", wait_until="domcontentloaded")
        await p.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await p.wait_for_timeout(3000); await dismiss(p); return p

    async def look(p, had): return {"chat on screen": bool(await p.locator("[data-role=user]").filter(has_text="30001").count()), "files": sum(k in had for k in disk(st))}

    async def watch(before, t, limit):
        out = []
        while time.time() - t < limit:
            n = sum(k not in before and ".unsloth_tool_output" in k for k in disk(st))
            if not out or out[-1][1] != n: out.append([round(time.time() - t), n])
            await asyncio.sleep(1)
        return out

    async def leave(how):
        nonlocal page
        await new_chat(page); await turn_on(page); before = disk(st); await send(page, st, SLOW, 0); await page.wait_for_timeout(9000); t = time.time()
        if how == "reload": await page.reload(wait_until="domcontentloaded")
        else: await page.close(run_before_unload=True); await asyncio.sleep(3); page = await fresh()
        r[f"{how} while a tool runs: seconds after, saved outputs"] = await watch(before, t, 260); log(tag, how, r[f"{how} while a tool runs: seconds after, saved outputs"])

    async def failing(kind):
        had = await temp_chat(page, st); flag_ = INJECT[kind][1]; s = [["open", await look(page, had)]]; await page.evaluate(f"window.{flag_} = true")
        await (new_chat(page) if kind else page.get_by_text("Saved example").first.click()); await page.wait_for_timeout(4000); s.append(["switch failed", await look(page, had)]); await page.screenshot(path=str(OUT / f"{tag}_failed{kind}.png"))
        await page.evaluate(f"window.{flag_} = false"); await new_chat(page); await page.wait_for_timeout(3000); s.append(["New chat works again", await look(page, had)]); r[f"failed {'New chat' if kind else 'switch to a saved chat'}"] = s; log(tag, kind or "saved", s)

    async def row(name, run):
        nonlocal page
        try: await run
        except Exception as e:
            r[name + " error"] = repr(e)[:400]; log(tag, name, repr(e)[:400]); page = await fresh()
    try:
        await row("reload", leave("reload")); await row("close", leave("close"))
        tid = new_thread(st, "Saved example"); now = int(time.time() * 1000)
        for i, (role, words) in enumerate((("user", "Hello"), ("assistant", "Hello! How can I help?"))):
            st.api("PUT", f"/api/chat/threads/{tid}/messages/{tid}-{i}", dict(id=f"{tid}-{i}", threadId=tid, parentId=f"{tid}-{i - 1}" if i else None, role=role, content=[{"type": "text", "text": words}], createdAt=now + i))
        await ctx.route(re.compile(r"/assets/.*\.js"), patched); await page.close(); page = await fresh(); r["places patched"] = dict(hits)
        await row("New", failing("New")); await row("switch", failing(""))
    finally:
        await br.close()
    return {"right": True, **r}


async def waits(pw, st, sc, tag):
    """The backend of this build alone, no model: how long tool calls wait for a cleaning."""
    import subprocess; from pathlib import Path
    tree = Path(st.home).parent / "trees" / st.name
    p = subprocess.run([str(st.home / "unsloth_studio/bin/python"), str(Path(__file__).parent / "wait_tools.py"), str(tree)], capture_output=True, text=True, timeout=900)
    log(tag, p.stdout[-3500:]); return {"right": "MEASURED" in p.stdout, "out": p.stdout[-4000:], "err": p.stderr[-800:]}


async def early(pw, st, sc, tag):
    """New chat right after sending: the reply has not reached the server when the page asks for the cleaning."""
    st.api("PUT", "/api/chat/settings", {"codeToolsEnabled": True, "toolsEnabled": False, "reasoningEnabled": False, "permissionMode": "off", "autoTitle": False})
    br, page = await open_page(pw, st, {"unsloth_chat_code_tools_enabled": "true"}, "/chat", 1200, 900); ctx = page.context; r = {}

    async def one(name, prepare):
        nonlocal page
        asks, posts = [], []; before = disk(st); t = [0]
        page.on("request", lambda q: (asks if "temporary/ended" in q.url else posts).append(round(time.time() - t[0], 1)) if q.method == "POST" and ("temporary/ended" in q.url or "completions" in q.url or q.url.split("?")[0].endswith("/chat-runs")) else None)
        await new_chat(page); await turn_on(page); await prepare(); t[0] = time.time()
        box = page.get_by_role("textbox", name="Message input").first
        await box.click(); await box.fill(LONG); await box.press("Enter"); await page.wait_for_timeout(1500); await page.screenshot(path=str(OUT / f"{tag}_{name[:8].strip()}.png")); await new_chat(page); out = []; left = round(time.time() - t[0], 1)
        while time.time() - t[0] < 200:
            n = sum(k not in before and ".unsloth_tool_output" in k for k in disk(st))
            if not out or out[-1][1] != n: out.append([round(time.time() - t[0]), n])
            await asyncio.sleep(0.5)
        await page.close(run_before_unload=True); await asyncio.sleep(5); end = sum(k not in before and ".unsloth_tool_output" in k for k in disk(st))
        page = await ctx.new_page(); await page.goto(st.base + "/chat", wait_until="domcontentloaded"); await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(5000); await dismiss(page)
        r[name] = {"left after s": left, "seconds after sending, saved outputs": out, "reply requests at s": posts, "cleaning asked at s": asks, "page closed": end, "next start": sum(k not in before and ".unsloth_tool_output" in k for k in disk(st))}; log(tag, name, json.dumps(r[name]))

    async def unload(): st.api("POST", "/api/inference/unload", {"model_path": st.status["active_model"]}); await page.wait_for_timeout(4000)

    async def slow():
        async def hold(route): await asyncio.sleep(8); await route.continue_()
        await page.route(re.compile(r"(chat/completions|/chat-runs)$"), hold)
    try:
        for name, prep in (("slow connection", slow), ("model not loaded", unload)):
            try: await one(name, prep)
            except Exception as e: r[name + " error"] = repr(e)[:400]; log(tag, name, repr(e)[:400])
    finally:
        await br.close(); st.loaded = None
    return {"right": all(v.get("next start") == 0 for v in r.values() if isinstance(v, dict)), **r}
