"""Scenes that are not a plain chat: the app while the server is busy."""
import asyncio, json, random, re, time, urllib.request, uuid
from pathlib import Path
from drive import OUT, log, new_thread, open_page, parts_text


def upload(st, path, name, data):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: text/plain\r\n\r\n').encode() + data + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(st.base + path, body, {"Content-Type": f"multipart/form-data; boundary={b}", "Authorization": f"Bearer {st.tok}"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())


def words(n, seed):
    r = random.Random(seed); v = "harbour lamp keeper river stone market window letter winter garden boat engine paper cloud bridge wheat signal copper forest candle ladder island kettle mirror orchard railway storm tower valley wagon".split()
    return "\n\n".join(" ".join(" ".join(r.choice(v) for _ in range(r.randint(8, 14))).capitalize() + "." for _ in range(6)) for _ in range(n))


async def pulse(st, rec, stop):
    """How long the server leaves a small request without an answer."""
    def ask():
        t = time.time()
        try:
            urllib.request.urlopen(st.base + "/api/health", timeout=600).read()
        except Exception as e:
            rec.setdefault("health_errors", []).append(repr(e)[:80])
        return time.time() - t
    while not stop.is_set():
        rec["longest_silence_s"] = round(max(rec.get("longest_silence_s", 0), await asyncio.to_thread(ask)), 1); await asyncio.sleep(0.5)


async def ask_and_wait(page, prompt, want, limit, tag, shot_at):
    """Type, send, picture at shot_at seconds, then wait for the answer. Returns seconds until `want` stood in the reply."""
    box = page.get_by_role("textbox", name="Message input").first
    await box.click(); await box.fill(prompt); await box.press("Enter"); t = time.time(); shot = False; got = None
    while time.time() - t < limit and not (got and shot):
        rep = page.locator("[data-role=assistant]")
        if got is None and await rep.count() and re.search(want, await rep.last.inner_text()):
            got = round(time.time() - t, 1)
        if not shot and time.time() - t >= shot_at:
            await page.screenshot(path=str(OUT / f"{tag}_at{shot_at}s.png")); shot = True
        await page.wait_for_timeout(150)
    await page.screenshot(path=str(OUT / f"{tag}_end.png"))
    return got


async def freeze_file(pw, st, sc, tag):
    """One window attaches an RTF file with a long run of spaces, another one asks a short question."""
    rtf = OUT / "price-list.rtf"; rtf.write_bytes(rb"{\rtf1\ansi Price list 2026" + b" " * sc["spaces"] + rb"page 1\par Apples 1.20\par Pears 1.40\par}")
    a, b = new_thread(st, "Price list"), new_thread(st, "Short question"); rec = {}; stop = asyncio.Event()
    b1, p1 = await open_page(pw, st, {}, f"/chat?thread={a}"); b2, p2 = await open_page(pw, st, {}, f"/chat?thread={b}")
    task = asyncio.create_task(pulse(st, rec, stop))
    try:
        await p1.get_by_role("button", name="Tools and attachments").first.click(); await p1.wait_for_timeout(500)
        await p1.get_by_role("menuitem").filter(has_text="Chat with files").first.click(); await p1.wait_for_timeout(700)
        up = asyncio.create_task(asyncio.to_thread(upload, st, f"/api/rag/threads/{a}/documents", "price-list.rtf", rtf.read_bytes())); await p1.wait_for_timeout(1500)
        rec["answer_after_s"] = await ask_and_wait(p2, "What is the capital of France? One word.", "Paris", sc.get("limit_s", 400), tag, sc["shot_at"])
        await up; rec["files"] = await asyncio.to_thread(_docs, st, a)
        await p1.screenshot(path=str(OUT / f"{tag}_file.png")); rec["file_chat"] = (await p1.locator("body").inner_text())[-400:]
    finally:
        stop.set(); await b1.close(); await b2.close()
    await asyncio.wait_for(task, 700)
    return {"right": bool(rec["answer_after_s"]) and rec["answer_after_s"] < 10, **rec}


async def busy_tools(pw, st, sc, tag):
    """Files are being indexed while the model runs commands."""
    rec = {}; stop = asyncio.Event(); a, b = new_thread(st, "Handbook"), new_thread(st, "Clock")
    for k in range(sc["files_n"]):
        upload(st, f"/api/rag/threads/{a}/documents", f"handbook-{k + 1}.txt", words(sc["paragraphs"], k + int(time.time()) % 100000).encode())
    await asyncio.sleep(sc.get("head_start_s", 0))
    br, page = await open_page(pw, st, {"unsloth_chat_code_tools_enabled": "true"}, f"/chat?thread={b}"); task = asyncio.create_task(pulse(st, rec, stop))
    try:
        rec["answer_after_s"] = await ask_and_wait(page, sc["prompt"], sc["want"], sc["limit_s"], tag, sc["shot_at"])
        await page.wait_for_timeout(1000); await page.screenshot(path=str(OUT / f"{tag}_last.png"))
        t = await asyncio.to_thread(lambda: _docs(st, a)); rec["files"] = t
    finally:
        stop.set(); await br.close()
    try:
        await asyncio.wait_for(task, 30)
    except asyncio.TimeoutError:
        rec["longest_silence_s"] = f"over {sc['limit_s']}"; st.stop(); st.dead = True
    return {"right": bool(rec["answer_after_s"]) and rec["answer_after_s"] < sc["limit_s"], **rec}


def _docs(st, tid):
    try:
        r = urllib.request.Request(st.base + f"/api/rag/threads/{tid}/documents", headers={"Authorization": f"Bearer {st.tok}"})
        return [(d.get("status"), d.get("progress"), d.get("chunkCount") or d.get("num_chunks")) for d in json.loads(urllib.request.urlopen(r, timeout=15).read())["documents"]]
    except Exception as e:
        return repr(e)[:100]


async def index_time(pw, st, sc, tag):
    """A long text file is added to a chat; the files panel shows how far it is."""
    a = new_thread(st, "Handbook"); br, page = await open_page(pw, st, {}, f"/chat?thread={a}"); rec = {"chunks": None}
    try:
        warm = new_thread(st, "Warm"); upload(st, f"/api/rag/threads/{warm}/documents", "warm.txt", words(4, 99 + int(time.time())).encode())
        for _ in range(240):
            d = _docs(st, warm)
            if isinstance(d, list) and d and d[0][0] == "completed": break
            await asyncio.sleep(1)
        data = words(sc["paragraphs"], int(time.time())).encode(); t = time.time(); upload(st, f"/api/rag/threads/{a}/documents", "handbook.txt", data); ready = {}

        async def watch():
            while "s" not in ready and time.time() - t < sc["limit_s"]:
                d = await asyncio.to_thread(_docs, st, a)
                if isinstance(d, list) and d and d[0][0] in ("completed", "failed"): ready.update(s=round(time.time() - t, 1), status=d[0][0])
                await asyncio.sleep(0.2)
        clock = asyncio.create_task(watch()); await page.reload(); await page.wait_for_timeout(2500)
        await page.get_by_role("button", name="Tools and attachments").first.click(); await page.wait_for_timeout(500)
        await page.get_by_role("menuitem").filter(has_text="Chat with files").first.click(); await page.wait_for_timeout(500); rec["panel"] = await page.get_by_text("(RAG)").count()
        shots = list(sc["shots"]); done = None
        while time.time() - t < sc["limit_s"] and (done is None or shots):
            d = _docs(st, a)
            if done is None and isinstance(d, list) and d and d[0][0] in ("completed", "failed"):
                done = round(time.time() - t, 1); rec["docs"] = d; await page.wait_for_timeout(700); await page.screenshot(path=str(OUT / f"{tag}_done.png"))
            if shots and time.time() - t >= shots[0]:
                rec.setdefault("at", {})[shots[0]] = d; await page.screenshot(path=str(OUT / f"{tag}_at{shots.pop(0)}s.png"))
            await page.wait_for_timeout(400)
        await clock; rec.update(ready_after_s=ready.get("s"), status=ready.get("status"))
    finally:
        await br.close()
    return {"right": bool(done), "bytes": len(data), **rec}


async def card(pw, st, sc, tag):
    """A saved chat with a recorded tool result, opened in the app."""
    tid = new_thread(st, sc["title"]); now = int(time.time() * 1000)
    res = sc["results"]["BEFORE" if "_BEFORE_" in tag else "AFTER"]; args = sc["args"]
    m1, m2 = "u-" + tid, "a-" + tid; msgs = [(m1, None, "user", [{"type": "text", "text": sc["prompt"]}]),
            (m2, m1, "assistant", [{"type": "tool-call", "toolCallId": "call_1", "toolName": sc["tool"], "args": args, "argsText": json.dumps(args), "result": res}])]
    for i, (mid, parent, role, content) in enumerate(msgs):
        st.api("PUT", f"/api/chat/threads/{tid}/messages/{mid}", dict(id=mid, threadId=tid, parentId=parent, role=role, content=content, createdAt=now + i))
    br, page = await open_page(pw, st, {"unsloth_chat_preferences": json.dumps({"state": {"toolVisibility": "expanded"}, "version": 1})}, f"/chat?thread={tid}", 1100, 760)
    try:
        await page.locator("[data-role=assistant]").first.wait_for(timeout=30000); await page.wait_for_timeout(2500); await page.screenshot(path=str(OUT / f"{tag}_bottom.png"))
        await page.locator("[data-role=assistant]").first.screenshot(path=str(OUT / f"{tag}_reply.png")); await page.locator("[data-role=user]").first.screenshot(path=str(OUT / f"{tag}_user.png"))
        return {"right": None, "shown": (await page.locator("[data-role=assistant]").first.inner_text())[:600]}
    finally:
        await br.close()


WATCH = ("create-image-download-dialog", "sidebar-mark")


async def lazy(pw, st, sc, tag):
    """The hidden part of the root page does not load at the start: does the app stand? sc["abort"]: how many requests for it fail."""
    tid = new_thread(st, "Hello"); rec = {"requests": 0, "aborted": 0, "console": []}
    st.api("PUT", "/api/chat/settings", {"codeToolsEnabled": False, "toolsEnabled": False, "reasoningEnabled": False, "permissionMode": "off", "autoTitle": False})
    br = await pw.chromium.launch(); ctx = await br.new_context(viewport={"width": 1100, "height": 760}, device_scale_factor=1.5)
    await ctx.add_init_script(f"(()=>{{const s={json.dumps({'unsloth_auth_token': st.tok, 'unsloth_auth_refresh_token': st.refresh})};for(const k in s)localStorage.setItem(k,s[k])}})()")
    page = await ctx.new_page(); page.on("console", lambda m: rec["console"].append(m.text[:200]) if m.type == "error" else None)

    # sc["abort"]: {start of the file name: how many of its requests fail}
    rec.update(requests={k: 0 for k in WATCH}, aborted={k: 0 for k in WATCH}, page_loads=0)
    page.on("request", lambda r: rec.__setitem__("page_loads", rec["page_loads"] + 1) if r.is_navigation_request() and r.frame == page.main_frame else None)

    async def gate(route):
        name = next(k for k in WATCH if f"/assets/{k}" in route.request.url); rec["requests"][name] += 1
        if rec["aborted"][name] < sc["abort"].get(name, 0) or name in sc.get("drop", []) and rec["page_loads"] <= 1:
            rec["aborted"][name] += 1; await route.abort("failed")
        else:
            await route.continue_()
    await page.route(re.compile(r"/assets/(" + "|".join(WATCH) + r")[^/]*\.js"), gate)

    async def body():
        return await page.locator("body").inner_text()
    shot = lambda n: page.screenshot(path=str(OUT / f"{tag}_{n}.png"))
    try:
        await page.goto(st.base + f"/chat?thread={tid}", wait_until="domcontentloaded"); await page.wait_for_timeout(10000); await shot("start")
        text = await body(); rec["crash"] = "Something went wrong" in text; rec["start_text"] = text[:300]
        box = page.get_by_role("textbox", name="Message input").first; rec["composer"] = bool(await box.count())
        if rec["composer"] and not rec["crash"]:
            rec["answer_after_s"] = await ask_and_wait(page, "Say hello in one short sentence.", r"\w", 90, tag, 5); await page.wait_for_timeout(2500); await shot("answer")
            try:
                await page.get_by_role("button", name="Tools and attachments").first.click(timeout=8000); await page.wait_for_timeout(700)
                await page.get_by_role("menuitem").filter(has_text="Create image").first.click(timeout=8000); await page.wait_for_timeout(4000); await shot("picker")
                rec["picker"] = (await body())[-700:]
                items = page.get_by_role("menuitem"); names = [(await items.nth(k).inner_text())[:80] for k in range(await items.count())]; rec["rows"] = names[:14]
                at = next(k for k, x in enumerate(names) if x.strip() and not x.strip().startswith("Images")); await items.nth(at).click(timeout=8000); await page.wait_for_timeout(12000); await shot("pick")
                if not await page.get_by_role("dialog").filter(has_text=re.compile("ownload")).count():
                    q = page.get_by_role("menuitem").filter(has_text=re.compile(r"\b(Q\d|BF16|F16|\d+(\.\d+)? ?GB)", re.I)); rec["quants"] = await q.count()
                    if rec["quants"]:
                        await q.first.click(timeout=8000); await page.wait_for_timeout(7000); await shot("pick2")
                rec["dialogs"] = [(await d.inner_text())[:500] for d in await page.get_by_role("dialog").all()]
                rec["download_dialog"] = any("ownload" in d for d in rec["dialogs"])
            except Exception as e:
                rec["create_image_error"] = repr(e)[:300]; await shot("create_error")
        else:
            await page.wait_for_timeout(8000); rec["crash_later"] = "Something went wrong" in await body()
            show = page.get_by_role("button", name="Show Error")
            if await show.count():
                await show.click(); await page.wait_for_timeout(500)
            await shot("later")
        return {"right": not rec["crash"] and bool(rec.get("answer_after_s")), "reloads": rec["page_loads"] - 1, **rec}
    finally:
        await br.close()


async def sweep(pw, st, sc, tag):
    """Every script file of a normal start is missing for good once: what is left of the page?"""
    tid = new_thread(st, "Hello"); st.api("PUT", "/api/chat/settings", {"autoTitle": False}); br = await pw.chromium.launch()
    seed = json.dumps({"unsloth_auth_token": st.tok, "unsloth_auth_refresh_token": st.refresh}); name = lambda u: u.split("/assets/")[1].split("?")[0]
    js = lambda u: "/assets/" in u and u.split("?")[0].endswith(".js")

    async def load(path, gone):
        ctx = await br.new_context(viewport={"width": 1100, "height": 760}); seen, loads, crash = [], [0], False
        await ctx.add_init_script(f"(()=>{{const s={seed};for(const k in s)localStorage.setItem(k,s[k])}})()")
        page = await ctx.new_page(); hits = [0]

        def req(r):
            if r.is_navigation_request() and r.frame == page.main_frame: loads[0] += 1
            if js(r.url): seen.append(name(r.url)); hits[0] += name(r.url) == gone
        page.on("request", req)
        if gone: await page.route(lambda u: js(u) and name(u) == gone, lambda r: r.abort("failed"))
        try:
            await page.goto(st.base + path, wait_until="domcontentloaded", timeout=60_000); ok = 0; t = time.time(); text = ""
            while time.time() - t < 25 and ok < 6:
                await page.wait_for_timeout(700)
                try:
                    text = await page.locator("body").inner_text(timeout=3000); box = await page.get_by_role("textbox", name="Message input").count()
                except Exception:
                    continue
                crash = "Something went wrong" in text; ok = ok + 1 if box and not crash else 0
                if crash and time.time() - t > 10: break
            state = "works" if ok >= 6 else "crash" if crash else "blank" if not text.strip() else "other"; named = ""
            if crash:
                b = page.get_by_role("button", name="Show Error")
                if await b.count(): await b.click(); await page.wait_for_timeout(300)
                named = (await page.locator("body").inner_text())[:400]
            elif state == "other": named = text[:300]
            return {"file": gone, "path": path, "state": state, "reloads": loads[0] - 1, "requests": hits[0], "named": named, "seen": seen}
        finally:
            await ctx.close()
    try:
        done, rows, paths = set(), [], {}
        for path in (f"/chat?thread={tid}", "/chat", "/"):
            a, b = await load(path, None), await load(path, None); files = sorted(set(a["seen"]) | set(b["seen"])); paths[path.split("?")[0] + ("?thread" if "?" in path else "")] = [a["state"], len(files)]
            todo = [f for f in files if f not in done]; done |= set(todo); sem = asyncio.Semaphore(sc["parallel"])

            async def one(f):
                async with sem:
                    try:
                        r = await load(path, f)
                        if r["state"] != "works": r = {**await load(path, f), "first": r["state"]}  # a second look: the machine is shared
                    except Exception as e:
                        r = {"file": f, "path": path, "state": "error", "named": repr(e)[:200]}
                    r.pop("seen", None); return r
            rows += await asyncio.gather(*[one(f) for f in todo]); (OUT / f"{tag}_sweep.json").write_text(json.dumps(rows, indent=1)); log("sweep", path, len(todo))
        n = {k: sum(r["state"] == k for r in rows) for k in ("works", "crash", "blank", "other", "error")}
        return {"right": n["crash"] == 0, "normal": paths, "files": len(rows), "states": n, "not_working": [[r["file"], r["state"], r.get("reloads"), r["named"][:160]] for r in rows if r["state"] != "works"][:60]}
    finally:
        await br.close()


async def boot_page(br, st, path, gone, times, watch_s, tag=None, slow=0, first=False):
    """Load a page while every request whose file name starts with `gone` fails `times` times (first: all of the first load); look for watch_s seconds."""
    ctx = await br.new_context(viewport={"width": 1100, "height": 760}); rec = {"requests": 0, "lost": 0, "loads": 0}; assets = set()
    seed = json.dumps({"unsloth_auth_token": st.tok, "unsloth_auth_refresh_token": st.refresh})
    await ctx.add_init_script(f"(()=>{{const s={seed};for(const k in s)localStorage.setItem(k,s[k])}})()")
    page = await ctx.new_page()

    def req(r):
        if r.is_navigation_request() and r.frame == page.main_frame: rec["loads"] += 1
        if "/assets/" in r.url: assets.add(r.url.split("/assets/")[1].split("?")[0])
    page.on("request", req)

    async def gate(route):
        rec["requests"] += 1
        if rec["loads"] <= 1 if first else rec["lost"] < times:
            rec["lost"] += 1; await route.abort("failed")
        else:
            await route.continue_()
    if gone: await page.route(lambda u: "/assets/" in u and u.split("/assets/")[1].startswith(gone), gate)
    if slow:
        async def late(route):
            if rec["loads"] > 1: await asyncio.sleep(slow)
            await route.continue_()
        await page.route(lambda u: u.split("?")[0].endswith("/chat"), late)
    await page.goto(st.base + path, wait_until="domcontentloaded", timeout=60_000); t = time.time(); ok_at = None; box = 0; text = ""
    while time.time() - t < watch_s:
        await page.wait_for_timeout(700)
        try:
            box = await page.get_by_role("textbox", name="Message input").count(); text = await page.locator("body").inner_text(timeout=3000)
        except Exception:
            continue
        if box and ok_at is None: ok_at = round(time.time() - t, 1)
    try:
        style = await page.evaluate("[document.styleSheets.length, getComputedStyle(document.body).fontFamily.slice(0, 40)]")
    except Exception as e:
        style = repr(e)[:80]
    if tag: await page.screenshot(path=str(OUT / f"{tag}.png"))
    rec.update(reloads=rec["loads"] - 1, usable=bool(box) and "Something went wrong" not in text, usable_after_s=ok_at, style=style,
               state="works" if box else "crash" if "Something went wrong" in text else "blank" if not text.strip() else "shell")
    return page, ctx, rec, assets


async def boot_files(pw, st, sc, tag):
    """Start files lost once or for good."""
    tid = new_thread(st, "Hello"); path = f"/chat?thread={tid}"; br = await pw.chromium.launch(); st.api("PUT", "/api/chat/settings", {"autoTitle": False})
    try:
        page, ctx, normal, assets = await boot_page(br, st, path, None, 0, 12, f"{tag}_normal"); html = await page.content(); await ctx.close()
        entry = re.search(r'<script[^>]+type="module"[^>]+src="/assets/([^"]+)"', html) or re.search(r'src="/assets/([^"]+)"[^>]*type="module"', html); raw = urllib.request.urlopen(st.base + "/chat").read().decode(); css = re.search(r'href="/assets/([^"]+\.css)"', raw)
        rows = [{"file": None, "mode": "normal", **normal}]; stems = [(s, next((a for a in sorted(assets) if a.startswith(s + "-") and a.endswith(".js")), None)) for s in sc["stems"]]
        stems += [("ENTRY", entry and entry[1]), ("CSS", css and css[1])]; sem = asyncio.Semaphore(4)

        async def one(stem, f, times, watch, first=False):
            mode = "first load" if first else "once" if times == 1 else "gone"
            if not f: return {"file": stem, "error": "no such file"}
            async with sem:
                try:
                    _, c, r, _ = await boot_page(br, st, path, f, times, watch, f"{tag}_{stem}_{mode.replace(' ', '_')}", first=first); await c.close()
                    return {"file": stem, "name": f, "mode": mode, **r}
                except Exception as e:
                    return {"file": stem, "name": f, "error": repr(e)[:200]}
        by = dict(stems); rows += await asyncio.gather(*[one(s, f, 0, 20, True) for s, f in stems]); rows += await asyncio.gather(*[one(s, by[s], 1, 20) for s in sc.get("once", [])])
        rows += await asyncio.gather(*[one(s, by[s], 9999, 50) for s in sc["gone"]])
        if sc.get("slow", True): _, c, r, _ = await boot_page(br, st, path, by[sc["gone"][0]], 9999, 115, f"{tag}_slow", slow=33); await c.close(); rows.append({"file": sc["gone"][0], "mode": "gone, reload takes 33 s", **r})
        return {"right": all(r.get("usable") for r in rows if not str(r.get("mode")).startswith("gone")), "rows": rows}
    finally:
        await br.close()


async def boot_dialog(pw, st, sc, tag):
    """The file of the task dialog is missing for good when the dialog is opened from a chat's menu."""
    tid = new_thread(st, "Hello"); br = await pw.chromium.launch()
    try:
        page, ctx, rec, known = await boot_page(br, st, f"/chat?thread={tid}", None, 0, sc["after_s"]); loads = {"n": 0}; lost = []; on = {"v": False}

        async def gate(route):
            name = route.request.url.split("/assets/")[1].split("?")[0]
            if on["v"] and name not in known0: lost.append(name); await route.abort("failed")
            else: await route.continue_()
        page.on("request", lambda r: loads.__setitem__("n", loads["n"] + 1) if r.is_navigation_request() and r.frame == page.main_frame else None)
        asked = []; page.on("request", lambda r: asked.append(r.url.split("/assets/")[1]) if "/assets/" in r.url and r.url.split("/assets/")[1] not in asked else None)
        if sc.get("draft", True): await page.get_by_role("textbox", name="Message input").first.fill("A draft I am writing")
        row = page.locator('a[href*="' + tid + '"], [data-thread-id="' + tid + '"], button:has-text("Hello")').first
        await row.click(button="right"); await page.wait_for_timeout(700); item = page.get_by_role("menuitem").filter(has_text="Add scheduled task")
        if not await item.count():
            await page.keyboard.press("Escape"); await row.hover(); await page.locator('button[aria-label*="ore"], button[aria-label*="ptions"]').first.click(); await page.wait_for_timeout(700)
        await page.screenshot(path=str(OUT / f"{tag}_menu.png")); await page.get_by_role("menuitem", name="More", exact=True).last.click(timeout=8000); await page.wait_for_timeout(900); await page.screenshot(path=str(OUT / f"{tag}_menu2.png"))
        known0 = set(known); on["v"] = bool(sc.get("lose")); await page.route(re.compile(r"/assets/[^?]+\.js"), gate)
        await item.first.click(timeout=8000); await page.wait_for_timeout(6000); await page.screenshot(path=str(OUT / f"{tag}_opened.png"))
        text = await page.locator("body").inner_text(); box = page.get_by_role("textbox", name="Message input")
        return {"right": "Something went wrong" not in text, "crash": "Something went wrong" in text, "composer": await box.count(), "draft": (await box.first.input_value() if await box.count() else None),
                "dialog": await page.get_by_role("dialog").count(), "reloads_after_click": loads["n"], "asked": asked[-6:], "lost": lost[:8], "text": text[-300:]}
    finally:
        await br.close()


async def imported(pw, st, sc, tag):
    """Import a chat file with the app's own import, open the chat, send a message."""
    listing = lambda: (lambda r: r.get("threads", r) if isinstance(r, dict) else r)(st.api("GET", "/api/chat/threads"))
    old = {t["id"] for t in listing()}; br, page = await open_page(pw, st, {}, "/chat", 1100, 900)
    try:
        await page.goto(st.base + "/settings", wait_until="domcontentloaded"); await page.wait_for_timeout(3500)
        dlg = page.get_by_role("dialog"); tab = dlg.get_by_text(re.compile(r"^Import\b.*[Ee]xport", re.I)).first; await tab.click(timeout=15_000); await page.wait_for_timeout(2500)
        inp = page.locator("input[type=file][multiple]"); await page.screenshot(path=str(OUT / f"{tag}_import.png"))
        await inp.last.set_input_files(str(Path(__file__).resolve().parent / "chat.json")); await page.wait_for_timeout(3000); await page.screenshot(path=str(OUT / f"{tag}_imported.png"))
        note = [await t.inner_text() for t in await page.locator("[data-sonner-toast]").all()]; new = [t for t in listing() if t["id"] not in old]; assert len(new) == 1, (len(new), note)
        tid = new[0]["id"]; m = st.api("GET", f"/api/chat/threads/{tid}/messages"); m = m.get("messages", m) if isinstance(m, dict) else m; stored = [[x["role"], parts_text(x)] for x in m]
        await page.goto(st.base + f"/chat?thread={tid}", wait_until="domcontentloaded"); box = page.get_by_role("textbox", name="Message input").first; await box.wait_for(state="visible", timeout=60_000); await page.wait_for_timeout(3500)
        from drive import wait_done
        await box.click(); await box.fill(sc["prompt"]); await box.press("Enter"); await page.wait_for_timeout(1500); await wait_done(page, time.time(), 120); await page.wait_for_timeout(1500)
        await page.screenshot(path=str(OUT / f"{tag}_bottom.png")); text = await page.locator("[data-role=assistant]").last.inner_text(); whole = await page.locator("main, body").first.inner_text()
        err = re.search(r"An internal error occurred[^\n]*", whole)
        return {"right": not err and "tom" in text.lower(), "error_shown": err and err[0][:300], "answer": text[:300], "title": new[0].get("title"), "stored": stored, "toasts": note}
    finally:
        await br.close()


async def api_list(pw, st, sc, tag):
    """The same request sent to the API, with no page open: how much of the list comes back, and why does it end?"""
    body = {"model": sc["model"]["model_path"], "stream": True, "messages": [{"role": "user", "content": sc["prompt"]}], "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "enable_thinking": False,
            "enable_tools": True, "enabled_tools": ["python", "terminal", "edit_file"], "permission_mode": "off"}

    def run():
        r = urllib.request.Request(st.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {st.tok}", "Content-Type": "application/json"}); out, why, tools, other = [], [], 0, {}
        with urllib.request.urlopen(r, timeout=sc["limit_s"]) as f:
            for line in f:
                line = line.decode(errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                d = json.loads(line[6:]); c = (d.get("choices") or [{}])[0]; x = c.get("delta") or {}
                if x.get("content"): out.append(x["content"])
                if x.get("tool_calls"): tools += 1
                if c.get("finish_reason"): why.append(c["finish_reason"])
                if not d.get("choices"): other[str(d.get("type") or list(d)[:3])] = other.get(str(d.get("type") or list(d)[:3]), 0) + 1
        return "".join(out), why, tools, other
    t = time.time(); text, why, tools, other = await asyncio.to_thread(run); (OUT / f"{tag}_reply.txt").write_text(text)
    want = {(a, b) for a in range(1, 21) for b in range(1, 21)}; have = {(int(a), int(b)) for a, b, c in re.findall(r"(?m)^\W*(\d+) x (\d+) = (\d+)\s*$", text) if int(a) * int(b) == int(c)}
    return {"right": want <= have, "lines_right": len(want & have), "of": 400, "finish_reason": why, "tool_deltas": tools, "events": other, "seconds": round(time.time() - t, 1), "end": text[-160:]}
