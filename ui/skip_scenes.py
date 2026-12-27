"""Skip on a question of the model, a queued message, and a model that asks again after Skip, on the real page: the wait until the first word, the tokens llama-server read, and what is shown (#27506)."""
import os, sys, random
import run_scenes as R
from run_scenes import OUT, PLAN, HOME, RECORDED, Path, asyncio, http, json, log, re, shutil, time, traceback
SPY = OUT / "spy.jsonl"; os.environ["SCENE_SPY"] = str(SPY); RECORDED.write_text("{}"); R.SKILLS.mkdir(parents=True, exist_ok=True)
SKIP, ASK = "Skip, you decide", "Ask me first which mood it should have."
POEM = f"Write a four-line poem for my sister's birthday card. {ASK}"
WATCH = """() => { const W = window.__w = {log: [], clicks: []}, q = (s, e = document) => [...e.querySelectorAll(s)]; let prev = '';
 const look = () => { const all = q('[data-role=user],[data-role=assistant]'); let u = -1; all.forEach((e, i) => { if (e.dataset.role === 'user') u = i });
  const user = u < 0 ? '' : (all[u].querySelector('.aui-user-message-content') || all[u]).textContent.slice(0, 60), last = all.slice(u + 1).pop(), c = last && (last.querySelector('.aui-assistant-message-content') || last);
  const row = [user, c ? c.innerText.replace(/\\s+/g, ' ').slice(0, 90) : '', last ? q('[data-slot="ask-user"]', last).length : 0, last ? q('[data-slot="ask-user-skip"]', last).length : 0, last ? q('[data-slot="tool-fallback-root"]', last).length : 0,
   q('.aui-message-error-root').length, q('[data-sonner-toast]').map(x => x.innerText.slice(0, 120)).join(' | ')];
  const key = JSON.stringify(row); if (key !== prev) { prev = key; W.log.push([Math.round(performance.now()), ...row]) } };
 new MutationObserver(look).observe(document.body, {childList: true, subtree: true, characterData: true}); look();
 document.addEventListener('click', e => { if (e.target.closest('[data-slot="ask-user-skip"]')) W.clicks.push(Math.round(performance.now())) }, true) }"""
BOXES = """() => [...document.querySelectorAll('[data-role=user],[data-role=assistant]')].slice(-4).map(e => { const c = e.querySelector('.aui-assistant-message-content,.aui-user-message-content') || e, b = c.getBoundingClientRect(); return [e.dataset.role, b.x, b.y, b.width, b.height, c.innerText.slice(0, 200)] })"""


def stock(k, kind):
    """About 29,000 tokens, another text in every run: nothing of it is in the server's memory from the run before."""
    r, out = random.Random(f"{kind}-{k}"), []
    for part in range(10):
        out += [{"role": "user", "content": f"Part {part + 1} of the stock list of our workshop, list {r.randrange(10**4)}: " + " ".join(f"Item {r.randrange(10**6)} went to shelf {r.randrange(900)}." for _ in range(170))},
                {"role": "assistant", "content": f"Thank you, I have part {part + 1}."}]
    return out


async def open_page(pw, s, scene, folder, tid=None, chat=None):
    seed = {"unsloth_auth_token": s.tok, "unsloth_auth_refresh_token": s.refresh, "unsloth_chat_permission_mode": "auto", "unsloth_chat_code_tools_enabled": "true", "unsloth_chat_tools_enabled": "false", "unsloth_chat_reasoning_enabled": "false",
            "unsloth_chat_preferences": json.dumps({"state": {"followUpQuestions": True}, "version": 1})}  # Settings, Chat, Follow-up questions: off in a new install
    http(s.base, "PUT", "/api/chat/settings", {"codeToolsEnabled": True, "toolsEnabled": False, "reasoningEnabled": False, "permissionMode": "auto", "autoTitle": False}, s.tok)
    br = await pw.chromium.launch(); ctx = await br.new_context(viewport={"width": 900, "height": 1400}, device_scale_factor=2)
    await ctx.add_init_script(f"(()=>{{const s={json.dumps(seed)};for(const k in s)localStorage.setItem(k,s[k])}})()")
    page = await ctx.new_page(); page.bodies = []; about = {}
    page.on("request", lambda r: page.bodies.append(r.post_data) if r.method == "POST" and r.url.split("?")[0].endswith(("/chat/completions", "/inference/chat-runs")) else None)
    if chat:
        tid, about["import"] = await R.import_chat(page, s, chat, folder)
        if not tid: await br.close(); raise RuntimeError(f"not imported: {about}")
    await page.goto(f"{s.base}/chat?thread={tid}", wait_until="domcontentloaded")
    await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(8000)
    on = await page.evaluate("() => JSON.parse(localStorage.unsloth_chat_preferences || '{}').state?.followUpQuestions")
    if on is not True:  # the server's copy won: switch it on as a user does
        log("follow-up questions are", on, "in the page"); await page.goto(f"{s.base}/settings", wait_until="domcontentloaded"); d = page.get_by_role("dialog").first; await d.wait_for(state="visible", timeout=60_000)
        await d.get_by_role("button", name="Chat", exact=True).first.click(); x = d.get_by_role("switch", name="Follow-up questions").first; await x.scroll_into_view_if_needed(timeout=20_000)
        if await x.get_attribute("aria-checked") != "true": await x.click()
        await page.wait_for_timeout(2500); await page.goto(f"{s.base}/chat?thread={tid}", wait_until="domcontentloaded")
        await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(8000)
    await calm(page); await page.evaluate(WATCH)
    return br, page, tid, about


class NoTool(Exception): pass


def offered(since):
    """The first request must offer the question tool, else nothing here means anything."""
    rows = [x for x in spied(since) if "req" in x and x["tools"]]
    if not rows or "ask_user" not in rows[0]["tools"]: raise NoTool(f"the question tool was not offered: {rows[:1]}")


async def calm(page):
    for b in ("Skip", "Got it", "Close"):
        x = page.get_by_role("dialog").get_by_role("button", name=b)
        if await x.count(): await x.first.click()
    for x in await page.get_by_role("button", name="Later", exact=True).all():
        try: await x.click(timeout=3000); await page.wait_for_timeout(600)
        except Exception as e: log("notice not put off", repr(e)[:120])


async def say(page, text):
    box = page.get_by_role("textbox", name="Message input").first
    await box.click(); await box.fill(text); await box.press("Enter")


async def settled(page, about, user=None, limit=300):
    """Until the reply to this message has ended; a call that asks for permission is allowed, as a user would."""
    t0, quiet = time.time(), 0; stop = page.locator('button[aria-label*="Stop"]')
    while time.time() - t0 < limit and quiet < 6:
        await page.wait_for_timeout(500)
        allow = page.locator("[data-role=assistant]").get_by_role("button", name="Allow", exact=True)
        if await allow.count():
            try: await allow.first.click(timeout=3000); about["allowed"] = about.get("allowed", 0) + 1
            except Exception: pass
            quiet = 0; continue
        busy = await stop.count() and await stop.first.is_visible()
        now = await page.evaluate("() => (window.__w.log.at(-1) || [])")
        quiet = quiet + 1 if not busy and len(now) > 2 and (user is None or now[1].startswith(user[:60])) and (now[2] or now[3] or now[5]) else 0
    return quiet >= 6


def spied(since):
    return [r for r in map(json.loads, SPY.read_text().splitlines()) if r["at"] >= since] if SPY.exists() else []


def reads(rows):
    ends = {r["end"]: r for r in rows if "end" in r}
    return [{"n": r["req"], "at": r["at"], "last": r["last"], "ask_user": "ask_user" in r["tools"], "tools": len(r["tools"]), **{q: (ends.get(r["req"]) or {}).get(q) for q in ("prompt_n", "cache_n", "first_s", "predicted_n")}} for r in rows if "req" in r]


async def finish(page, s, tid, folder, about):
    about["watch"] = await page.evaluate("() => window.__w")
    msgs = http(s.base, "GET", f"/api/chat/threads/{tid}/messages", tok=s.tok); (folder / "messages.json").write_text(json.dumps(msgs, indent=1, ensure_ascii=False))
    about["sent"] = [{k: (q.get("requestPayload") or q).get(k) for k in ("enabled_tools", "no_questions", "permission_mode", "enable_thinking")} for q in map(json.loads, filter(None, page.bodies))]
    about["last"] = [[p.get("type"), p.get("toolName"), json.dumps(p.get("args"), ensure_ascii=False)[:300] if p.get("toolName") else p.get("text", "")[:800], str(p.get("result"))[:260] if p.get("toolName") else None] for m in msgs["messages"][-1:] for p in m["content"]]


async def ask_card(page, about, text):
    """The model asks; if it wrote its question as text, it is told once to use the question tool."""
    t = time.time(); await say(page, text); about["ended_1"] = await settled(page, about, text); offered(t)
    skip = page.locator("[data-role=assistant]").last.locator('[data-slot="ask-user-skip"]')
    if not await skip.count():
        about["asked_in_words"] = (await page.evaluate("() => window.__w.log.at(-1)"))[2]
        again = "Please ask me with the question tool, so that I can click an answer."
        await say(page, again); await settled(page, about, again)
    return skip.first if await skip.count() else None


def stored_card(s, tid, task, q, opts):
    """A question of the model at the end of a stored chat, as the page keeps it."""
    old = http(s.base, "GET", f"/api/chat/threads/{tid}/messages", tok=s.tok)["messages"]; before, now = (old[-1]["id"] if old else None), int(time.time() * 1000)
    args = {"question": q, "options": opts}; card = {"type": "tool-call", "toolCallId": f"ask{now}", "toolName": "ask_user", "args": args, "argsText": json.dumps(args), "result": f"Asked the user: {q} Options: {'; '.join(opts)}. Your response ended here; the user's answer is their next message. Continue from it."}
    for i, (role, parts) in enumerate([("user", [{"type": "text", "text": task}]), ("assistant", [card])]):
        m = f"{tid}-c{now}-{i}"; http(s.base, "PUT", f"/api/chat/threads/{tid}/messages/{m}", {"id": m, "threadId": tid, "parentId": before, "role": role, "content": parts, "createdAt": now + i}, s.tok); before = m


async def press_skip(page, skip, folder, about, shots=()):
    await calm(page); await page.mouse.move(2, 2); await page.wait_for_timeout(1500)
    await page.locator("[data-role=assistant]").last.screenshot(path=str(folder / "question.png")); about["boxes_before"] = await page.evaluate(BOXES)
    t = time.time(); await skip.click()
    for at in shots:
        await page.wait_for_timeout(max(0, int((t + at - time.time()) * 1000)))
        about[f"boxes_{at}"] = await page.evaluate(BOXES); await page.screenshot(path=str(folder / f"at{at}.png")); about[f"shot_{at}_took_until"] = round(time.time() - t, 2)
    return t


async def photo(page, folder, name):
    await calm(page); await page.mouse.move(2, 2)
    for _ in range(12):
        if not await page.locator("[data-sonner-toast]").count(): break
        await page.wait_for_timeout(1000)
    for who, sel in (("user", "[data-role=user]"), ("reply", "[data-role=assistant]")):
        x = page.locator(sel).last; x = x.locator(".aui-user-message-content").first if who == "user" else x
        await x.evaluate("el => el.scrollIntoView({block: 'center'})"); await page.wait_for_timeout(400); await x.screenshot(path=str(folder / f"{name}_{who}.png"))


async def skip_run(pw, s, k, folder):
    br, page, tid, about = await open_page(pw, s, None, folder, chat={"title": f"Workshop stock {k}", "messages": stock(k, "skip")})
    try:
        t1 = time.time(); skip = await ask_card(page, about, POEM); about["reads_question"] = reads(spied(t1))
        if skip is None:  # the model wrote its question as text twice: the chat it has read, with a stored question at its end
            about["stored_card"] = True; await page.goto(f"{s.base}/chat", wait_until="domcontentloaded"); await page.wait_for_timeout(2500)
            stored_card(s, tid, POEM, "Which mood should the poem have?", ["Joyful", "Funny", "Tender"])
            await page.goto(f"{s.base}/chat?thread={tid}", wait_until="domcontentloaded"); skip = page.locator('[data-slot="ask-user-skip"]').last; await skip.wait_for(state="visible", timeout=60_000); await page.wait_for_timeout(5000); await page.evaluate(WATCH)
        t = await press_skip(page, skip, folder, about, (3, 5, 10)); about["ended"] = await settled(page, about, SKIP); about["reads"] = reads(spied(t)); await photo(page, folder, "end")
        await finish(page, s, tid, folder, about); return about
    finally: await br.close()


async def queue_run(pw, s, k, folder):
    br, page, tid, about = await open_page(pw, s, None, folder, chat={"title": f"Workshop stock Q{k}", "messages": stock(k, "queue")})
    try:
        story = "Write a story of about 600 words about a lighthouse, here in the chat, without any tool."
        t1 = time.time(); await say(page, story)
        for _ in range(240):
            await page.wait_for_timeout(500)
            if len((await page.evaluate("() => window.__w.log.at(-1)"))[2]) > 80: break
        offered(t1); await say(page, POEM); t = time.time(); await page.wait_for_timeout(700)
        about["queue_shown"] = await page.locator('[aria-label*="ueued prompt"]').count(); await page.screenshot(path=str(folder / "queued.png"))
        about["ended_queued"] = await settled(page, about, POEM); rows = reads(spied(t1)); about["reads_story"] = [r for r in rows if r["at"] < t]; about["reads_queued"] = [r for r in rows if r["at"] >= t]; await photo(page, folder, "queued")
        t = time.time(); more = "Now a four-line poem for a wedding card. Ask me first which mood it should have."
        await say(page, more); about["ended_next"] = await settled(page, about, more); about["reads_next"] = reads(spied(t)); await photo(page, folder, "next")
        await finish(page, s, tid, folder, about); return about
    finally: await br.close()


AGAIN = [("Create a random password and save it in password.txt.", "How long should it be?", ["12 characters", "16 characters", "24 characters"]),
         ("Make a file planets.csv with five planets and their diameters.", "Which unit should I use?", ["Kilometres", "Miles"]),
         ("Write a haiku about a season into haiku.txt.", "Which season?", ["Spring", "Autumn", "Winter"])]


async def again_run(pw, s, k, folder):
    for old in (HOME / "sandbox").glob("*"):
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() and not old.is_symlink() else None
    task, q, opts = AGAIN[(k - 1) % 3]; now, tid, before = int(time.time() * 1000) - 10_000_000, f"scene-again-{k}-{int(time.time())}", None
    args = {"question": q, "options": opts}; card = {"type": "tool-call", "toolCallId": "ask1", "toolName": "ask_user", "args": args, "argsText": json.dumps(args), "result": f"Asked the user: {q} Options: {'; '.join(opts)}. Your response ended here; the user's answer is their next message. Continue from it."}
    http(s.base, "POST", "/api/chat/threads", {"id": tid, "title": task[:30], "modelType": "base", "modelId": "", "createdAt": now, "updatedAt": now}, s.tok)
    text = lambda t: [{"type": "text", "text": t}]
    for i, (role, parts) in enumerate([("user", text("Hi, can you help me with a few files?")), ("assistant", text("Of course. What do you need?")), ("user", text(task)), ("assistant", [card])]):
        http(s.base, "PUT", f"/api/chat/threads/{tid}/messages/{tid}-{i}", {"id": f"{tid}-{i}", "threadId": tid, "parentId": before, "role": role, "content": parts, "createdAt": now + i * 1000}, s.tok); before = f"{tid}-{i}"
    br, page, tid, about = await open_page(pw, s, None, folder, tid=tid)
    try:
        skip = page.locator('[data-slot="ask-user-skip"]').last; await skip.wait_for(state="visible", timeout=20_000)
        t = await press_skip(page, skip, folder, about, (1, 2, 4)); about["ended"] = await settled(page, about, SKIP, 280); about["reads"] = reads(spied(t)); await photo(page, folder, "end")
        await finish(page, s, tid, folder, about)
        CARDS = """() => { const l = [...document.querySelectorAll('[data-role=assistant]')].at(-1); return {ask_cards_in_reply: l.querySelectorAll('[data-slot="ask-user"]').length, skip_buttons: document.querySelectorAll('[data-slot="ask-user-skip"]').length, errors: document.querySelectorAll('.aui-message-error-root').length, text: (l.querySelector('.aui-assistant-message-content') || l).innerText.slice(0, 1500)} }"""
        about["shown"] = await page.evaluate(CARDS); was = await page.evaluate(R.CHAT)
        await page.reload(wait_until="domcontentloaded"); await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(8000)
        about["shown_reloaded"] = await page.evaluate(CARDS); about["reload_same"] = was == await page.evaluate(R.CHAT); await photo(page, folder, "reloaded")
        last = page.locator("[data-role=assistant]").last
        for g in await last.locator('[data-slot="tool-group-trigger"]').all():
            await g.click(); await page.wait_for_timeout(300)
        for c in await last.locator('[data-slot="tool-fallback-root"]').all():
            if re.search("question|ask", (await c.inner_text()), re.I): await c.locator('[data-slot="tool-fallback-trigger"]').first.click(); await page.wait_for_timeout(500); break
        await last.screenshot(path=str(folder / "reloaded_opened.png"))
        return about
    finally: await br.close()


KINDS = {"skip": ("qwen", 65536, skip_run), "queue": ("qwen", 65536, queue_run), "again": ("llama", 8192, again_run)}


async def main():
    from playwright.async_api import async_playwright
    res = {}
    async with async_playwright() as pw:
        for label, kinds in PLAN["parts"]:
            with R.Studio(label, PLAN["pairs"][0][label.lower()]) as s:
                for kind, n in kinds:
                    model, ctx, f = KINDS[kind]; status = s.load(model, ctx)
                    for k in range(1, n + 1):
                        if (time.time() - R.T0) / 60 > R.a.budget_min: log("time budget is used up"); break
                        folder = OUT / kind / label / str(k); folder.mkdir(parents=True, exist_ok=True)
                        t = http(s.base, "POST", "/api/auth/login", {"username": "unsloth", "password": R.PASSWORD}); s.tok, s.refresh = t["access_token"], t.get("refresh_token", "")
                        try: got = await f(pw, s, k, folder)
                        except NoTool as e: log("STOP", e); raise
                        except Exception as e: traceback.print_exc(); got = {"error": repr(e)[:1500]}
                        res.setdefault(kind, {}).setdefault(label, []).append({"run": k, "sha": s.sha, "status": status, **got})
                        (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
                        log("RUN", kind, label, k, got.get("error") or json.dumps({q: [[r["prompt_n"], r["cache_n"], r["first_s"], r["ask_user"]] for r in got[q]] for q in got if q.startswith("reads")})[:900])
    log("SUMMARY", {k: {l: [bool(r.get("error")) for r in v] for l, v in x.items()} for k, x in res.items()}); log("DONE")


if __name__ == "__main__":
    asyncio.run(main())
