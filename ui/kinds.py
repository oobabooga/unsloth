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
        await p1.locator("input[type=file]").first.set_input_files(str(rtf)); await p1.wait_for_timeout(1500)
        rec["answer_after_s"] = await ask_and_wait(p2, "What is the capital of France? One word.", "Paris", sc.get("limit_s", 400), tag, sc["shot_at"])
        await p1.screenshot(path=str(OUT / f"{tag}_file.png")); rec["file_chat"] = (await p1.locator("body").inner_text())[-400:]
    finally:
        stop.set(); await b1.close(); await b2.close()
    await asyncio.wait_for(task, 700)
    return {"right": bool(rec["answer_after_s"]) and rec["answer_after_s"] < 10, **rec}


async def busy_tools(pw, st, sc, tag):
    """Files are being indexed while the model runs commands."""
    rec = {}; stop = asyncio.Event(); a, b = new_thread(st, "Handbook"), new_thread(st, "Clock")
    for k in range(sc["files_n"]):
        upload(st, f"/api/rag/threads/{a}/documents", f"handbook-{k + 1}.txt", words(sc["paragraphs"], k).encode())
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
        await page.get_by_role("button", name="Tools and attachments").first.click(); await page.wait_for_timeout(600)
        await page.get_by_role("menuitem").filter(has_text="Chat with files").first.click(); await page.wait_for_timeout(800); await page.keyboard.press("Escape")
        warm = new_thread(st, "Warm"); upload(st, f"/api/rag/threads/{warm}/documents", "warm.txt", words(4, 99 + int(time.time())).encode())
        for _ in range(240):
            d = _docs(st, warm)
            if isinstance(d, list) and d and d[0][0] == "completed": break
            await asyncio.sleep(1)
        data = words(sc["paragraphs"], int(time.time())).encode(); t = time.time(); upload(st, f"/api/rag/threads/{a}/documents", "handbook.txt", data); await page.reload(); await page.wait_for_timeout(2500)
        await page.get_by_role("button", name="Tools and attachments").first.click(); await page.wait_for_timeout(500)
        await page.get_by_role("menuitem").filter(has_text="Chat with files").first.click(); await page.wait_for_timeout(500); await page.keyboard.press("Escape")
        shots = list(sc["shots"]); done = None
        while time.time() - t < sc["limit_s"] and (done is None or shots):
            d = _docs(st, a)
            if done is None and isinstance(d, list) and d and d[0][0] in ("completed", "failed"):
                done = round(time.time() - t, 1); rec["docs"] = d; await page.wait_for_timeout(700); await page.screenshot(path=str(OUT / f"{tag}_done.png"))
            if shots and time.time() - t >= shots[0]:
                rec.setdefault("at", {})[shots[0]] = d; await page.screenshot(path=str(OUT / f"{tag}_at{shots.pop(0)}s.png"))
            await page.wait_for_timeout(400)
        rec["ready_after_s"] = done
    finally:
        await br.close()
    return {"right": bool(done), "bytes": len(data), **rec}


async def card(pw, st, sc, tag):
    """A saved chat with a recorded tool result, opened in the app."""
    tid = new_thread(st, sc["title"]); now = int(time.time() * 1000)
    res = sc["results"]["BEFORE" if "_BEFORE_" in tag else "AFTER"]; args = sc["args"]
    msgs = [("m1", None, "user", [{"type": "text", "text": sc["prompt"]}]),
            ("m2", "m1", "assistant", [{"type": "tool-call", "toolCallId": "call_1", "toolName": sc["tool"], "args": args, "argsText": json.dumps(args), "result": res}])]
    for i, (mid, parent, role, content) in enumerate(msgs):
        st.api("PUT", f"/api/chat/threads/{tid}/messages/{mid}", dict(id=mid, threadId=tid, parentId=parent, role=role, content=content, createdAt=now + i))
    br, page = await open_page(pw, st, {"unsloth_chat_preferences": json.dumps({"state": {"toolVisibility": "expanded"}, "version": 1})}, f"/chat?thread={tid}", 1100, 760)
    try:
        await page.locator("[data-role=assistant]").first.wait_for(timeout=30000); await page.wait_for_timeout(2500); await page.screenshot(path=str(OUT / f"{tag}_bottom.png"))
        await page.locator("[data-role=assistant]").first.screenshot(path=str(OUT / f"{tag}_reply.png")); await page.locator("[data-role=user]").first.screenshot(path=str(OUT / f"{tag}_user.png"))
        return {"right": None, "shown": (await page.locator("[data-role=assistant]").first.inner_text())[:600]}
    finally:
        await br.close()
