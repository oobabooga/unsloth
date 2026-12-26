"""Same request, two Studio builds: installs each ref, drives the chat page with a browser, keeps pictures and facts. Job: ui/job.json."""
import argparse, asyncio, json, os, re, signal, socket, subprocess, sys, time, traceback, urllib.error, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judges

W = Path(os.environ["AMD_CI_WORK"]); OUT = W / "out" / "ui"; HERE = Path(__file__).resolve().parent
PWD_ = "Ui-evidence-2026"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def http(base, method, path, body=None, tok=None, timeout=1800):
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {tok}"} if tok else {})}
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            return json.loads(f.read() or b"null")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path}: {e.code} {e.read()[:600]!r}") from None


def sh(cmd, **k):
    return subprocess.run(cmd, check=True, text=True, **k)


def install(name, ref, patch):
    """A checkout of ref (plus patch) with its own Studio home; returns (python, home)."""
    src, tree, home = W / "repo", W / "trees" / name, W / f"home_{name}"
    if not src.exists():
        sh(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", str(src)])
    sh(["git", "-C", str(src), "fetch", "-q", "origin", ref])
    sh(["git", "-C", str(src), "worktree", "add", "-q", "--detach", str(tree), ref])
    if patch:
        sh(["git", "-C", str(tree), "apply", "--whitespace=nowarn", str(HERE / patch)])
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env.update(UV_EXTRA_INDEX_URL="https://pypi.org/simple", UNSLOTH_SKIP_AUTOSTART="1", UNSLOTH_STUDIO_HOME=str(home), HOME=str(W / "home"),
               UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR") or str(Path.home() / ".cache/uv"))
    (W / "home").mkdir(exist_ok=True)
    t = time.time()
    with open(W / "out" / f"install_{name}.log", "w") as f:
        rc = subprocess.run(["bash", "install.sh", "--local"], cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    log("install", name, ref[:10], patch or "", "rc", rc, f"{time.time()-t:.0f} s")
    if rc:
        print((W / "out" / f"install_{name}.log").read_text()[-3000:]); raise SystemExit(1)
    return home / "unsloth_studio/bin/python", home


class Studio:
    def __init__(self, name, home, extra=None):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.base, self.home, self.name = f"http://127.0.0.1:{self.port}", Path(home), name
        env = {**{k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}, "UNSLOTH_STUDIO_HOME": str(home), "PYTHONPATH": "", **(extra or {})}
        self.log = open(OUT / f"{name}_studio.log", "a")
        self.p = subprocess.Popen([str(self.home / "unsloth_studio/bin/unsloth"), "studio", "-p", str(self.port)], stdout=self.log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        for _ in range(300):
            try:
                http(self.base, "GET", "/api/health", timeout=3); break
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError("Studio exited")
                time.sleep(1)
        boot = self.home / "auth" / ".bootstrap_password"
        if boot.exists():
            old = boot.read_text().strip()
            t = http(self.base, "POST", "/api/auth/login", {"username": "unsloth", "password": old})
            t = http(self.base, "POST", "/api/auth/change-password", {"current_password": old, "new_password": PWD_}, t["access_token"])
        else:
            t = http(self.base, "POST", "/api/auth/login", {"username": "unsloth", "password": PWD_})
        self.tok, self.refresh, self.loaded = t["access_token"], t.get("refresh_token", ""), None

    def api(self, method, path, body=None, timeout=1800):
        try:
            return http(self.base, method, path, body, self.tok, timeout)
        except RuntimeError as e:
            if ": 401 " not in str(e):
                raise
            t = http(self.base, "POST", "/api/auth/login", {"username": "unsloth", "password": PWD_}); self.tok, self.refresh = t["access_token"], t.get("refresh_token", "")
            return http(self.base, method, path, body, self.tok, timeout)

    def load(self, m):
        if self.loaded == m:
            return self.status
        r = self.api("POST", "/api/inference/load", {"load_in_4bit": False, **m})
        idle = 0; st = {}
        while idle < 30:
            st = self.api("GET", "/api/inference/status")
            if st.get("active_model") and not st.get("loading"):
                break
            idle = 0 if st.get("loading") else idle + 1; time.sleep(2)
        else:
            raise RuntimeError(f"model did not load: {json.dumps(r)[:600]}")
        self.loaded, self.status = m, {k: st.get(k) for k in ("active_model", "gguf_variant", "is_gguf", "context_length", "max_seq_length", "supports_tools", "supports_reasoning", "engine", "inference_backend")}
        log(self.name, "loaded", self.status)
        return self.status

    def stop(self):
        try:
            os.killpg(self.p.pid, signal.SIGTERM); time.sleep(6); os.killpg(self.p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


SEED = {"unsloth_chat_permission_mode": "off", "unsloth_chat_auto_title": "false"}
flag = lambda v: "true" if v else "false"


def parts_text(m):
    c = m.get("content")
    if isinstance(c, str):
        return c
    return "\n".join(p.get("text") or "" for p in c or [] if p.get("type") == "text").strip()


async def dismiss(page):
    for name in ("Skip", "Got it", "Close"):
        b = page.get_by_role("dialog").get_by_role("button", name=name)
        if await b.count():
            await b.first.click()


async def wait_done(page, t0, limit, stop_after=None, quiet_s=10):
    """Until no Stop button for quiet_s seconds. stop_after: press Stop once the reply has so many characters."""
    stop = page.locator('button[aria-label*="Stop"]'); quiet = 0
    while time.time() - t0 < limit and quiet < quiet_s:
        await page.wait_for_timeout(100 if stop_after else 1000)
        busy = await stop.count() and await stop.first.is_visible()
        rep = page.locator("[data-role=assistant]")
        has = await rep.count()
        ask = page.get_by_role("button", name="Always allow", exact=True)
        if not stop_after and await ask.count():
            log("approval asked"); await ask.last.click()
        if stop_after and has and busy and len(await rep.last.inner_text()) >= stop_after:
            await stop.first.click(); stop_after = None; continue
        quiet = quiet + 1 if has and not busy else 0
    return quiet >= quiet_s


async def press_continue(page):
    last = page.locator("[data-role=assistant]").last; await last.hover()
    for name in ("Resume", "Continue", "Continue response"):
        b = page.get_by_role("button", name=name, exact=True)
        if await b.count():
            return await b.last.click()
    await page.locator('[data-role=assistant] button[aria-label*="ore"]').last.click(); await page.wait_for_timeout(600)
    await page.get_by_role("menuitem", name="Continue response").click(timeout=8000)


async def open_page(pw, st, seed, path, width=1100, height=900):
    st.api("PUT", "/api/chat/settings", {"codeToolsEnabled": seed.get("unsloth_chat_code_tools_enabled") == "true", "toolsEnabled": False, "reasoningEnabled": False, "permissionMode": "off", "autoTitle": False})
    br = await pw.chromium.launch(); ctx = await br.new_context(viewport={"width": width, "height": height}, device_scale_factor=1.5)
    seed = {**SEED, "unsloth_auth_token": st.tok, "unsloth_auth_refresh_token": st.refresh, "unsloth_chat_reasoning_enabled": "false", "unsloth_chat_tools_enabled": "false", "unsloth_chat_code_tools_enabled": "false", **seed}
    await ctx.add_init_script(f"(()=>{{const s={json.dumps(seed)};for(const k in s)localStorage.setItem(k,s[k])}})()")
    page = await ctx.new_page(); await page.goto(st.base + path, wait_until="domcontentloaded")
    await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(3000); await dismiss(page)
    return br, page


def new_thread(st, title):
    tid, now = f"{re.sub('[^a-z0-9]', '-', title.lower())}-{int(time.time() * 1000)}", int(time.time() * 1000)
    st.api("POST", "/api/chat/threads", {"id": tid, "title": title, "modelType": "base", "modelId": "", "createdAt": now, "updatedAt": now}); return tid


async def chat(pw, st, sc, tag):
    """One chat: open, type, send, wait, picture. Returns facts."""
    tid = f"{re.sub('[^a-z0-9]', '-', sc['name'].lower())}-{tag.lower().replace('_', '-')}-{int(time.time())}"
    now = int(time.time() * 1000); temp = bool(sc.get("temporary")); wd = st.home / "sandbox" / tid
    if not temp:
        st.api("POST", "/api/chat/threads", {"id": tid, "title": sc.get("title", "Chat"), "modelType": "base", "modelId": "", "createdAt": now, "updatedAt": now})
        if sc.get("files") or sc.get("copy"):
            for rel, text in sc.get("files", {}).items():
                (wd / rel).parent.mkdir(parents=True, exist_ok=True); (wd / rel).write_text(text)
            for rel, src in sc.get("copy", {}).items():
                (wd / rel).parent.mkdir(parents=True, exist_ok=True); (wd / rel).write_bytes((HERE / src).read_bytes())
            (wd / ".unsloth_sandbox").write_text(tid)
        for i, (role, words_) in enumerate(sc.get("history", [])):
            st.api("PUT", f"/api/chat/threads/{tid}/messages/{tid}-h{i}", dict(id=f"{tid}-h{i}", threadId=tid, parentId=f"{tid}-h{i - 1}" if i else None, role=role, content=[{"type": "text", "text": words_}], createdAt=now + i))
    tools = sc.get("tools", "")
    # The server's copy of these settings wins over the browser's.
    st.api("PUT", "/api/chat/settings", {"codeToolsEnabled": "code" in tools, "toolsEnabled": "web" in tools, "reasoningEnabled": bool(sc.get("thinking")), "permissionMode": "off", "autoTitle": False})
    seed = {**SEED, "unsloth_auth_token": st.tok, "unsloth_auth_refresh_token": st.refresh, "unsloth_chat_code_tools_enabled": flag("code" in tools),
            "unsloth_chat_tools_enabled": flag("web" in tools), "unsloth_chat_reasoning_enabled": flag(sc.get("thinking")), **({"unsloth_chat_preferences": json.dumps({"state": {"toolVisibility": "expanded"}, "version": 1})} if sc.get("cards") else {}), **sc.get("seed", {})}
    br = await pw.chromium.launch()
    try:
        ctx = await br.new_context(viewport={"width": sc.get("width", 1100), "height": 1000}, device_scale_factor=1.5)
        await ctx.add_init_script(f"(()=>{{const s={json.dumps(seed)};for(const k in s)localStorage.setItem(k,s[k])}})()")
        page = await ctx.new_page(); bodies = []
        page.on("request", lambda r: bodies.append(r.post_data) if r.method == "POST" and ("chat/completions" in r.url or r.url.split("?")[0].endswith("/chat-runs")) else None)
        await page.goto(st.base + ("/chat" if temp else f"/chat?thread={tid}"), wait_until="domcontentloaded")
        box = page.get_by_role("textbox", name="Message input").first
        await box.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(3500); await dismiss(page)
        if temp:
            await page.get_by_role("button", name="Turn on temporary chat").first.click(); await page.wait_for_timeout(800)
        if sc.get("attach"):
            await page.locator("input[type=file]").first.set_input_files([str(HERE / f) for f in sc["attach"]]); await page.wait_for_timeout(sc.get("attach_ms", 5000))
        t0 = time.time(); done = False; slog = OUT / f"{st.name}_studio.log"; at0 = slog.stat().st_size
        for k, prompt in enumerate(sc["prompt"] if isinstance(sc["prompt"], list) else [sc["prompt"]]):
            if k in sc.get("web_off_before", []):
                await page.get_by_role("button", name="Disable web search").first.click(); await page.wait_for_timeout(600)
            await box.click(); await box.fill(prompt)
            await page.screenshot(path=str(OUT / f"{tag}_typed.png")); await box.press("Enter")
            if sc.get("close_after_s"):
                # The user closes the tab while the reply is written and opens the chat again when the server is done.
                await page.wait_for_timeout(sc["close_after_s"] * 1000); await page.close(); t1 = time.time(); calm = 0
                while time.time() - t1 < sc.get("limit_s", 900) and calm < 5:
                    await asyncio.sleep(5); got = st.api("GET", f"/api/chat/threads/{tid}/messages"); got = got.get("messages", got) if isinstance(got, dict) else got
                    m = [x for x in got if x.get("role") == "assistant"]; calm = calm + 1 if m and (m[-1].get("metadata") or {}).get("generationSettled") else 0
                closed_s = round(time.time() - t1); page = await ctx.new_page(); await page.goto(st.base + f"/chat?thread={tid}", wait_until="domcontentloaded")
                box = page.get_by_role("textbox", name="Message input").first; await box.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(5000); await dismiss(page); log(tag, "tab closed for", closed_s, "s, settled", calm >= 5)
            done = await wait_done(page, time.time(), sc.get("limit_s", 900), sc["cuts"][0] if sc.get("cuts") else None)
        cuts = sc.get("cuts", [])
        for k in range(len(cuts)):
            await page.screenshot(path=str(OUT / f"{tag}_cut{k}.png"))
            got = st.api("GET", f"/api/chat/threads/{tid}/messages"); got = got.get("messages", got) if isinstance(got, dict) else got
            (OUT / f"{tag}_cut{k}.txt").write_text("\n".join(parts_text(m) for m in got if m.get("role") == "assistant"))
            await press_continue(page); await page.wait_for_timeout(300)
            done = await wait_done(page, time.time(), sc.get("limit_s", 900), cuts[k + 1] if k + 1 < len(cuts) else None)
        secs = round(time.time() - t0, 1); await page.wait_for_timeout(2000)
        last = page.locator("[data-role=assistant]").last
        shown = await last.inner_text() if await last.count() else ""
        msgs = []
        if not temp:
            msgs = st.api("GET", f"/api/chat/threads/{tid}/messages"); msgs = msgs.get("messages", msgs) if isinstance(msgs, dict) else msgs
            (OUT / f"{tag}_messages.json").write_text(json.dumps(msgs, indent=1))
        (OUT / f"{tag}_shown.txt").write_text(shown)
        text = "\n".join(parts_text(m) for m in msgs if m.get("role") == "assistant") or shown
        req = json.loads(bodies[0]) if bodies else {}; req = req.get("requestPayload") or req; req.pop("messages", None)
        if bodies:
            (OUT / f"{tag}_request.json").write_text(json.dumps(req, indent=1)[:20000])
        verdict = await judges.JUDGES[sc["judge"]](sc, text, shown, wd, br, OUT / tag) if sc.get("judge") else {}
        toasts = [await t.inner_text() for t in await page.locator("[data-sonner-toast]").all()]
        with open(slog, "rb") as f_:
            f_.seek(at0); reminders = re.findall(rb"Re-prompt \d+/\d+: [^\"]*", f_.read())
        facts = {"reminders": len(reminders), "finished": done, "seconds": secs, "requests": len(bodies), "chars": len(text), "sent": {k: req.get(k) for k in ("nudge_tool_calls", "enable_tools", "enabled_tools", "permission_mode", "thinking", "enable_thinking", "max_tokens")}, **verdict, "end": text[-300:], "toasts": toasts}
        await page.screenshot(path=str(OUT / f"{tag}_bottom.png"))
        if await last.count():
            user = page.locator("[data-role=user]").first
            for k in range(2):
                bb = await last.bounding_box(); await page.set_viewport_size({"width": sc.get("width", 1100), "height": int(min(8800, (bb or {}).get("height", 900) + 700))}); await page.wait_for_timeout(1200)
            await last.screenshot(path=str(OUT / f"{tag}_reply.png"))
            try:
                await user.screenshot(path=str(OUT / f"{tag}_user.png"), timeout=8000)
            except Exception as e:
                facts["user_shot"] = repr(e)[:100]
            if sc.get("open"):
                cards = last.locator("button").filter(has_text=re.compile(sc["open"]))
                for k in range(min(await cards.count(), 6)):
                    try:
                        await cards.nth(k).click(timeout=3000)
                    except Exception:
                        pass
                await page.wait_for_timeout(1500)
                bb = await last.bounding_box(); await page.set_viewport_size({"width": sc.get("width", 1100), "height": int(min(8800, (bb or {}).get("height", 900) + 700))}); await page.wait_for_timeout(1200)
                await last.screenshot(path=str(OUT / f"{tag}_open.png"))
        return facts
    finally:
        await br.close()


async def main():
    from playwright.async_api import async_playwright
    job = json.load(open(HERE / "job.json")); T0 = time.time(); res = {}; bad = 0
    OUT.mkdir(parents=True, exist_ok=True)
    homes = {n: install(n, r["ref"], r.get("patch")) for n, r in job["refs"].items()}
    import kinds
    async with async_playwright() as pw:
        for g in job["groups"]:
            for label in ("BEFORE", "AFTER"):
                name = g[label.lower()]; st = None
                for sc in g["scenes"]:
                    if sc.get("only", label) != label:
                        continue
                    for run in range(1, sc.get("runs", 3) + 1):
                        key, tag = f"{g['pr']}/{sc['name']}", f"{g['pr']}_{sc['name']}_{label}_{run}"
                        if time.time() - T0 > job.get("limit_min", 200) * 60:
                            log("no time left for", tag); continue
                        try:
                            if st is None:
                                st = Studio(name, homes[name][1], g.get("env"))
                            kind = sc.get("kind", "chat")
                            if sc.get("model"):
                                st.load(sc["model"])
                            f = await (chat if kind == "chat" else getattr(kinds, kind))(pw, st, sc, tag)
                            if st.loaded: f["model"] = st.status
                        except Exception as e:
                            f = {"error": repr(e)[:600], "trace": traceback.format_exc()[-900:]}; bad += 1
                            if st is not None:
                                st.stop()
                            st = None
                        if st is not None and getattr(st, "dead", False): st = None
                        res.setdefault(key, {"refs": {s: job["refs"][g[s]]["ref"] + (" + " + job["refs"][g[s]]["patch"] if job["refs"][g[s]].get("patch") else "") for s in ("before", "after")}, "scene": {k: v for k, v in sc.items() if k != "files"}, "BEFORE": [], "AFTER": []})[label].append(f)
                        log(tag, json.dumps({k: v for k, v in f.items() if k != "model"})[:900])
                        (OUT / "result.json").write_text(json.dumps(res, indent=1))
                if st is not None:
                    st.stop()
    for k, v in res.items():
        log("SUM", k, {s: f"{sum(bool(r.get('right')) for r in v[s])} of {len(v[s])}" for s in ("BEFORE", "AFTER")})
    return 1 if bad else 0

if __name__ == "__main__":
    sys.modules["drive"] = sys.modules["__main__"]
    sys.exit(asyncio.run(main()))
