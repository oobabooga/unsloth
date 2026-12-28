"""Before and after in the real Studio page: for every pair of refs, type the turns of each scene into two builds and keep the answers.

One install serves every ref: it is editable, so a side is `git checkout REF` in the installed tree, a frontend build where the
frontend differs (kept per tree hash), an empty chat database and a fresh Studio process. Ends with OUT/result.json and one folder
of pictures per run. Plan format: README.md."""
import argparse, asyncio, json, os, re, shutil, signal, socket, sqlite3, subprocess, sys, time, traceback, urllib.error, urllib.request
from pathlib import Path
import conn_page, conn_servers, declined, memory_box

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True)
ap.add_argument("--tree", required=True, help="the checkout Studio was installed from with install.sh --local")
ap.add_argument("--home", required=True, help="UNSLOTH_STUDIO_HOME of that install")
ap.add_argument("--out", required=True)
ap.add_argument("--budget-min", type=float, default=150)
a = ap.parse_args()
T0, PLAN = time.time(), json.loads(Path(a.plan).read_text())
TREE, HOME, OUT = Path(a.tree).resolve(), Path(a.home).resolve(), Path(a.out).resolve()
VENV = HOME / "unsloth_studio" / "bin"
PASSWORD = "Ui-scenes-evidence"
SKILLS = OUT.parent / "skills_home"
BOX = None
if PLAN.get("memory"):
    BOX = memory_box.find(OUT.parent.parent)
    if BOX is None:
        raise SystemExit("no box with little memory can be made on this machine")
OUT.mkdir(parents=True, exist_ok=True)
RECORDED = OUT.parent / "recorded.json"
if any("recorded" in s for s in PLAN["scenes"].values()):  # replies played first: Studio is started by recorded.py
    RECORDED.write_text("{}")


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def sh(*cmd, cwd=TREE, env=None, check=True):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True)
    if check and p.returncode:
        raise RuntimeError(f"{cmd}: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    return p.stdout.strip()


def http(base, method, path, body=None, tok=None, timeout=1800):
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {tok}"} if tok else {})}
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            return json.loads(f.read() or b"null")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path}: {e.code} {e.read()[:600]!r}") from None


def frontend(sha):
    """dist of this ref, built once per frontend tree."""
    tree = sh("git", "rev-parse", f"{sha}:studio/frontend")
    fe, kept = TREE / "studio/frontend", OUT.parent / "dists" / tree
    if not (kept / "index.html").exists():
        node = next((p for p in (HOME / "node/bin", HOME.parent / "node/bin", Path(os.environ.get("HOME", "/")) / ".unsloth/studio/node/bin") if (p / "npm").exists()), None)
        env = {**os.environ, "PATH": f"{node}:{os.environ['PATH']}" if node else os.environ["PATH"]}
        t = time.time()
        lock = sh("git", "rev-parse", f"{sha}:studio/frontend/package.json")
        mark = OUT.parent / "npm_for"
        if mark.exists() and mark.read_text() != lock:
            sh("npm", "ci" if (fe / "package-lock.json").exists() else "install", "--no-fund", "--no-audit", "--loglevel=error", cwd=fe, env=env)
        mark.write_text(lock)
        shutil.rmtree(fe / "dist", ignore_errors=True)
        sh("npm", "run", "build", cwd=fe, env=env)
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(fe / "dist", kept)
        log("frontend", tree[:10], "built in", round(time.time() - t), "s")
    shutil.rmtree(fe / "dist", ignore_errors=True)
    shutil.copytree(kept, fe / "dist")
    return tree


class Studio:
    def __init__(self, label, sha):
        self.label, self.sha = label, sha

    def __enter__(self):
        ref, _, patch = self.sha.partition("+")
        if subprocess.run(["git", "cat-file", "-e", ref + "^{commit}"], cwd=TREE, capture_output=True).returncode:  # the head moved after the job was queued
            sh("git", "fetch", "-q", "origin", ref)
        sh("git", "checkout", "-q", "--force", "--detach", ref)
        self.sha = sh("git", "rev-parse", "HEAD")
        if patch:  # a commit that is not on GitHub: a public one plus a diff
            sh("git", "apply", "--index", Path(a.plan).resolve().parent / "patches" / patch)
            self.sha += "+" + patch
        self.frontend = frontend(sh("git", "write-tree"))
        for f in [*HOME.glob("studio.db*"), *HOME.glob("rag/rag.db*")]:
            f.unlink()
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        self.base = f"http://127.0.0.1:{port}"
        self.log = open(OUT / f"{self.label}_studio.log", "a")
        env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        env = {**env, "UNSLOTH_STUDIO_HOME": str(HOME), "PYTHONPATH": "", "UNSLOTH_STUDIO_SKILLS_HOME": str(SKILLS), "SCENE_RECORDED": str(RECORDED)}
        box, self.box = [], None
        if PLAN.get("memory"):  # Studio in a box with that much memory
            self.box = f"ws49-studio-{port}"
            few = {k: v for k, v in env.items() if k in ("PATH", "HOME", "HF_HOME", "TMPDIR", "LANG", "HSA_OVERRIDE_GFX_VERSION", "PYTHONPATH", "SCENE_RECORDED") or k.startswith("UNSLOTH_")}
            box = BOX(PLAN["memory"], self.box, few, OUT.parent.parent, TREE)
        self.p = subprocess.Popen([*box, *map(str, [VENV / "python", Path(__file__).with_name("recorded.py")] if RECORDED.exists() else [VENV / "unsloth"]), "studio", "-p", str(port)], stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        try:
            for _ in range(300):
                try:
                    http(self.base, "GET", "/api/health", timeout=3); break
                except Exception:
                    if self.p.poll() is not None:
                        raise RuntimeError(f"Studio exited, see {self.log.name}")
                    time.sleep(1)
            boot = HOME / "auth/.bootstrap_password"
            if boot.exists():
                old = boot.read_text().strip()
                t = http(self.base, "POST", "/api/auth/login", {"username": "unsloth", "password": old})
                t = http(self.base, "POST", "/api/auth/change-password", {"current_password": old, "new_password": PASSWORD}, t["access_token"])
            else:
                t = http(self.base, "POST", "/api/auth/login", {"username": "unsloth", "password": PASSWORD})
        except BaseException:
            self.__exit__()
            raise
        self.tok, self.refresh, self.loaded = t["access_token"], t.get("refresh_token", ""), None
        log(self.label, self.sha[:10], "up, frontend", self.frontend[:10])
        return self

    def load(self, name, ctx):
        if self.loaded == (name, ctx):
            return self.status
        m = PLAN["models"][name]
        body = {"model_path": m["repo"], "max_seq_length": ctx, "load_in_4bit": False, **({"gguf_variant": m["variant"]} if m.get("variant") else {}), **m.get("load", {})}
        r = http(self.base, "POST", "/api/inference/load", body, self.tok)
        idle, st = 0, {}
        while idle < 15:
            st = http(self.base, "GET", "/api/inference/status", tok=self.tok)
            if st.get("active_model") and not st.get("loading"):
                break
            idle = 0 if st.get("loading") else idle + 1
            time.sleep(2)
        else:
            raise RuntimeError(f"model did not load: {json.dumps(r)[:600]}")
        self.loaded = (name, ctx)
        self.status = {k: st.get(k) for k in ("active_model", "is_gguf", "gguf_variant", "context_length", "supports_tools", "inference_backend", "speculative_type")}
        log(self.label, "loaded", self.status)
        return self.status

    def __exit__(self, *x):
        for sig, wait in ((signal.SIGTERM, 6), (signal.SIGKILL, 1)):
            try:
                os.killpg(self.p.pid, sig)
            except ProcessLookupError:
                break
            time.sleep(wait)
        if getattr(self, "box", None):
            memory_box.run("docker", "rm", "-f", self.box); memory_box.run("systemctl", "--user", "stop", self.box + ".scope")
        self.log.close()


# The reply as shown: all of it, what stands after the last card or divider, and how many of each there are.
READ = """el => { const c = el.querySelector('.aui-assistant-message-content') || el;
 const cards = [...c.querySelectorAll('[data-slot="tool-fallback-root"],[data-slot="tool-group-root"],[data-slot="reasoning-root"],[data-testid="compaction-divider"]')];
 let answer = c.innerText; if (cards.length) { const last = cards.filter(x => !cards.some(y => y !== x && y.contains(x))).pop(); const r = document.createRange(); r.setStartAfter(last); r.setEndAfter(c.lastChild); const d = document.createElement('div'); d.style.cssText='position:absolute;left:-9999px;width:900px'; d.append(r.cloneContents()); document.body.append(d); answer = d.innerText; d.querySelectorAll('pre, textarea').forEach(x => { if (!answer.includes(x.textContent.trim())) answer += '\\n' + x.textContent }); d.remove(); }
 const box = el.getBoundingClientRect(); const y = x => { const b = x.getBoundingClientRect(); return [Math.round(b.top - box.top), Math.round(b.bottom - box.top)] };
 return { text: c.innerText, answer: answer.trim(), cards: c.querySelectorAll('[data-slot="tool-fallback-root"]').length, dividers: c.querySelectorAll('[data-testid="compaction-divider"]').length,
          card_boxes: cards.filter(x => !cards.some(y => y !== x && y.contains(x))).map(y), footer: (f => f ? y(f) : null)(el.querySelector('.aui-assistant-message-footer')), height: Math.round(box.height) } }"""


# Every message of the chat: who, its text, how many cards and dividers.
CHAT = """() => [...document.querySelectorAll('[data-role=user],[data-role=assistant]')].map(e => [e.dataset.role, (e.querySelector('.aui-assistant-message-content,.aui-user-message-content') || e).innerText.slice(0, 1500), e.querySelectorAll('[data-slot="tool-fallback-root"]').length, e.querySelectorAll('[data-testid="compaction-divider"]').length])"""


def judge(scene, replies, files=None):
    """Which of the wanted values the last answer has; `never` values make it wrong. {reply: i} wants what the model itself said in turn i."""
    answer = replies[-1]["answer"]
    flat = re.sub(r"[*`_]", "", answer).replace(",", "")
    hits = []
    for w in scene["right"]:
        want = w["want"]
        if w.get("file"):  # looked for in a file the chat has written
            hits.append(bool(re.search(want, (files or {}).get(w["file"], ""), re.S)))
            continue
        if isinstance(want, dict):
            said = re.sub(r"[*`_\"“”.]", "", replies[want["reply"]]["answer"]).strip().splitlines()
            want = re.escape(said[-1].strip()) if said else r"(?!)"
        text = re.sub(r"[*`_]", "", replies[w["at"]]["answer"]).replace(",", "") if "at" in w else re.sub(r"[*`\\]", "", answer) if "_" in str(w["want"]) else flat  # asked for in an earlier turn; a name with a line in it
        hits.append(bool(re.search(want, text, re.I | re.S)))
    never = [n for n in scene.get("never", []) if re.search(n, flat, re.I)]
    return {"right": 0 if never else sum(hits), "of": len(hits), "missing": [w["name"] for w, h in zip(scene["right"], hits) if not h], "never": never}


def sent(r):
    """What a request to the model really carried."""
    keys = ("enable_tools", "enabled_tools", "permission_mode", "enable_thinking", "reasoning_effort", "preserve_thinking", "context_overflow", "context_policy", "temperature", "top_p", "top_k", "min_p", "max_tokens", "auto_compact_percent", "max_tool_calls_per_message")
    return {**{q: r.get(q) for q in keys if q in r}, "has_thread": bool(r.get("thread_id")), "messages": len(r.get("messages") or [])}


def wrong_settings(scene, reqs, stored, saved):
    """The settings that did not reach the model as the scene wants them; a run with any does not count."""
    bad, tools = [], scene.get("tools", [])
    for i, r in enumerate(reqs):
        on = set(r.get("enabled_tools") or []) if r.get("enable_tools") is not False else set()
        for kind, names in (("code", {"python", "terminal"}), ("web", {"web_search"})):
            if bool(on & names) != (kind in tools):
                bad.append(f"request {i}: {kind} tools {'on' if on & names else 'off'}")
        if tools and r.get("permission_mode") != scene.get("permission", "off"):
            bad.append(f"request {i}: permission mode {r.get('permission_mode')}")
        if "enable_thinking" in r and bool(r["enable_thinking"]) != bool(scene.get("thinking")):
            bad.append(f"request {i}: thinking {r['enable_thinking']}")
    if not reqs:
        bad.append("no request was seen")
    if stored != saved:
        bad.append(f"chat stored on the server: {stored}, wanted {saved}")
    return bad


def public_turns(spec):
    """A chat put together on this machine from a public dataset: {repo, file, turns: [[question, session, turn] or a message], sha}."""
    import hashlib
    code = f"from huggingface_hub import hf_hub_download as d; print(d({spec['repo']!r}, {spec['file']!r}, repo_type='dataset'))"
    rows = json.loads(Path(sh(VENV / "python", "-c", code).splitlines()[-1]).read_text())
    out = [t if isinstance(t, dict) else {k: rows[t[0]]["haystack_sessions"][t[1]][t[2]][k] for k in ("role", "content")} for t in spec["turns"]]
    sha = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    if sha != spec["sha"]:
        raise RuntimeError(f"the chat from the dataset is another one: {sha}")
    return out


def threads(s):
    return [t.get("id") for t in (http(s.base, "GET", "/api/chat/threads", tok=s.tok) or {}).get("threads", [])]


def search_model(s):
    """Whether the model for the search by meaning is in memory."""
    m = http(s.base, "GET", "/api/settings/embedding-model", tok=s.tok)
    return {k: m.get(k) for k in ("embedding_model", "loaded", "backend_loaded")}


async def import_chat(page, s, chat, folder):
    """Settings, Import & export, Import chats, Import, Files: the way a user takes. Returns the new chat's id and what the page said."""
    file = folder / "import.json"; file.write_text(json.dumps(chat.get("backup") or {"title": chat["title"], "messages": chat["messages"]}, ensure_ascii=False))
    old, said = set(threads(s)), ""
    try:
        await page.goto(f"{s.base}/chat", wait_until="domcontentloaded")
        await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000)
        await page.wait_for_timeout(3500)
        for b in ("Skip", "Got it", "Close"):
            x = page.get_by_role("dialog").get_by_role("button", name=b)
            if await x.count():
                await x.first.click()
        await page.goto(f"{s.base}/settings", wait_until="domcontentloaded")
        dialog = page.get_by_role("dialog").filter(has_text="Import & export").first
        await dialog.wait_for(state="visible", timeout=60_000)
        await dialog.get_by_role("button", name="Import & export", exact=True).first.click()
        row = dialog.get_by_text("Import chats", exact=True).first
        await row.scroll_into_view_if_needed(timeout=20_000)
        await dialog.locator("button", has_text=re.compile(r"^\s*Import\s*$")).last.click()
        async with page.expect_file_chooser(timeout=20_000) as chosen:
            await page.get_by_role("menuitem", name=re.compile("^Files")).click()
        await (await chosen.value).set_files(str(file))
        for _ in range(60):
            toast = page.locator("[data-sonner-toast]")
            said = " | ".join(await toast.all_inner_texts()) if await toast.count() else said
            if set(threads(s)) - old and "mporting" not in said:
                break
            await page.wait_for_timeout(500)
        await page.screenshot(path=str(folder / "import.png"))
    except Exception as e:
        said = f"FAILED {e!r}"[:600]
        await page.screenshot(path=str(folder / "import_failed.png"))
    new = sorted(set(threads(s)) - old)
    return (new[0] if len(new) == 1 else None), said


SED = re.compile(r"""\s*sed[ \t]+-n[ \t]+(['"]?)(\d+),(\d+|\$)p\1[ \t]+([^\s'"|;&<>()$`*?\\\[\]{}#!]+)\s*""")


def cut_read(msgs):
    """The first `sed -n 'A,Bp' FILE` whose output was cut, and the call after it: does that one go on at A + lines shown?"""
    calls = []
    for m in msgs:
        for p in (m.get("content") or []) if m.get("role") == "assistant" else []:
            if isinstance(p, dict) and p.get("type") == "tool-call":
                a = p.get("args") or {}
                if not a and p.get("argsText"):
                    try: a = json.loads(p["argsText"])
                    except ValueError: a = {}
                t = p.get("result"); t = t if isinstance(t, str) else (t or {}).get("text") or json.dumps(t, ensure_ascii=False)
                calls.append((p.get("toolName"), a.get("command") if isinstance(a.get("command"), str) else json.dumps(a, ensure_ascii=False)[:400], t))
    out = {"calls": [[n, c[:300], len(t)] for n, c, t in calls], "found": False}
    for i, (n, c, t) in enumerate(calls):
        m, w = SED.fullmatch(c) if n == "terminal" else None, re.search(r"chars for the model; showing lines 1-(\d+) of (\d+)", t)
        if m and w:
            right = int(m[2]) + int(w[1]); nxt = calls[i + 1] if i + 1 < len(calls) else None; q = SED.fullmatch(nxt[1]) if nxt and nxt[0] == "terminal" else None
            out.update(found=True, at=i, command=c, shown=int(w[1]), right_line=right, hint=t[t.rfind("... (truncated"):][:500], next=nxt and nxt[1][:400], next_line=int(q[2]) if q else None, goes_on=bool(q and q[4] == m[4] and int(q[2]) == right))
            break
    return out


async def shoot_cards(page, reply, folder, width, wanted):
    """Opens the cards with these commands, in this order, and photographs each at its start and at its end."""
    await page.set_viewport_size({"width": width, "height": 4200}); await page.wait_for_timeout(500)
    for g in await reply.locator('[data-slot="tool-group-trigger"]').all():
        if await g.get_attribute("data-state") != "open":
            await g.click(); await page.wait_for_timeout(300)
    flat, got, cards = lambda x: re.sub(r"\s+", "", x), [], await reply.locator('[data-slot="tool-fallback-root"]').all()
    at = 0
    for name, command in wanted:
        for i in range(at, len(cards)):
            t = cards[i].locator('[data-slot="tool-fallback-trigger"]').first
            if await t.get_attribute("data-state") != "open":
                await t.click(); await page.wait_for_timeout(500)
            text = await cards[i].inner_text()
            if flat(command)[:60] not in flat(text):
                await t.click(); await page.wait_for_timeout(150); continue
            for what, to in (("top", "0"), ("end", "x.scrollHeight")):
                await cards[i].evaluate("el => { for (const x of el.querySelectorAll('*')) if (x.scrollHeight > x.clientHeight + 4) x.scrollTop = %s; el.scrollIntoView({block: 'center'}) }" % to)
                await page.wait_for_timeout(400); await cards[i].screenshot(path=str(folder / f"{name}_{what}.png"))
            got.append([name, i, text[:600], text[-600:]]); at = i + 1
            break
    return got


async def edit_message(page, asked, old, new, folder):
    try:
        msg, seen, found = None, [], False
        for back in range(1, 9):  # a message out of view has no text for inner_text: from the last one upwards, each brought into view
            n = await asked.count()
            if n < back: break
            msg = asked.nth(n - back)
            await msg.evaluate("el => el.scrollIntoView({block: 'start'})"); await page.wait_for_timeout(700)
            seen.append((await msg.text_content() or "")[:80])
            found = old in (await msg.text_content() or "")
            if found: break
        if not found:
            raise RuntimeError(f"the question to edit is not on the page: {seen}")
        await msg.evaluate("el => el.scrollIntoView({block: 'center'})"); await page.wait_for_timeout(500)
        await msg.hover(position={"x": 20, "y": 12}); await page.wait_for_timeout(600)  # its buttons are there only while the mouse is on it
        button = msg.locator(".aui-user-action-edit").first
        if not await button.count():
            await msg.focus(); await page.wait_for_timeout(600)
        try: await button.click(timeout=5000)
        except Exception: await button.evaluate("el => el.click()", timeout=5000)
        field = page.locator(".aui-edit-composer-input").first
        await field.wait_for(state="visible", timeout=10_000)
        await field.fill(new); await page.wait_for_timeout(300)
        await page.locator(".aui-edit-composer-root").first.get_by_role("button", name="Send", exact=True).click()
        for _ in range(40):
            await page.wait_for_timeout(250)
            if not await field.count() and new in (await asked.last.text_content() or ""): return
        raise RuntimeError("the edited question was not sent")
    except Exception:
        await page.screenshot(path=str(folder / "edit_failed.png")); raise


async def one_run(pw, s, name, scene, run, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for old in (HOME / "sandbox").glob("*"):  # what an earlier chat left in its folder would help this one
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() and not old.is_symlink() else None
    saved = scene.get("chat", "saved") == "saved"
    now, tid = int(time.time() * 1000), f"scene-{name}-{s.label}-{run}-{int(time.time())}".lower().replace("_", "-")
    if saved and not scene.get("import"):
        http(s.base, "POST", "/api/chat/threads", {"id": tid, "title": "New chat", "modelType": "base", "modelId": "", "createdAt": now, "updatedAt": now}, s.tok)
        before = None
        for i, m in enumerate(scene.get("history", [])):  # an earlier chat, as an import would leave it
            mid = f"{tid}-h{i}"
            http(s.base, "PUT", f"/api/chat/threads/{tid}/messages/{mid}", {"id": mid, "threadId": tid, "parentId": before, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": now - 10_000_000 + i * 1000}, s.tok)
            before = mid
        if scene.get("files"):
            wd = HOME / "sandbox" / tid
            for rel, text in scene["files"].items():
                (wd / rel).parent.mkdir(parents=True, exist_ok=True)
                (wd / rel).write_text(text)
            (wd / ".unsloth_sandbox").write_text(tid)
            got = http(s.base, "GET", f"/api/inference/sandbox/{tid}", tok=s.tok)["path"]
            assert os.path.realpath(got) == os.path.realpath(wd), (got, wd)
    elif scene.get("files"):
        raise RuntimeError("a temporary chat has no folder to put files in beforehand")
    tools = scene.get("tools", []); kills0 = memory_box.kills()
    seed = {"unsloth_auth_token": s.tok, "unsloth_auth_refresh_token": s.refresh, "unsloth_chat_permission_mode": scene.get("permission", "off"), "unsloth_chat_code_tools_enabled": str("code" in tools).lower(),
            "unsloth_chat_tools_enabled": str("web" in tools).lower(), "unsloth_chat_reasoning_enabled": str(bool(scene.get("thinking"))).lower(), **scene.get("local_storage", {})}
    # From the second chat on, the server's copy of these settings wins over the browser's: write both, and check below what was really sent.
    chosen = {"codeToolsEnabled": "code" in tools, "toolsEnabled": "web" in tools, "reasoningEnabled": bool(scene.get("thinking")), "permissionMode": scene.get("permission", "off"), "autoTitle": False, **scene.get("settings", {})}
    http(s.base, "PUT", "/api/chat/settings", chosen, s.tok)
    kept = http(s.base, "GET", "/api/chat/settings", tok=s.tok)
    kept = kept.get("settings", kept)
    wrong = {q: kept.get(q) for q, v in chosen.items() if kept.get(q) != v}
    if wrong:
        raise RuntimeError(f"the server did not take the chat settings: {wrong}")
    br = await pw.chromium.launch()
    try:
        ctx = await br.new_context(viewport={"width": scene.get("width", 900), "height": 1400}, device_scale_factor=2)
        await ctx.add_init_script(f"(()=>{{const s={json.dumps(seed)};for(const k in s)localStorage.setItem(k,s[k])}})()")
        page = await ctx.new_page()
        bodies = []
        page.on("request", lambda r: bodies.append(r.post_data) if r.method == "POST" and r.url.split("?")[0].endswith(("/chat/completions", "/inference/chat-runs")) else None)
        about = {}
        if scene.get("import"):
            chat = dict(scene["import"])
            if chat.get("public"):
                chat["messages"] = public_turns(chat["public"])
            tid, about["import"] = await import_chat(page, s, chat, folder)
            if not tid and chat.get("backup"):
                raise RuntimeError(f"the backup was not restored: {about['import']}")
            if not tid:  # the answers still count, the import does not: the chat goes into the store as the dialog would leave it
                log("the chat was not imported", about["import"]); about["import"] = "NOT IMPORTED, stored directly. " + about["import"]
                tid = f"scene-{name}-{s.label}-{run}-{int(time.time())}".lower().replace("_", "-"); before = None
                http(s.base, "POST", "/api/chat/threads", {"id": tid, "title": chat["title"], "modelType": "base", "modelId": "", "createdAt": now - 10_000_000, "updatedAt": now}, s.tok)
                for i, m in enumerate(chat["messages"]):
                    http(s.base, "PUT", f"/api/chat/threads/{tid}/messages/{tid}-h{i}", {"id": f"{tid}-h{i}", "threadId": tid, "parentId": before, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": now - 10_000_000 + i * 1000}, s.tok)
                    before = f"{tid}-h{i}"
            got = http(s.base, "GET", f"/api/chat/threads/{tid}/messages", tok=s.tok)["messages"]
            if chat.get("backup"):
                chat["messages"] = [{"role": m["role"], "content": "".join(p.get("text", "") for p in m["content"])} for m in chat["backup"]["messages"]]
                about["files_stored"] = [a["name"] for m in got for a in m.get("attachments") or []]
                about["files_whole"] = [a["name"] for m in chat["backup"]["messages"] for a in m.get("attachments") or []] == about["files_stored"]
            about["import_whole"] = [(m["role"], "".join(p.get("text", "") for p in m["content"])) for m in got] == [(m["role"], m["content"]) for m in chat["messages"]]
            about["search_model_before"] = search_model(s)
        link = scene.get("connection")
        if link:
            at = conn_servers.address(link["name"], HOME, VENV, TREE, OUT, Path(a.plan).resolve().parent, cold=link.get("cold", False))
            about["added"] = await conn_page.add_connection(page, s.base, folder, link["kind"], at["url"], at["key"], link["model"])
        await page.goto(f"{s.base}/chat" + (f"?thread={tid}" if saved else ""), wait_until="domcontentloaded")
        box = page.get_by_role("textbox", name="Message input").first
        await box.wait_for(state="visible", timeout=90_000)
        await page.wait_for_timeout(10_000 if scene.get("history") or scene.get("import") else 3500)
        for b in ("Skip", "Got it", "Close"):
            x = page.get_by_role("dialog").get_by_role("button", name=b)
            if await x.count():
                await x.first.click()
        if not saved:
            await page.get_by_role("button", name="Turn on temporary chat").first.click()
            await page.get_by_role("button", name="Turn off temporary chat").first.wait_for(state="visible", timeout=10_000)
        stop, asked, replies, shots = page.locator('button[aria-label*="Stop"]'), page.locator("[data-role=user]"), [], []
        if link:
            for b in ("Later", "Dismiss"):  # notices that would cover the picker
                x = page.get_by_role("button", name=b, exact=True)
                if await x.count(): await x.first.click()
            about["switch"] = await conn_page.pick(page, folder, link["model"]); t_pick = about["picked_at"] = time.time()
        t_run, done, allowed = time.time(), True, 0
        if RECORDED.exists():
            rec = scene.get("recorded")
            RECORDED.write_text(json.dumps({"run": f"{s.label} {name} {run}", "seed": run, "asked": scene["turns"][0], "replies": rec}) if rec is not None else "{}")
        for k, say in enumerate(scene["turns"]):
            if link and k:  # what the switch shows before the second question, and how long that took after the pick
                about["switch"] += await conn_page.watch(page, folder, t_pick, link.get("wait_s", 60))
            edits = (scene.get("edits") or {}).get(str(k))
            if edits is not None:  # back to an earlier question, by its Edit button; what came after it stays on the branch that is left
                await edit_message(page, asked, scene["turns"][edits], say, folder)
            else:
                await box.click()
                await box.fill(say)
                await box.press("Enter")
            t0, quiet, need = time.time(), 0, 8 if tools else 3
            while time.time() - t0 < scene.get("turn_s", 600) and quiet < need:
                await page.wait_for_timeout(700)
                busy = await stop.count() and await stop.first.is_visible()
                # Some calls ask in every permission mode (a shell inside a shell). A user would allow them: so does this, and counts it.
                allow = page.locator("[data-role=assistant]").get_by_role("button", name="Allow", exact=True)
                deny = page.locator("[data-role=assistant]").get_by_role("button", name="Deny", exact=True)
                if scene.get("deny") and await deny.count():
                    try: await deny.first.click(timeout=3000); about["denied"] = about.get("denied", 0) + 1
                    except Exception: pass  # answered already, its button is on the way out
                    quiet = 0; continue
                if await allow.count():
                    if scene.get("ask_shot"):  # the question as it stands in the chat, before it is answered
                        await page.wait_for_timeout(1200); q = page.locator("[data-role=assistant]").last
                        about.setdefault("questions", []).append((await q.inner_text())[-600:]); about.setdefault("asked_turns", []).append(k)
                        await q.screenshot(path=str(folder / f"question_{len(about['questions'])}.png")); await page.screenshot(path=str(folder / f"question_{len(about['questions'])}_page.png"))
                    if scene.get("ask_shot"): about.setdefault("buttons", []).append([t for t in [(await x.inner_text()).strip() or await x.get_attribute("aria-label") for x in await q.get_by_role("button").all()] if t in ("Allow", "Always allow", "Deny", "More ways to allow")])
                    if scene.get("reload_question") and "after_reload" not in about:  # the page loaded anew while the question stands
                        await page.reload(wait_until="domcontentloaded")
                        try:
                            await allow.first.wait_for(state="visible", timeout=60_000); await page.wait_for_timeout(2500); q = page.locator("[data-role=assistant]").last
                            about["after_reload"] = {"text": (await q.inner_text())[-600:], "buttons": [t for t in [(await x.inner_text()).strip() or await x.get_attribute("aria-label") for x in await q.get_by_role("button").all()] if t in ("Allow", "Always allow", "Deny", "More ways to allow")]}
                            await q.screenshot(path=str(folder / "question_reloaded.png"))
                        except Exception as e:
                            about["after_reload"] = f"NO QUESTION {e!r}"[:300]; await page.screenshot(path=str(folder / "question_reloaded.png")); quiet = 0; continue
                    always = page.locator("[data-role=assistant]").get_by_role("button", name="Always allow", exact=True)
                    await (always if scene.get("always_at") == k and await always.count() else allow).first.click(); allowed += 1; quiet = 0; continue
                quiet = quiet + 1 if await page.locator("[data-role=assistant]").count() and await asked.count() and not busy else 0
            done = done and quiet >= need
            await page.wait_for_timeout(700)
            last = page.locator("[data-role=assistant]").last
            got = await last.evaluate(READ)
            if scene.get("clip_last"):  # the notices of a compaction on the whole page: one stands above the reply, not in it
                about.setdefault("notices_on_page", []).append(await page.locator('[data-testid="compaction-divider"]').count())
            replies.append({"asked": say, "sent_at": t0, "seconds": round(time.time() - t0, 1), **got})
            if k in scene.get("shots", []) or k == len(scene["turns"]) - 1:
                for x in await page.get_by_role("button", name="Later", exact=True).all():  # the notice about runtime updates lies over the answer: a user puts it off
                    try: await x.click(timeout=3000); await page.wait_for_timeout(800)
                    except Exception as e: log("notice not put off", repr(e)[:120])
                await page.mouse.move(2, 2)
                for _ in range(20):  # a notice in the corner would cover the request
                    if not await page.locator("[data-sonner-toast]").count():
                        break
                    await page.wait_for_timeout(1000)
                bub = asked.last.locator(".aui-user-message-content").first
                if edits is not None:  # the message with the arrows between its versions
                    try:
                        await asked.last.evaluate("el => el.scrollIntoView({block: 'center'})"); await asked.last.hover(); await page.wait_for_timeout(600)
                        await asked.last.screenshot(path=str(folder / f"{k:02d}_versions.png")); about["versions"] = await asked.last.inner_text()
                    except Exception as e: about["versions"] = repr(e)[:200]
                    await page.mouse.move(2, 2)
                for what, loc in (("asked", bub), ("reply", last)):
                    bb = await loc.bounding_box() or {"height": 1400}
                    await page.set_viewport_size({"width": scene.get("width", 900), "height": int(min(9000, max(1400, bb["height"] + 900)))})
                    await page.wait_for_timeout(600)
                    if what == "reply":
                        replies[-1].update({q: v for q, v in (await loc.evaluate(READ)).items() if q in ("card_boxes", "footer", "height")})
                    # In the middle of the view, else the bar at the top of the page covers its first lines.
                    await loc.evaluate("el => el.scrollIntoView({block: 'center'})")
                    await page.wait_for_timeout(300)
                    await loc.screenshot(path=str(folder / f"{k:02d}_{what}.png"))
                if scene.get("clip_last") and k == len(scene["turns"]) - 1:  # from the end of the reply before to the end of this one, as the page shows it
                    up, (u, l) = scene["clip_last"], [await x.bounding_box() for x in (asked.last, last)]
                    await page.set_viewport_size({"width": scene.get("width", 900), "height": int(min(9000, l["y"] + l["height"] - u["y"] + up + 700))}); await page.wait_for_timeout(600)
                    await last.evaluate("el => el.scrollIntoView({block: 'end'})"); await page.wait_for_timeout(500)
                    u, l = [await x.bounding_box() for x in (asked.last, last)]; top = max(60, u["y"] - up)
                    await page.screenshot(path=str(folder / "together.png"), clip={"x": l["x"], "y": top, "width": l["width"], "height": l["y"] + l["height"] - top})
                await page.set_viewport_size({"width": scene.get("width", 900), "height": 1400})
        if not done and await stop.count():  # still at work when its time is over: a user would stop it, and the next run needs the model
            await stop.first.click(); await page.wait_for_timeout(8000)
        if scene.get("stats"):  # the thought opened, and the card with tokens and seconds that the figure under a reply shows
            try:
                await page.set_viewport_size({"width": scene.get("width", 900), "height": 4200})
                head = last.locator('[data-slot="reasoning-trigger"]').first
                if await head.count():
                    if await head.get_attribute("data-state") != "open":
                        await head.click()
                    await page.wait_for_timeout(1500)
                    await last.evaluate("el => el.scrollIntoView({block: 'center'})")
                    await page.wait_for_timeout(300)
                    replies[-1]["opened"] = await last.evaluate(READ)
                await last.screenshot(path=str(folder / "opened.png"))
                await last.locator('[data-slot="message-timing-trigger"]').first.hover()
                card = page.locator('[data-slot="tooltip-content"]').last
                await card.wait_for(state="visible", timeout=8000)
                await page.wait_for_timeout(600)
                replies[-1]["stats"] = await card.inner_text()
                await card.screenshot(path=str(folder / "stats.png"))
            except Exception as e:
                log("no statistics", repr(e)[:300])
            await page.mouse.move(2, 2)
        if (scene.get("import") or {}).get("backup"):  # the messages with a file, as the page shows them
            try:
                withfile = page.locator("[data-role=user]").filter(has=page.locator(".aui-attachment-root"))
                about["files_shown"] = await withfile.count()
                if about["files_shown"]:
                    await withfile.first.evaluate("el => el.scrollIntoView({block: 'center'})"); await page.wait_for_timeout(1200)
                    await withfile.first.screenshot(path=str(folder / "file_message.png")); await page.screenshot(path=str(folder / "file_page.png"))
                    about["file_text"] = (await withfile.first.inner_text())[:200]
                await last.evaluate("el => el.scrollIntoView({block: 'center'})"); await page.wait_for_timeout(500)
            except Exception as e:
                about["files_shown"] = repr(e)[:200]
        if scene.get("look_for"):  # anywhere on the page at the end, with the words around it
            body = await page.evaluate("document.body.innerText"); m = re.search(scene["look_for"], body)
            about["found_on_page"] = body[max(0, m.start() - 100):m.end() + 300] if m else None
            await page.screenshot(path=str(folder / "page_end.png"))
        was = await page.evaluate(CHAT) if scene.get("reload") else None
        if scene.get("open"):  # the first cards opened, each at the end of its text
            try:
                for g in await last.locator('[data-slot="tool-group-trigger"]').all():
                    await g.click(); await page.wait_for_timeout(300)
                if scene.get("calls_shot"):  # the reply with the list of its calls
                    await page.set_viewport_size({"width": scene.get("width", 900), "height": 9000}); await page.wait_for_timeout(600)
                    await last.screenshot(path=str(folder / "calls.png"))
                for i, card in enumerate((await last.locator('[data-slot="tool-fallback-root"]').all())[slice(scene["open"], None) if scene["open"] < 0 else slice(scene["open"])]):  # below 0: the last ones
                    await card.locator('[data-slot="tool-fallback-trigger"]').first.click()
                    await page.wait_for_timeout(700)
                    await card.evaluate("el => { for (const x of el.querySelectorAll('*')) if (x.scrollHeight > x.clientHeight + 4) x.scrollTop = x.scrollHeight; el.scrollIntoView({block: 'center'}) }")
                    await page.wait_for_timeout(300)
                    if scene.get("tops"):  # and once at the start of its text
                        await card.evaluate("el => { for (const x of el.querySelectorAll('*')) if (x.scrollTop) x.scrollTop = 0 }"); await page.wait_for_timeout(300)
                        await card.screenshot(path=str(folder / f"top_{i}.png"))
                        await card.evaluate("el => { for (const x of el.querySelectorAll('*')) if (x.scrollHeight > x.clientHeight + 4) x.scrollTop = x.scrollHeight }"); await page.wait_for_timeout(300)
                    await card.screenshot(path=str(folder / f"open_{i}.png"))
                    replies[-1].setdefault("opened_cards", []).append(await card.inner_text())
                if scene.get("ask_shot"):
                    await last.screenshot(path=str(folder / "opened_reply.png"))
            except Exception as e:
                log("cards not opened", repr(e)[:200])
        if scene.get("reload"):  # the chat as the page shows it, and again after loading the page anew
            try:
                url = page.url
                await page.reload(wait_until="domcontentloaded")
                await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000)
                for _ in range(40):
                    await page.wait_for_timeout(1000); now_shown = await page.evaluate(CHAT)
                    if len(now_shown) >= len(was): break
                await page.wait_for_timeout(2500); now_shown = await page.evaluate(CHAT)
                (folder / "reload.json").write_text(json.dumps({"url": url, "url_after": page.url, "before": was, "after": now_shown}, indent=1, ensure_ascii=False))
                await page.set_viewport_size({"width": scene.get("width", 900), "height": 1400})
                await page.locator("[data-role=assistant]").last.evaluate("el => el.scrollIntoView({block: 'end'})"); await page.wait_for_timeout(500)
                await page.screenshot(path=str(folder / "reload.png"))
                about["reload_same"] = was == now_shown
            except Exception as e:
                about["reload_same"] = f"FAILED {e!r}"[:300]; await page.screenshot(path=str(folder / "reload.png"))
        if saved:  # judged by the stored message: the page's text leaves out code blocks that are not drawn yet
            msgs = http(s.base, "GET", f"/api/chat/threads/{tid}/messages", tok=s.tok)
            (folder / "messages.json").write_text(json.dumps(msgs, indent=1, ensure_ascii=False))
            timings = [((m.get("metadata") or {}).get("serverTimings") or {}) for m in msgs["messages"] if m["role"] == "assistant"]
            about["first_token_s"] = [round((((m.get("metadata") or {}).get("timing") or {}).get("firstTokenTime") or 0) / 1000, 2) for m in msgs["messages"] if m["role"] == "assistant"]
            about["written"] = [{"tokens": t.get("predicted_n"), "seconds": round((t.get("predicted_ms") or 0) / 1000, 1), "read": t.get("prompt_n")} for t in timings]
            told, last_one = [], ([m for m in msgs["messages"] if m["role"] == "assistant"] or [{}])[-1]
            if scene.get("edits"):  # the store holds every branch: the newest reply counts
                last_one = max((m for m in msgs["messages"] if m["role"] == "assistant"), key=lambda m: m.get("createdAt") or 0)
            for part in last_one.get("content") or []:
                told = [] if part.get("type") == "tool-call" else told + [part["text"]] if part.get("type") == "text" else told
            shown = replies[-1]["answer"]
            text = "\n".join(told)  # an error on the page is not in the stored text: keep it
            extra = any(re.search(n, shown, re.I) and not re.search(n, text, re.I) for n in scene.get("never", []))
            replies[-1]["answer"] = text + ("\n" + shown if extra else "") or shown
        if scene.get("deny") and saved:
            about["declined"] = c = declined.read(msgs["messages"], HOME / "sandbox" / tid)
            first = sorted({*range(min(8, len(c["calls"]))), *c["markers"][:1]})
            try: c["cards"] = await shoot_cards(page, last, folder, scene.get("width", 900), [(f"card{i:02d}", c["calls"][i]["says"]) for i in first])
            except Exception as e: c["cards"] = repr(e)[:400]
        if scene.get("ask_shot") and saved:  # every call of the chat, as it was stored
            about["calls"] = [{"name": q.get("toolName"), "args": q.get("args"), "result": str((q.get("result") or {}).get("text") if isinstance(q.get("result"), dict) else q.get("result"))[:400]} for m in msgs["messages"] if m["role"] == "assistant" for q in m["content"] if q.get("type") == "tool-call"]
        if scene.get("cut_read") and saved:
            about["cut_read"] = c = cut_read(msgs["messages"])
            if c["found"]:
                try: c["cards"] = await shoot_cards(page, last, folder, scene.get("width", 900), [("cut", c["command"]), *([("next", c["next"])] if c["next"] else [])])
                except Exception as e: c["cards"] = repr(e)[:400]
        for step, say in enumerate(scene.get("after", [])):  # more questions, behind the one that counts
            try:
                if say == "RELOAD":  # the page loaded anew: every message, card and divider as before?
                    for _ in range(20):  # the cards opened for the pictures are closed again
                        x = page.locator('[data-slot="tool-fallback-trigger"][data-state="open"]')
                        if not await x.count(): break
                        await x.first.click(); await page.wait_for_timeout(300)
                    await page.wait_for_timeout(800); was = await page.evaluate(CHAT); await page.reload(wait_until="domcontentloaded")
                    await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(12_000)
                    now_shown = await page.evaluate(CHAT); about["reload_same"] = was == now_shown
                    (folder / "reload.json").write_text(json.dumps({"before": was, "after": now_shown}, indent=1, ensure_ascii=False)); await page.screenshot(path=str(folder / "reload.png"))
                    (folder / f"messages_{step}_reloaded.json").write_text(json.dumps(http(s.base, "GET", f"/api/chat/threads/{tid}/messages", tok=s.tok), indent=1, ensure_ascii=False))
                    continue
                n = await page.locator("[data-role=assistant]").count(); box = page.get_by_role("textbox", name="Message input").first
                await box.click(); await box.fill(say); await box.press("Enter"); t0, quiet = time.time(), 0
                while time.time() - t0 < 300 and quiet < 6:
                    await page.wait_for_timeout(700)
                    quiet = quiet + 1 if await page.locator("[data-role=assistant]").count() > n and not (await stop.count() and await stop.first.is_visible()) else 0
                msgs = http(s.base, "GET", f"/api/chat/threads/{tid}/messages", tok=s.tok)
                (folder / "messages_after.json").write_text(json.dumps(msgs, indent=1, ensure_ascii=False))
                (folder / f"messages_{step}.json").write_text(json.dumps(msgs, indent=1, ensure_ascii=False))
                (folder / "chat_after.json").write_text(json.dumps(await page.evaluate(CHAT), indent=1, ensure_ascii=False))
                about["after"] = "asked" if quiet >= 6 else "not finished"
            except Exception as e:
                about["after"] = f"FAILED {e!r}"[:300]
        if link and run == 1 and link["name"] != "scripted":
            about["by_hand"] = await conn_page.by_hand(page, folder)
        files = {}
        for rel in scene.get("keep", []):  # files of the chat's folder as they are at the end
            src = HOME / "sandbox" / tid / rel
            if src.is_file():
                files[rel] = src.read_text(errors="replace"); (folder / Path(rel).name).write_text(files[rel])
        facts = {"run": run, "finished": done, "seconds": round(time.time() - t_run, 1), **judge(scene, replies, files), "cards": sum(r["cards"] for r in replies), "allowed": allowed,
                 "dividers": sum(r["dividers"] for r in replies), "answer": replies[-1]["answer"][:1500]}
        if scene.get("check"):  # right = this program ends well in the chat's folder, with its test files as they were
            wd = HOME / "sandbox" / tid
            for rel in scene["check"]["restore"]: (wd / rel).write_text(scene["files"][rel])
            lim = lambda: __import__("resource").setrlimit(__import__("resource").RLIMIT_AS, (1 << 30, 1 << 30))
            try: ok = subprocess.run(["python3", *scene["check"]["run"]], cwd=wd, capture_output=True, timeout=30, preexec_fn=lim).returncode == 0
            except subprocess.TimeoutExpired: ok = False
            facts.update(right=int(ok), of=1, missing=[] if ok else ["the check"])
        facts["kernel_kills"] = memory_box.kills() - kills0
        if "search_model_before" in about:
            about["search_model_after"] = search_model(s)
        facts.update(about)
        if "recorded" in scene:
            facts["recorded"] = json.loads(Path(str(RECORDED) + ".served").read_text())
            if facts["recorded"].get("served") != len(scene["recorded"]):
                facts["error"] = f"the recorded replies were not all used: {facts['recorded']}"
        reqs = [q.get("requestPayload") or q for q in (json.loads(x) for x in bodies if x)]  # a saved chat starts a run, with the request inside
        facts["requests"] = [sent(r) for r in reqs]
        if scene.get("bodies"):  # the requests as the page sent them
            (folder / "bodies.json").write_text(json.dumps([json.loads(x) for x in bodies if x], indent=1, ensure_ascii=False))
        stored = [t.get("id") for t in (http(s.base, "GET", "/api/chat/threads", tok=s.tok) or {}).get("threads", [])]
        facts["chat_stored"] = tid in stored if saved else bool(stored)
        facts["settings_wrong"] = wrong_settings(scene, facts["requests"], facts["chat_stored"], saved)
        (folder / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))
        return facts
    finally:
        await br.close()
        if saved:
            try:
                http(s.base, "DELETE", "/api/chat/threads", {"ids": [tid]}, s.tok)
            except Exception as e:
                log("could not delete the chat", str(e)[:200])


async def side(label, sha, pair, res):
    """Scenes of one side in one Studio; one marked "fresh" gets a new Studio and empty databases for every run (background work of a run would help the next)."""
    from playwright.async_api import async_playwright
    names = sorted(pair["scenes"], key=lambda n: (PLAN["scenes"][n]["model"], PLAN["scenes"][n].get("ctx", 4096)))
    runs = range(1, pair.get("runs", PLAN.get("runs", 5)) + 1)
    together = [(n, k) for n in names if not PLAN["scenes"][n].get("fresh") for k in runs]
    groups = ([together] if together else []) + [[(n, k)] for n in names if PLAN["scenes"][n].get("fresh") for k in runs]
    async with async_playwright() as pw:
        for group in groups:
            with Studio(label, sha) as s:
                out = res.setdefault(label, {"sha": s.sha, "frontend": s.frontend, "scenes": {}})
                for name, run in group:
                    if (time.time() - T0) / 60 > a.budget_min:
                        log("time budget is used up"); return
                    scene = PLAN["scenes"][name]
                    kept = out["scenes"].setdefault(name, {"runs": []})
                    if kept.get("error"):
                        continue
                    if run == 1 or scene.get("fresh"):
                        shutil.rmtree(SKILLS, ignore_errors=True)
                        SKILLS.mkdir(parents=True)
                        for rel, text in scene.get("skills", {}).items():
                            (SKILLS / rel).parent.mkdir(parents=True, exist_ok=True)
                            (SKILLS / rel).write_text(text)
                    try:
                        kept["status"] = {"connection": scene["connection"]} if scene.get("connection") else s.load(scene["model"], scene.get("ctx", 4096))
                    except Exception as e:
                        log(label, name, "LOAD FAILED", repr(e)[:600]); kept["error"] = repr(e)[:600]
                        continue
                    if scene.get("warm") and not getattr(s, "warmed", None):  # one run that does not count loads the model for the search by meaning, as in an install that has been used
                        try:
                            await one_run(pw, s, name, scene, 0, OUT / str(pair["pr"]) / name / label / "0")
                        except Exception as e:
                            log("the run before the first failed", repr(e)[:600])
                        t = time.time()
                        while not search_model(s)["loaded"] and time.time() - t < 420:
                            time.sleep(5)
                        time.sleep(scene.get("warm_rest", 0))  # Studio computes the vectors of that chat when it rests; the same texts are then ready for the runs
                        s.warmed = search_model(s); log(label, "search by meaning", s.warmed, round(time.time() - t), "s")
                    try:
                        t = http(s.base, "POST", "/api/auth/login", {"username": "unsloth", "password": PASSWORD}); s.tok, s.refresh = t["access_token"], t.get("refresh_token", "")  # a login lasts about an hour
                        f = await one_run(pw, s, name, scene, run, OUT / str(pair["pr"]) / name / label / str(run))
                    except Exception as e:
                        traceback.print_exc(); f = {"run": run, "error": repr(e)[:800]}
                    kept["runs"].append(f)
                    log(pair["pr"], label, name, run, json.dumps({q: f.get(q) for q in ("right", "of", "never", "missing", "cards", "dividers", "seconds", "finished", "settings_wrong", "error", "import", "import_whole", "search_model_before", "reload_same", "after", "kernel_kills", "files_whole", "files_shown", "file_text")}), json.dumps({q: (f.get("cut_read") or {}).get(q) for q in ("command", "shown", "right_line", "next", "goes_on")}), json.dumps({q: (f.get("declined") or {}).get(q) for q in ("markers", "declined", "file", "file_right", "tested")}), repr((f.get("answer") or "")[:220]))
                    (OUT / "result.json").write_text(json.dumps(RESULT, indent=1, ensure_ascii=False))


RESULT = {"scenes": PLAN["scenes"], "models": PLAN["models"], "pairs": []}


def main():
    bad = 0
    for pair in PLAN["pairs"]:
        res = {"pr": pair["pr"]}
        RESULT["pairs"].append(res)
        for label in pair.get("sides", ("BEFORE", "AFTER")):
            try:
                asyncio.run(side(label, pair[label.lower()], pair, res))
            except Exception as e:
                traceback.print_exc(); res.setdefault(label, {})["error"] = repr(e)[:800]; bad += 1
        (OUT / "result.json").write_text(json.dumps(RESULT, indent=1, ensure_ascii=False))
    for p in RESULT["pairs"]:
        for n in PLAN["scenes"]:
            c = {l: [f"{r.get('right')}/{r.get('of')}" if "error" not in r else "ERR" for r in p.get(l, {}).get("scenes", {}).get(n, {}).get("runs", [])] for l in ("BEFORE", "AFTER")}
            if any(c.values()):
                log("SUMMARY", p["pr"], n, "BEFORE", " ".join(c["BEFORE"]), "| AFTER", " ".join(c["AFTER"]))
    log("DONE")
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        conn_servers.stop()
    raise SystemExit(code)
