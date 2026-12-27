"""One run of the real page with a model on a connection, clicked through as a user does: add the connection, pick the model, ask at once, look at the switch, ask again."""
import re, time

SWITCH = """() => { const l = [...document.querySelectorAll('*')].find(e => e.children.length === 0 && e.textContent.trim() === 'Preserve thinking' && e.getBoundingClientRect().width > 0);
 if (!l) return null; let p = l; for (let i = 0; i < 6 && p; i++, p = p.parentElement) { const s = p.querySelector('[role=switch]'); if (s) return {on: s.getAttribute('aria-checked') === 'true', disabled: s.disabled || s.getAttribute('aria-disabled') === 'true'}; } return null; }"""


async def shot(page, folder, name): await page.screenshot(path=str(folder / f"{name}.png"))


async def close_hints(page):
    for b in ("Skip", "Got it"):
        x = page.get_by_role("button", name=b, exact=True)
        if await x.count() and await x.first.is_visible(): await x.first.click()


async def add_connection(page, base, folder, kind, url, key, model):
    wide = page.viewport_size; await page.set_viewport_size({"width": 1300, "height": 1100})
    await page.goto(f"{base}/chat", wait_until="domcontentloaded")
    await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=90_000); await page.wait_for_timeout(3500); await close_hints(page)
    await page.get_by_role("button", name=re.compile("^(Open )?settings$", re.I)).last.click()
    try: await page.get_by_role("button", name="Model providers", exact=True).first.wait_for(state="visible", timeout=60_000)
    except Exception: await shot(page, folder, "0_no_settings"); raise
    await page.wait_for_timeout(2500); await close_hints(page)
    await page.get_by_role("button", name="Model providers", exact=True).first.click()
    await page.get_by_role("button", name=kind, exact=True).first.click()
    await page.locator("#provider-base-url").wait_for(state="visible", timeout=30_000)
    await page.locator("#provider-base-url").fill(url)
    if key: await page.locator("#provider-api-key").fill(key)
    load = page.get_by_role("button", name="Load available models")
    await page.wait_for_timeout(1500)
    if await load.count() and await load.first.is_enabled(): await load.first.click()
    box = page.get_by_text(model, exact=False).first
    await box.wait_for(state="visible", timeout=60_000)
    tick = page.get_by_role("checkbox", name=re.compile(re.escape(model)))
    ticked = await tick.first.is_checked() if await tick.count() else None
    if ticked is False: await tick.first.click()
    await shot(page, folder, "1_form")
    await page.get_by_role("button", name="Add provider", exact=True).last.click()
    await page.get_by_text("Your providers").first.wait_for(state="visible", timeout=60_000)
    await page.wait_for_timeout(2500); await shot(page, folder, "2_added")
    await page.set_viewport_size(wide)
    return {"ticked_by_itself": ticked, "checkboxes": await tick.count()}


def picker(page): return page.get_by_role("dialog").filter(has=page.get_by_role("tab"))


async def open_picker(page):
    if not await picker(page).count(): await page.get_by_role("button", name=re.compile("^Model: ")).first.click()
    await picker(page).first.wait_for(state="visible", timeout=20_000); await page.wait_for_timeout(500)


async def close_picker(page):
    for _ in range(3):
        if not await picker(page).count(): return
        await page.keyboard.press("Escape"); await page.wait_for_timeout(500)


async def pick(page, folder, model):
    """The model from the list of the picker; what the switch shows right then."""
    await open_picker(page); tabs = picker(page).get_by_role("tab"); names = [await t.get_attribute("aria-label") or await t.inner_text() for t in await tabs.all()]
    await tabs.nth(names.index("Connected models")).click(); await page.wait_for_timeout(700); await shot(page, folder, "3_picker")
    await picker(page).get_by_text(model).first.click(); await page.wait_for_timeout(300)
    seen = await page.evaluate(SWITCH); await shot(page, folder, "4_picked"); await close_picker(page)
    return [{"when": "right after the pick", "switch": seen}]


async def watch(page, folder, since, wait_s):
    """Every two seconds until the switch is on, at most wait_s after the pick."""
    out = []
    while True:
        await open_picker(page); seen = await page.evaluate(SWITCH); out.append({"when": round(time.time() - since, 1), "switch": seen})
        if (seen or {}).get("on") or time.time() - since > wait_s: break
        await page.wait_for_timeout(2000)
    await shot(page, folder, "5_before_second"); await close_picker(page)
    return [out[0], *out[-1:]] if len(out) > 1 else out


async def by_hand(page, folder):
    """The switch turned by hand, then the page loaded again."""
    out = []
    await open_picker(page); before = await page.evaluate(SWITCH)
    label = picker(page).get_by_text("Preserve thinking", exact=True).first
    for want in ([False] if (before or {}).get("on") else [True, False]):
        await label.evaluate("l => { let p = l; for (let i = 0; i < 6 && p; i++, p = p.parentElement) { const s = p.querySelector('[role=switch]'); if (s) { s.click(); return } } }")
        await page.wait_for_timeout(1500); after = await page.evaluate(SWITCH); await page.reload(wait_until="domcontentloaded")
        await page.get_by_role("textbox", name="Message input").first.wait_for(state="visible", timeout=60_000); await page.wait_for_timeout(12_000)
        await open_picker(page); out.append({"turned": want, "after the click": after, "after the reload": await page.evaluate(SWITCH)}); await shot(page, folder, f"6_reload_{'on' if want else 'off'}")
    await close_picker(page)
    return out
