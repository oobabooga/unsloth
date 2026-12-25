"""Scene: the Sampling section of the run settings, Thinking on, for one or more loaded models.

Each model is loaded for real. A model too large for the host is stood in for by a small file under its name (`stand_in`):
Studio picks the recommended sampling by the name alone, and the shot says so. Facts: what the panel shows, what a message
typed into the page carries, and what the backend fills in for a request that names no sampling."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright

from pr_ui_scenes._common import Session, _post, api_get

ROWS = ("Temperature", "Top P", "Top K", "Min P", "Repetition Penalty", "Presence Penalty")
SENT = ("enable_thinking", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")
READ = """rows => Object.fromEntries(rows.map(r => {
  const el = [...document.querySelectorAll(`[aria-label="${r}"]`)].find(e => e.matches('input, .panel-number-input') && e.offsetParent);
  return [r, el ? (el.value ?? el.textContent).trim() : null]; }))"""
CLIP = """() => {
  const at = r => [...document.querySelectorAll('span')].find(e => e.textContent.trim() === r && e.offsetParent && e.closest('div.space-y-2')).closest('div.space-y-2').getBoundingClientRect();
  const a = at('Temperature'), b = at('Presence Penalty');
  return {x: a.left - 14, y: a.top - 44, width: a.width + 28, height: b.bottom - a.top + 62}; }"""


def _file(model: dict) -> str:
    """What to load: the repo, or a small GGUF hard linked under the large model's name."""
    if not model.get("stand_in"):
        return model["repo"]
    from huggingface_hub import hf_hub_download

    repo, name = model["stand_in"]
    real = Path(hf_hub_download(repo, name)).resolve()
    folder = Path(os.environ["WORKSPACE"]) / "models" / model["repo"]
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / f"{model['name']}-{model['variant']}.gguf"
    if not link.exists():
        os.link(real, link)
    return str(link)


def _put_settings(session: Session, body: dict) -> None:
    req = urllib.request.Request(
        session.base_url + "/api/chat/settings", data=json.dumps(body).encode(), method="PUT",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {session.access_token}"})
    urllib.request.urlopen(req, timeout=120).read()


def _load(session: Session, model: dict) -> str:
    body = {"model_path": _file(model), "max_seq_length": 4096, "load_in_4bit": False, "gguf_variant": model["variant"]}
    _post(f"{session.base_url}/api/inference/load", body, session.access_token, timeout=1800)
    for _ in range(300):
        st = api_get(session, "/api/inference/status")
        if st.get("active_model") and not st.get("loading"):
            return st["active_model"]
        time.sleep(2)
    raise RuntimeError(f"{model['name']} did not load")


def _backend(session: Session, label: str, model_id: str) -> dict:
    """What the backend resolves for a request with thinking on and no sampling of its own."""
    tree = next(Path(os.environ["WORKSPACE"]).glob(f"temp/uidiff*_{label.lower()}"))
    code = ("import json, sys\nfrom utils.inference.inference_config import resolve_effective_sampling as r\n"
            "print(json.dumps(r(sys.argv[1], {}, thinking = True)))")
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(session.home), "PYTHONPATH": str(tree / "studio/backend")}
    out = subprocess.run([str(session.home / "unsloth_studio/bin/python"), "-c", code, model_id], env=env,
                         cwd=tree / "studio/backend", capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(out.stderr[-1500:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def _titled(shot: Path, title: str, under: str) -> None:
    im = Image.open(shot).convert("RGB")

    def face(n, bold=""):
        try:
            return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{bold}.ttf", n)
        except OSError:
            return ImageFont.load_default(n)

    out = Image.new("RGB", (max(im.width, 780), im.height + 110), "white")
    d = ImageDraw.Draw(out)
    d.text((16, 14), title, fill="black", font=face(30, "-Bold"))
    d.text((16, 62), under, fill=(90, 90, 90), font=face(21))
    out.paste(im, (0, 110))
    out.save(shot)


async def drive(session: Session, out_dir: Path, label: str, *, models: list[dict]) -> tuple[list[Path], dict]:
    shots, facts = [], {}
    commit = (session.home / ".uidiff_sha").read_text().strip()[:12]
    seed = {"unsloth_auth_token": session.access_token, "unsloth_auth_refresh_token": session.refresh_token,
            "unsloth_chat_reasoning_enabled": "true"}
    for model in models:
        name = model["name"]
        active = _load(session, model)
        _put_settings(session, {"reasoningEnabled": True, "toolsEnabled": False, "codeToolsEnabled": False, "autoTitle": False})
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            ctx = await browser.new_context(viewport={"width": 1440, "height": 1500}, device_scale_factor=2)
            await ctx.add_init_script(f"(()=>{{const s={json.dumps(seed)};for(const k in s)localStorage.setItem(k,s[k])}})()")
            page = await ctx.new_page()
            sent = []
            page.on("request", lambda r: sent.append(r.post_data) if r.method == "POST"
                    and r.url.split("?")[0].endswith(("/chat/completions", "/inference/chat-runs")) else None)
            await page.goto(f"{session.base_url}/chat", wait_until="domcontentloaded")
            box = page.get_by_role("textbox", name="Message input").first
            await box.wait_for(state="visible", timeout=90_000)
            await page.wait_for_timeout(5000)
            for b in ("Skip", "Got it", "Close"):
                x = page.get_by_role("dialog").get_by_role("button", name=b)
                if await x.count():
                    await x.first.click()
            if not (await page.evaluate(READ, list(ROWS)))["Temperature"]:
                await page.get_by_role("button", name="Open run settings").first.click()
            await page.locator('[aria-label="Temperature"]').first.wait_for(state="visible", timeout=20_000)
            await page.wait_for_timeout(1500)
            await page.screenshot(path=str(out_dir / f"full_{name}.png"))
            values = await page.evaluate(READ, list(ROWS))
            shot = out_dir / f"sampling_{name}.png"
            await page.screenshot(path=str(shot), clip=await page.evaluate(CLIP))
            await box.click()
            await box.fill("Say hello in three words.")
            await box.press("Enter")
            for _ in range(60):
                if sent:
                    break
                await page.wait_for_timeout(500)
            await page.wait_for_timeout(6000)
            await browser.close()
        if not sent or None in values.values():
            raise RuntimeError(f"{name}: nothing sent, or a row was not read: {values}")
        body = json.loads(sent[0])
        body = body.get("requestPayload") or body
        _titled(shot, f"{name}, Thinking on", f"{'stand-in file under this name' if model.get('stand_in') else 'loaded model'} · {commit}")
        shots.append(shot)
        facts |= {f"{name} panel": values, f"{name} sent by the page": {k: body.get(k) for k in SENT},
                  f"{name} filled in by the backend": _backend(session, label, active), f"_{name}": active}
    return shots, facts
