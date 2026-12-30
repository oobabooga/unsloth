"""FastWan 2.2 5B GGUF through a real Studio: load, defaults, text and start-picture clips, renamed file, page."""
import base64, io, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from studio_client import StudioClient, StudioError
MODE = os.environ.get("R42V_MODE", "torch"); OUT = Path("out"); OUT.mkdir(exist_ok=True); PW = "R42v!studio2026"
R = {"mode": MODE, "cases": []}
def save(): (OUT / f"result_{MODE}.json").write_text(json.dumps(R, indent=1, default=str))
def say(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
print("env:", sorted(k for k in os.environ if k.startswith("STUDIO")), flush=True)
SIZE = dict(width=832, height=544, num_frames=17); PROMPT = "A red fox walks through fresh snow in a pine forest, morning light"
GS = ("Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF", "FastWan2.2-TI2V-5B-q6_k.gguf"); PP = ("PatiPix/FastWan2.2-TI2V-5B-GGUF", "FastWan2.2-TI2V-5B-Q6_K.gguf")
def launch(prefix, port):
    home = Path(os.environ[prefix + "INSTALL_HOME"]); py = Path(os.environ[prefix + "PYTHON"]); log = OUT / f"studio_{MODE}_{prefix.strip('_').lower()}.log"
    env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_STUDIO_DEVICE_NAME="my-computer"); env.pop("STUDIO_HOME", None)
    p = subprocess.Popen([str(py.parent / "unsloth"), "studio", "-p", str(port)], env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    c = StudioClient(f"http://127.0.0.1:{port}"); t = time.time()
    while True:
        try: c.health(); break
        except StudioError:
            if p.poll() is not None or time.time() - t > 400: raise RuntimeError(log.read_text()[-3000:])
            time.sleep(2)
    c.password = (home / "auth/.bootstrap_password").read_text().strip()
    try: c.login()
    except StudioError: pass
    c.change_password(PW); c.login(); say(prefix, "up"); return p, c
def sheet(mp4, name):
    import av
    from PIL import Image
    fr = [f.to_image() for f in av.open(io.BytesIO(mp4)).decode(video=0)]; pick = [fr[0], fr[len(fr)//2], fr[-1]]
    w = Image.new("RGB", (sum(f.width for f in pick), pick[0].height)); x = 0
    for f in pick: w.paste(f, (x, 0)); x += f.width
    w.save(OUT / f"{name}.png"); return fr[0], len(fr), fr[0].size
def case(c, name, load, gen):
    row = {"case": name}; R["cases"].append(row); say("case", name)
    try:
        if load:
            t = time.time(); st = c.video_load(load.pop("path"), timeout=3000, **load); row["load_s"] = round(time.time() - t)
        else: st = c.video_status()
        row.update(engine=st.get("engine"), family=st.get("family"), device=st.get("device"), defaults={k: (st.get("defaults") or {}).get(k) for k in ("steps", "guidance", "fixed_recipe")})
        say(json.dumps(row))
        if gen is None: return None
        t = time.time(); c.video_generate(PROMPT, seed=7, **SIZE, **gen); v = c.video_wait(timeout=3000)["video"]; row["clip_s"] = round(time.time() - t)
        vid = v.get("id") or v.get("video_id"); row["clip"] = {k: v.get(k) for k in ("steps", "guidance", "conditioning", "width", "height", "num_frames", "negative_prompt", "applied_flow_shift")}
        mp4 = c.video_file(vid); (OUT / f"{MODE}_{name}.mp4").write_bytes(mp4); first, n, size = sheet(mp4, f"{MODE}_{name}"); row["decoded"] = [n, size]; row["ok"] = True; return first
    except Exception as e: row["error"] = f"{type(e).__name__}: {e}"[:1500]; say(traceback.format_exc()[-1500:])
    finally: say(json.dumps(row, default=str)); save()
def page_shots(url, c, label, act):
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=["--no-sandbox"]); ctx = b.new_context(viewport={"width": 1500, "height": 1000}); tok = c.login()
            d = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok.get("refresh_token", ""), "unsloth_refresh_token": tok.get("refresh_token", "")}
            ctx.add_init_script("(()=>{const d=" + json.dumps(d) + ";for(const[k,v]of Object.entries(d)){try{localStorage.setItem(k,v)}catch(e){}}})()")
            page = ctx.new_page(); page.goto(url, wait_until="domcontentloaded"); page.wait_for_timeout(9000); page.screenshot(path=str(OUT / f"page_{label}_0.png")); act(page, label); b.close()
    except Exception as e: R[f"page_{label}"] = f"{type(e).__name__}: {e}"[:1500]; say(R[f"page_{label}"])
    save()
def quiet(page):
    for n in ("Skip", "Got it", "Not now", "Later", "Maybe later", "Dismiss"):
        q = page.get_by_role("button", name=n, exact=True)
        for i in range(q.count()):
            try: q.nth(i).click(timeout=800) if q.nth(i).is_visible() else None
            except Exception: pass
def act_head(page, label):
    info = {}; R[f"page_{label}"] = info; quiet(page)
    info["buttons"] = page.eval_on_selector_all("button", "e=>e.filter(x=>x.offsetParent).map(x=>x.getAttribute('aria-label')||x.innerText.slice(0,40))"); save()
    if not page.locator("[aria-label='Steps']:visible").count():
        b = page.locator("button[aria-label*='etting']:visible"); info["setting_buttons"] = [x.get_attribute("aria-label") for x in b.all()]
        for x in reversed(b.all()):
            x.click(); page.wait_for_timeout(1200)
            if page.get_by_text("Guidance", exact=True).count() and page.get_by_text("Guidance", exact=True).last.is_visible(): break
    body = lambda: page.inner_text("body")
    fields = page.get_by_label("Steps"); info["steps_fields"] = fields.count()
    info["inputs"] = page.eval_on_selector_all("input,[role=slider]", "e=>e.map(x=>[x.tagName,x.type||'',x.getAttribute('aria-label'),x.value||x.getAttribute('aria-valuenow')])")
    for lab, val in (("Steps", "20"), ("Guidance", "5")):
        for sel in (f"input[aria-label='{lab}']:visible", f"input[aria-label*='{lab}']:visible"):
            loc = page.locator(sel)
            if loc.count():
                loc.first.scroll_into_view_if_needed(); loc.first.fill(val); loc.first.press("Enter"); break
        else:
            t = page.locator(f"[role=slider][aria-label='{lab}']:visible, [aria-label='{lab}'] [role=slider]:visible"); info[f"slider_{lab}"] = t.count()
            if t.count():
                t.first.focus(); [t.first.press("ArrowRight") for _ in range(17 if lab == "Steps" else 8)]
    page.wait_for_timeout(700); page.screenshot(path=str(OUT / f"page_{label}_1_changed.png")); info["note_inline"] = "always runs 3 steps" in body()
    box = page.locator(".create-composer textarea").last; box.fill(PROMPT); box.press("Enter"); page.wait_for_timeout(900)
    page.screenshot(path=str(OUT / f"page_{label}_2_sent.png")); info["toast"] = "always runs 3 steps" in body()
    info["after"] = page.eval_on_selector_all("input,[role=slider]", "e=>e.map(x=>[x.getAttribute('aria-label'),x.value||x.getAttribute('aria-valuenow')])")
def act_base(page, label):
    quiet(page); page.get_by_role("button", name="Load", exact=True).last.click(); page.wait_for_timeout(4000); page.screenshot(path=str(OUT / f"page_{label}_1.png")); R[f"page_{label}"] = page.inner_text("body")[-2500:]
subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=False, stdout=subprocess.DEVNULL)
rc = 1; p = None
try:
    p, c = launch("STUDIO_HEAD_" if "STUDIO_HEAD_PYTHON" in os.environ else "STUDIO_", 8931)
    ask = dict(steps=20, guidance=5.0, negative_prompt="blurry")
    first = case(c, "greensky_text", dict(path=GS[0], gguf_filename=GS[1], model_kind="gguf"), ask)
    if first is not None:
        b = io.BytesIO(); first.save(b, "PNG"); case(c, "greensky_picture", None, dict(ask, first_frame="data:image/png;base64," + base64.b64encode(b.getvalue()).decode()))
    page_shots("http://127.0.0.1:8931/video", c, f"head_{MODE}", act_head)
    try: c.video_wait(timeout=1500)
    except Exception as e: say("page clip", e)
    from huggingface_hub import hf_hub_download
    src = None
    for root in [Path.home() / ".cache/huggingface", Path(os.environ.get("HF_HOME", "/nonexistent")), Path(os.environ["STUDIO_INSTALL_HOME"])]:
        src = src or next(root.rglob(GS[1]), None) if root.exists() else src
    src = Path(src or hf_hub_download(*GS)).resolve(); d = Path("clips").resolve(); d.mkdir(exist_ok=True); dst = d / "my-video-model-Q6_K.gguf"
    try: os.link(src, dst)
    except OSError: shutil.copy(src, dst)
    case(c, "renamed_local", dict(path=str(d), gguf_filename=dst.name, model_kind="gguf"), ask)
    if MODE == "torch": case(c, "patipix_text", dict(path=PP[0], gguf_filename=PP[1], model_kind="gguf"), ask)
    rc = 0 if all(x.get("ok") for x in R["cases"]) else 1
except Exception: R["fatal"] = traceback.format_exc()[-3000:]; say(R["fatal"])
finally:
    if p: os.killpg(p.pid, 15); time.sleep(8)
    save()
if "STUDIO_BASE_PYTHON" in os.environ:
    try:
        p, c = launch("STUDIO_BASE_", 8932)
        try: R["base_load"] = c.video_load(GS[0], gguf_filename=GS[1], model_kind="gguf", timeout=60)
        except StudioError as e: R["base_load"] = str(e)[:800]
        page_shots(f"http://127.0.0.1:8932/video?model={GS[0]}&ggufQuant=Q6_K", c, "base", act_base); os.killpg(p.pid, 15)
    except Exception: R["base_fatal"] = traceback.format_exc()[-2000:]
save(); say(json.dumps(R, default=str)[:6000]); sys.exit(rc)
