"""Screenshots of the NPU speech UI. env: BASE, PW, OUT, TAG, WAV, QUESTION, [EXE]. argv: dictate|speak|voice [dark]"""
import json, os, sys, urllib.request, wave
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE, OUT, TAG = os.environ["BASE"].rstrip("/"), Path(os.environ["OUT"]), os.environ.get("TAG", "ui")
OUT.mkdir(parents = True, exist_ok = True)
mode, dark = sys.argv[1], "dark" in sys.argv[2:]
T = "dark" if dark else "light"
SLOW = int(os.environ.get("SLOW", "180")) * 1000
CSS = "[data-sonner-toaster],[class*=toast],[data-testid*=update]{display:none!important}"

def token():
    r = urllib.request.Request(BASE + "/api/auth/login", json.dumps({"username": "unsloth", "password": os.environ["PW"]}).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r))

def mic():
    """The question once, after silence, so voice mode hears one turn."""
    with wave.open(os.environ["QUESTION"]) as w:
        p, f = w.getparams(), w.readframes(w.getnframes())
    path = OUT / "mic.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams(p)
        quiet = b"\0" * (p.framerate * p.sampwidth * p.nchannels)
        w.writeframes(quiet * 4 + f + quiet * 60)
    return path

def shot(pg, name):
    pg.add_style_tag(content = CSS)
    pg.evaluate("()=>{for(const e of document.querySelectorAll('button'))if(/MacBook|X2-LA/.test(e.textContent)&&e.textContent.length<60)e.style.visibility='hidden'}")
    pg.screenshot(path = str(OUT / f"{TAG}-{name}-{T}.png"))
    print("shot", name, T, flush = True)

def later(pg):
    b = pg.get_by_role("button", name = "Later")
    if b.count():
        b.first.click(force = True)

def go(pg, path, wait = 6000):
    pg.goto(BASE + path)
    pg.wait_for_timeout(wait)
    pg.add_style_tag(content = CSS)
    later(pg)

def dictate(pg):
    go(pg, "/settings")
    pg.get_by_text("Voice", exact = True).first.click()
    pg.wait_for_timeout(1500)
    pg.get_by_role("combobox", name = "Dictation engine").click()
    pg.wait_for_timeout(400)
    pg.get_by_role("option", name = "Local transcription").click()
    pg.wait_for_timeout(1500)
    pg.get_by_role("button", name = "Speech recognition model").click()
    pg.wait_for_timeout(1500)
    shot(pg, "settings-picker")
    pg.locator("[data-testid=stt-model-results] button", has_text = "(NPU)").click()
    pg.wait_for_timeout(min(SLOW, 60000))
    shot(pg, "settings-loaded")
    go(pg, "/audio?workflow=transcribe")
    pg.set_input_files("input[type=file]", os.environ["WAV"])
    pg.wait_for_timeout(1500)
    pg.get_by_role("button", name = "Write it down").first.click()
    pg.wait_for_timeout(min(SLOW, 25000))
    shot(pg, "transcript")

def pick(pg, text):
    pg.locator("[data-tour=audio-model]").first.click()
    pg.wait_for_timeout(5000)
    shot(pg, "picker-" + text.lower())
    pg.locator("[class*=unsloth-model-selector-menu]").get_by_text(text).first.click()
    pg.wait_for_timeout(min(SLOW, 60000))

def speak(pg):
    go(pg, "/audio?workflow=speak", 10000)
    pick(pg, "CustomVoice")
    pg.locator("textarea").first.fill("The NPU can read this out loud while the graphics card does something else.")
    pg.get_by_text("Its own voice").or_(pg.get_by_text("Vivian")).first.click()
    pg.wait_for_timeout(2500)
    shot(pg, "voices")
    pg.get_by_role("radio").filter(has_text = "Ryan").first.click()
    pg.wait_for_timeout(1000)
    pg.keyboard.press("Escape")
    pg.locator("textarea").first.click()
    pg.keyboard.press("Control+Enter")
    pg.wait_for_timeout(min(SLOW, 25000))
    shot(pg, "clip")

def voice(pg):
    go(pg, "/chat", 10000)
    shot(pg, "chat")
    pg.get_by_role("button", name = "Tools and attachments").first.click()
    pg.wait_for_timeout(1500)
    shot(pg, "plus-menu")
    pg.get_by_role("menuitem").filter(has_text = "Voice").first.click()
    pg.wait_for_timeout(15000)
    shot(pg, "voice-on")
    menu = pg.locator("[class*=unsloth-model-selector-menu]")
    for name, trigger, row in (("stt-picker", "Parakeet", "Qwen3-ASR-1.7B-NPU2"), ("tts-picker", "Kokoro", "CustomVoice")):
        b = pg.locator(f"button:has-text('{trigger}')")
        if b.count():
            b.first.click()
            pg.wait_for_timeout(5000)
            shot(pg, name)
            menu.get_by_text(row).first.click()
            pg.wait_for_timeout(min(SLOW, 60000))
        else:
            print("no trigger", trigger)
    shot(pg, "both-loaded")
    names = [(b.get_attribute("aria-label"), b.inner_text()[:30]) for b in pg.locator("button").all() if b.is_visible()]
    print("buttons", names)
    start = pg.get_by_role("button", name = "Start voice mode")
    print("orb", start.count())
    start.last.click()
    for i in range(36):
        pg.wait_for_timeout(1000)
        shot(pg, f"live{i:02d}")
    back = pg.get_by_role("button", name = "Back to chat")
    if back.count():
        back.first.click()
        pg.wait_for_timeout(2000)
    shot(pg, "after")

args = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required"]
if mode == "voice":
    args.append(f"--use-file-for-fake-audio-capture={mic()}%noloop")
with sync_playwright() as p:
    b = p.chromium.launch(args = args, **({"executable_path": os.environ["EXE"]} if os.environ.get("EXE") else {}))
    c = b.new_context(viewport = {"width": 1280, "height": 860}, device_scale_factor = 2, color_scheme = T, permissions = ["microphone"])
    t = token()
    c.add_init_script(f"localStorage.setItem('unsloth_auth_token',{json.dumps(t['access_token'])});localStorage.setItem('unsloth_auth_refresh_token',{json.dumps(t.get('refresh_token') or '')});")
    pg = c.new_page()
    pg.on("response", lambda r: any(k in r.url for k in ("/load", "/unload", "/audio/", "/completions")) and r.status != 200 and print(r.status, r.request.method, r.url[len(BASE):][:90], flush = True))
    try:
        {"dictate": dictate, "speak": speak, "voice": voice}[mode](pg)
    except Exception as e:
        print("UI FAIL", mode, T, repr(e)[:700], flush = True)
        shot(pg, "stuck")
        b.close()
        sys.exit(1)
    b.close()
