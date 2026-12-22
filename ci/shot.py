# shot.py <port> <out.png>: the Video page with the loaded model, headless Chromium, app viewport only. Password in SHOT_PW.
import os, sys, time
from playwright.sync_api import sync_playwright
port, out = sys.argv[1], sys.argv[2]
root = f"http://127.0.0.1:{port}"
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 1000})
    pg.goto(root + "/", wait_until="networkidle", timeout=120000)
    time.sleep(2)
    if pg.locator("input[type=password]").count():
        u = pg.locator("input[type=text], input[name=username], input[autocomplete=username]")
        if u.count():
            u.first.fill("unsloth")
        pg.locator("input[type=password]").first.fill(os.environ["SHOT_PW"])
        pg.keyboard.press("Enter")
        pg.wait_for_load_state("networkidle", timeout=60000)
        time.sleep(3)
    pg.goto(root + "/video", wait_until="networkidle", timeout=60000)
    time.sleep(10)
    pg.screenshot(path=out)
    print("shot", pg.url, pg.title())
    b.close()
