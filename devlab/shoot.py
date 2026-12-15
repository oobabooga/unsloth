"""Render the run settings panel for one Studio and save two screenshots plus the panel text.
Usage: shoot.py <port> <token> <out_prefix> <model label> <quant> <context>"""
import asyncio
import sys

from playwright.async_api import async_playwright

port, token, prefix, label, quant, ctx = sys.argv[1:7]


async def maybe_click(page, text, timeout = 3000):
    try:
        await page.get_by_text(text, exact = True).first.click(timeout = timeout)
        await page.wait_for_timeout(800)
    except Exception:
        pass


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        ctx_ = await browser.new_context(locale = "en-US", viewport = {"width": 1440, "height": 900})
        page = await ctx_.new_page()
        await page.goto(f"http://127.0.0.1:{port}/")
        await page.evaluate("t => localStorage.setItem('unsloth_auth_token', t)", token)
        await page.goto(f"http://127.0.0.1:{port}/")
        await page.wait_for_timeout(6000)
        await maybe_click(page, "Later")
        await page.wait_for_timeout(3000)
        await maybe_click(page, "Remind me later")
        await page.get_by_text("Select model", exact = True).first.click()
        await page.wait_for_timeout(3000)

        async def labels():
            return await page.eval_on_selector_all(
                "[aria-label]", "els => els.map(e => e.getAttribute('aria-label')).filter(l => l.includes('Run settings'))"
            )

        target = f"Run settings for {label} {quant}"
        found = await labels()
        if target not in found:
            await maybe_click(page, label)
            await page.wait_for_timeout(2000)
            found = await labels()
        print("run settings labels:", found)
        await page.screenshot(path = f"{prefix}-picker.png")
        name = target if target in found else f"Run settings for {label}"
        await page.get_by_role("button", name = name).first.click(timeout = 15000)
        await page.wait_for_timeout(4000)
        box = page.locator("input[aria-label='Context']").first
        await box.click()
        await box.fill(ctx)
        await page.wait_for_timeout(300)
        await box.press("Enter")
        print("context field:", await box.input_value())
        await page.wait_for_timeout(8000)
        await page.evaluate("document.activeElement && document.activeElement.blur()")
        await page.wait_for_timeout(1000)
        await page.screenshot(path = f"{prefix}-panel.png")
        await page.get_by_text("Max Memory Usage", exact = True).first.click()
        await page.wait_for_timeout(2500)
        text = await page.inner_text("body")
        with open(f"{prefix}-panel.txt", "w", encoding = "utf-8") as fh:
            fh.write(text)
        await page.mouse.move(915, 680)
        await page.mouse.wheel(0, 260)
        await page.evaluate("document.activeElement && document.activeElement.blur()")
        await page.wait_for_timeout(1500)
        await page.screenshot(path = f"{prefix}-breakdown.png")
        await browser.close()


asyncio.run(main())
