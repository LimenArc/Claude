"""Screenshot the iPhone page in WebKit (Safari's engine) at iPhone size, using the page's ?demo mode.

Run from the repo root after `python -m http.server` serves android/app/src/main/assets/remote-web on :8765.
Writes PNGs to shots-iphone/.
"""
import os, time
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8765/index.html?demo"
OUT = "shots-iphone"
os.makedirs(OUT, exist_ok=True)


def shot(page, name):
    page.wait_for_timeout(900)
    page.screenshot(path=f"{OUT}/{name}.png")
    print("saved", name, flush=True)


with sync_playwright() as p:
    dev = p.devices.get("iPhone 15 Pro") or p.devices["iPhone 13"]
    browser = p.webkit.launch()
    for label, ctx_args in (("iphone", dict(**dev)),
                            ("ipad", dict(viewport={"width": 1024, "height": 1366}, device_scale_factor=2, is_mobile=True, has_touch=True))):
        ctx = browser.new_context(**ctx_args)
        page = ctx.new_page()
        page.on("pageerror", lambda e: print("PAGE ERROR:", e, flush=True))
        page.goto(URL)
        page.wait_for_timeout(1500)
        if label == "iphone":
            page.locator("#codeInput").type("123", delay=80)
            shot(page, f"{label}-1-signin")
            page.locator("#codeInput").type("456", delay=80)
        else:
            page.locator("#codeInput").type("123456", delay=40)
        page.wait_for_selector("#app:not(.hidden)", timeout=15000)
        shot(page, f"{label}-2-chat-empty")
        page.locator(".starter").first.click()
        page.wait_for_timeout(6000)
        shot(page, f"{label}-3-chat")
        page.locator('.tabbar button[data-tab="play"]').click()
        shot(page, f"{label}-4-play")
        page.locator("#playCards .card", has_text="Switch off a head").click()
        page.wait_for_timeout(4000)
        shot(page, f"{label}-5-lab")
        page.evaluate("document.querySelector('#tab-lab .scroll')?.scrollBy(0, 700)")
        shot(page, f"{label}-6-lab-inside")
        page.locator('.tabbar button[data-tab="brain"]').click()
        page.wait_for_timeout(2500)
        shot(page, f"{label}-7-brain")
        ctx.close()
    browser.close()
