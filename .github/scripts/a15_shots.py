"""The remote page as a Galaxy A15 sees it: Chrome on Android at the A15's screen size, with the CPU slowed 4x.

Run from the repo root after `python -m http.server` serves android/app/src/main/assets/remote-web on :8765.
Uses the page's ?demo mode (no Fold needed). Writes PNGs to shots-a15/ and prints measured numbers.
What this can't show: the A15's real GPU, its real Chrome, and the Fold's hotspot. Those need the real phones.
"""
import json, os
from playwright.sync_api import sync_playwright

OUT = "shots-a15"
os.makedirs(OUT, exist_ok=True)
# Galaxy A15: 1080x2340 screen; Chrome reports about 384x832 CSS pixels at 2.8x.
UA = ("Mozilla/5.0 (Linux; Android 14; SM-A155F) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Mobile Safari/537.36")
A15 = dict(viewport={"width": 384, "height": 832}, device_scale_factor=2.8125, is_mobile=True, has_touch=True, user_agent=UA)

FPS_JS = """() => new Promise(res => { let n = 0; const t0 = performance.now();
  function f(t) { n++; if (t - t0 < 4000) requestAnimationFrame(f); else res(Math.round(n * 1000 / (t - t0))); }
  requestAnimationFrame(f); })"""


def shot(page, name):
    page.wait_for_timeout(900)
    page.screenshot(path=f"{OUT}/{name}.png")
    print("saved", name, flush=True)


results = {}
with sync_playwright() as p:
    browser = p.chromium.launch()
    for mode in ("lite", "full"):
        ctx = browser.new_context(**A15)
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: (errors.append(str(e)), print("PAGE ERROR:", e, flush=True)))
        cdp = ctx.new_cdp_session(page)
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
        q = "" if mode == "lite" else "&lite=0"
        page.goto(f"http://127.0.0.1:8765/index.html?demo{q}")
        page.wait_for_timeout(1200)
        page.locator("#codeInput").type("123456", delay=40)
        page.wait_for_selector("#app:not(.hidden)", timeout=20000)
        ready = page.evaluate("() => Math.round(performance.now())")
        lite_on = page.evaluate("() => document.documentElement.classList.contains('lite')")
        page.wait_for_timeout(1500)
        if mode == "lite":
            shot(page, "a15-1-home")
        page.locator("#chatInput").fill("Tell me a joke")
        page.locator("#chatForm").evaluate("f => f.requestSubmit()")
        page.wait_for_timeout(7000)
        if mode == "lite":
            shot(page, "a15-2-live")
        try:
            page.locator("#webExpand").click()
            page.wait_for_timeout(1500)
            fps = page.evaluate(FPS_JS)
            if mode == "lite":
                shot(page, "a15-3-web")
            page.keyboard.press("Escape")
        except Exception as e:
            fps = None; print("web view:", e)
        heap = page.evaluate("() => performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null")
        results[mode] = dict(smooth_mode=lite_on, ready_ms_at_4x_slower_cpu=ready, web_fps_at_4x_slower_cpu=fps, js_heap_mb=heap, page_errors=len(errors))
        if mode == "lite":
            # The Smooth mode switch and the "can't reach the Fold" banner, as the A15 shows them.
            try:
                page.locator("#liteCard").scroll_into_view_if_needed(timeout=3000)
                shot(page, "a15-4-smooth-switch")
            except Exception as e:
                print("smooth card:", e)
            page.evaluate("() => { const o = document.getElementById('offline'); if (o) o.classList.remove('hidden'); window.scrollTo(0, 0); }")
            shot(page, "a15-5-offline-banner")
        ctx.close()
    browser.close()

print("A15 RESULTS " + json.dumps(results), flush=True)
bad = [m for m, r in results.items() if r["page_errors"]]
if not results["lite"]["smooth_mode"]:
    print("FAIL: Smooth mode should be on by default in Chrome on Android"); raise SystemExit(1)
if bad:
    print("FAIL: page errors in", bad); raise SystemExit(1)
