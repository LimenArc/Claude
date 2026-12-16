"""Dropped connections in Safari's engine (WebKit), against the real phone server with a stand-in engine.

  python drop_test.py <java classpath> <web folder>

Starts the server (PageServerMain) behind a small relay that can cut every open connection, the way a Wi-Fi or hotspot
blip does (Safari then reports "Load failed"). Checks, at iPhone size:
 1. a reply that is cut halfway carries on by itself and ends with every word, in order, once;
 2. a reply the Fold has lost (as after an app restart) shows a clear message and a Retry button, and Retry works;
 3. a long quiet stretch (the Fold reading a long message) doesn't drop the connection.
Saves pictures to shots-drop/. Exit 1 on any failure.
"""
import os, socket, subprocess, sys, threading, time
from playwright.sync_api import sync_playwright

cp, web = sys.argv[1], sys.argv[2]
SERVER, RELAY = 18601, 18602
OUT = "shots-drop"; os.makedirs(OUT, exist_ok=True)
srv = subprocess.Popen(["java", "-cp", cp, "dev.gpt2interp.remote.PageServerMainKt", str(SERVER), web],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
code = None
while code is None:
    line = srv.stdout.readline()
    if not line: sys.exit("server did not start")
    if line.startswith("CODE "): code = line.split()[1]
def cmd(c): srv.stdin.write(c + "\n"); srv.stdin.flush()

# ---- relay that can cut every connection at once
conns, lock = [], threading.Lock()
def pipe(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d: break
            b.sendall(d)
    except OSError: pass
    finally:
        for s in (a, b):
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass
def relay():
    ls = socket.socket(); ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); ls.bind(("127.0.0.1", RELAY)); ls.listen(64)
    while True:
        c, _ = ls.accept()
        u = socket.create_connection(("127.0.0.1", SERVER))
        with lock: conns.extend([c, u])
        threading.Thread(target=pipe, args=(c, u), daemon=True).start()
        threading.Thread(target=pipe, args=(u, c), daemon=True).start()
def cut():
    with lock:
        n = len(conns)
        for s in conns:
            # a dropped link: shut the socket down (wakes the relay threads; close() alone would not) and reset it
            try: s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
            except OSError: pass
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass
            try: s.close()
            except OSError: pass
        conns.clear()
    return n
threading.Thread(target=relay, daemon=True).start()
time.sleep(0.5)

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok: fails.append(what)

with sync_playwright() as p:
    dev = p.devices.get("iPhone 15 Pro") or p.devices["iPhone 13"]
    browser = p.webkit.launch()
    ctx = browser.new_context(**dev)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{RELAY}/")
    page.wait_for_selector("#codeInput", timeout=15000)
    page.locator("#codeInput").type(code, delay=40)
    page.wait_for_selector("#app:not(.hidden)", timeout=15000)
    page.wait_for_timeout(1200)

    def wait_js(js, timeout):
        # the page's security policy forbids running strings as code, so poll with evaluate instead of wait_for_function
        end = time.time() + timeout / 1000
        while time.time() < end:
            if page.evaluate(js): return
            page.wait_for_timeout(150)
        raise TimeoutError(f"timed out waiting for {js[:80]}")

    def ai_text(): return page.evaluate("() => { const m = [...document.querySelectorAll('#chatLog .msg.ai')].pop(); return m ? m.innerText : '' }")
    def words(): return page.evaluate("() => { const m = [...document.querySelectorAll('#chatLog .msg.ai')].pop(); return m ? [...m.querySelectorAll('.w')].map(s => s.textContent) : [] }")
    def send(t):
        page.locator("#chatInput").fill(t)
        page.locator("#chatForm").evaluate("f => f.requestSubmit()")

    # 1. cut halfway through the words
    cmd("quiet 1500"); cmd("word 400")
    send("slow")
    wait_js("() => [...document.querySelectorAll('#chatLog .msg.ai .w')].length >= 3", 20000)
    print("cut", cut(), "connections")
    page.wait_for_timeout(300)
    page.screenshot(path=f"{OUT}/1-reconnecting.png"); print("saved 1-reconnecting", flush=True)
    wait_js("() => [...document.querySelectorAll('#chatLog .msg.ai .meta')].length > 0 || document.querySelector('#chatLog .msg.ai .err-line')", 40000)
    page.screenshot(path=f"{OUT}/2-carried-on.png"); print("saved 2-carried-on", flush=True)
    w = words()
    check(w == [f" w{i}" for i in range(12)], f"cut reply carries on with every word once, in order (got {len(w)}: {''.join(w)[:80]})")
    check("Load failed" not in ai_text() and not page.locator("#chatLog .msg.ai .err-line").count(), "no error shown after the cut")

    # 2. a reply the Fold has lost: clear message and Retry
    page.locator("#newChatBtn").click(); page.wait_for_timeout(400)
    send("slow")
    wait_js("() => [...document.querySelectorAll('#chatLog .msg.ai .w')].length >= 2", 20000)
    cut(); cmd("forget")
    page.wait_for_selector("#chatLog .msg.ai .retry-btn", timeout=60000)
    page.screenshot(path=f"{OUT}/3-lost-retry.png"); print("saved 3-lost-retry", flush=True)
    t = ai_text()
    check("Retry" in t and "Load failed" not in t, f"lost reply says what happened and offers Retry ({t.strip()[-120:]!r})")
    page.locator("#chatLog .msg.ai .retry-btn").click()
    wait_js("() => [...document.querySelectorAll('#chatLog .msg.ai .meta')].length > 0", 40000)
    check(words() == [f" w{i}" for i in range(12)], "Retry asks again and the reply arrives")
    check(page.evaluate("() => document.querySelectorAll('#chatLog .msg.me').length") == 1, "Retry doesn't leave the failed message twice")
    page.screenshot(path=f"{OUT}/4-after-retry.png"); print("saved 4-after-retry", flush=True)

    # 3. a long quiet stretch (75 s reading, longer than Safari's idle limit) doesn't drop the connection
    page.locator("#newChatBtn").click(); page.wait_for_timeout(400)
    cmd("quiet 75000"); cmd("word 100")
    send("slow")
    page.wait_for_timeout(3000)
    page.screenshot(path=f"{OUT}/5-reading.png"); print("saved 5-reading", flush=True)
    check("Reading your message" in ai_text(), f"shows that the Fold is reading ({ai_text().strip()[:80]!r})")
    wait_js("() => [...document.querySelectorAll('#chatLog .msg.ai .meta')].length > 0 || document.querySelector('#chatLog .msg.ai .err-line')", 120000)
    check(words() == [f" w{i}" for i in range(12)] and not page.locator("#chatLog .msg.ai .err-line").count(), "75 s of quiet, then the whole reply, no error")
    page.screenshot(path=f"{OUT}/6-after-quiet.png"); print("saved 6-after-quiet", flush=True)
    check(not errors, f"no page errors {errors[:3]}")
    browser.close()
srv.terminate()
if fails: sys.exit("FAILED: " + "; ".join(fails))
print("all drop tests passed")
