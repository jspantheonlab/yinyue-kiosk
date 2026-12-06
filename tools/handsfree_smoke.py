# Hands-free check: fake mic loops a spoken question; VAD must pick it up without any button press,
# and must not trigger on the avatar's own reply. usage: handsfree_smoke.py <url> <mic.wav> <shot.png>
import sys, time
from playwright.sync_api import sync_playwright
url, mic, shot = sys.argv[1:4]
with sync_playwright() as p:
    b = p.chromium.launch(channel="chromium", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={mic}", "--autoplay-policy=no-user-gesture-required"])
    pg = b.new_page(viewport={"width": 390, "height": 844}); errs = []  # phone-sized
    pg.on("console", lambda m: m.type == "error" and errs.append(m.text)); pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url); pg.wait_for_function("ws.readyState === 1")
    pg.click("#hf"); t = time.time()
    pg.wait_for_selector(".msg.user", timeout=30000); heard = time.time() - t
    pg.wait_for_function("document.getElementById('status').textContent === 'Hands-free: listening' && !busy && !speaking", timeout=60000)
    pg.screenshot(path=shot)
    msgs = [m.inner_text() for m in pg.locator(".msg").all()]
    no_hscroll = pg.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print(f"first utterance sent after {heard:.1f}s; log: {msgs}\nno horizontal scroll: {no_hscroll}; errors: {errs}")
    sys.stdout.flush()
    assert "coffee" in msgs[0].lower() and len(msgs) == 2 and no_hscroll and not errs
    b.close()
