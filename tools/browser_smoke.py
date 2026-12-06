# End-to-end in headless Chromium: WebRTC stream plays (idle loop), hold-to-talk with a fake mic, time to first speech,
# and barge-in (pressing the mic while she talks must return the stream to idle at once).
# usage: browser_smoke.py <url> <mic.wav> <screenshot.png>
import sys, time
from playwright.sync_api import sync_playwright

url, mic, shot = sys.argv[1:4]
expect = sys.argv[4] if len(sys.argv) > 4 else "coffee"  # a word the transcript of mic.wav must contain
long_ask = sys.argv[5] if len(sys.argv) > 5 else "Tell me a long story about a dragon, at least ten sentences."
with sync_playwright() as p:
    b = p.chromium.launch(channel="chromium", args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={mic}", "--autoplay-policy=no-user-gesture-required"])
    pg = b.new_page(viewport={"width": 720, "height": 1000})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url)
    pg.wait_for_function("v.videoWidth > 0 && v.currentTime > 1", timeout=20000)
    t0 = pg.evaluate("v.currentTime"); time.sleep(1); idle_rate = pg.evaluate("v.currentTime") - t0
    box = pg.locator("#mic").bounding_box()
    pg.mouse.move(box["x"] + 20, box["y"] + 20)
    pg.mouse.down(); time.sleep(3.0); pg.mouse.up(); t = time.time()  # the fake mic plays the 2.7 s question
    pg.wait_for_function("speaking", timeout=60000); first = time.time() - t
    time.sleep(1.5); pg.screenshot(path=shot)
    pg.wait_for_function("!busy && !speaking", timeout=120000)
    # barge-in during a long answer
    pg.click("#t"); pg.fill("#t", long_ask); pg.press("#t", "Enter")
    pg.wait_for_function("speaking", timeout=60000); time.sleep(1.0)
    t = time.time(); pg.mouse.move(box["x"] + 20, box["y"] + 20); pg.mouse.down()
    pg.wait_for_function("!speaking", timeout=5000); stop = time.time() - t
    pg.mouse.up(); time.sleep(1.0)
    stats = pg.evaluate("""async () => { const o = {}; (await pc.getStats()).forEach(s => {
      if (s.type === 'inbound-rtp') o[s.kind] = { packets: s.packetsReceived, lost: s.packetsLost, fps: s.framesPerSecond,
        jitterMs: Math.round(1000 * s.jitterBufferDelay / s.jitterBufferEmittedCount) }; }); return o; }""")
    log = [m.inner_text() for m in pg.locator(".msg").all()]
    print(f"idle stream advanced {idle_rate:.2f}s per 1s; speech started {first:.2f}s after releasing the mic; "
          f"barge-in back to idle in {stop:.2f}s\nstats: {stats}\nlog: {log}\nerrors: {errs}")
    assert 0.8 < idle_rate < 1.2 and stop < 1.0 and not errs and expect in log[0].lower()
    b.close()
