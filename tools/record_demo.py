# Record a demo of the kiosk page (picture + sound) in headless Chromium: one typed and one spoken question.
# Playwright records the page video; the avatar's WebRTC audio is recorded in the page and muxed in by ffmpeg.
# usage: record_demo.py <url> <mic.wav> <out.mp4> <screenshot.png> [typed question]   (ffmpeg on PATH)
import sys, time, base64, subprocess, tempfile, os

# Record the avatar's WebRTC audio track inside the page (Playwright's page video has no sound).
TAP = """async () => {
  while (!(v.srcObject && v.srcObject.getAudioTracks().length)) await new Promise((r) => setTimeout(r, 50));
  window.rec = new MediaRecorder(new MediaStream(v.srcObject.getAudioTracks()), { mimeType: 'audio/webm;codecs=opus' });
  window.recChunks = []; rec.ondataavailable = (e) => recChunks.push(e.data); rec.start(1000); window.tapStart = Date.now();
}"""
from playwright.sync_api import sync_playwright

url, mic, out, shot = sys.argv[1:5]
typed = sys.argv[5] if len(sys.argv) > 5 else "Hi Yinyue! What can you help me with?"
with sync_playwright() as p:
    b = p.chromium.launch(channel="chromium", args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={mic}",
        "--autoplay-policy=no-user-gesture-required"])
    tmp = tempfile.mkdtemp()
    ctx = b.new_context(viewport={"width": 720, "height": 1000}, record_video_dir=tmp, record_video_size={"width": 720, "height": 1000})
    t_video = time.time() * 1000  # the page video starts when the page is created
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url)
    pg.wait_for_function("document.getElementById('status').textContent.startsWith('Hold')")
    pg.wait_for_function("v.videoWidth > 0 && v.currentTime > 0.5", timeout=20000)  # WebRTC stream is playing
    pg.evaluate(TAP); time.sleep(1.5)
    pg.click("#t"); pg.fill("#t", typed); pg.press("#t", "Enter")
    pg.wait_for_function("speaking", timeout=120000); time.sleep(2.0)
    pg.screenshot(path=shot)
    pg.wait_for_function("!busy && !speaking", timeout=180000); time.sleep(1.0)
    box = pg.locator("#mic").bounding_box()  # spoken question: hold the mic while the fake mic plays the wav
    pg.mouse.move(box["x"] + 20, box["y"] + 20); pg.mouse.down(); time.sleep(3.0); pg.mouse.up()  # question.wav is 2.7 s; the fake mic loops it
    pg.wait_for_function("busy || speaking", timeout=10000)
    pg.wait_for_function("!busy && !speaking", timeout=180000); time.sleep(1.0)
    data = pg.evaluate("""() => new Promise((ok) => { rec.onstop = async () => {
      const buf = await new Blob(recChunks).arrayBuffer(); let s = '';
      const u = new Uint8Array(buf); for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000));
      ok(btoa(s)); }; rec.stop(); })""")
    offset = (pg.evaluate("tapStart") - t_video) / 1000
    audio = os.path.join(tmp, "audio.webm"); open(audio, "wb").write(base64.b64decode(data))
    print("log:", [m.inner_text() for m in pg.locator(".msg").all()], "errors:", errs)
    video = pg.video.path(); ctx.close(); b.close()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-itsoffset", f"{offset:.3f}", "-i", audio, "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", out], check=True)
    print(f"wrote {out} (audio offset {offset:.2f}s)")
