# Soak / stress test: N kiosk pages keep asking questions for M minutes while we sample, every second,
# each page's received WebRTC fps (getStats) and the CPU / memory / GPU / NPU use of the server processes.
# usage: soak.py <url> <minutes> <clients> <out.csv>   (run with the server, and the TTS service if used, already up)
import csv, os, sys, threading, time
from playwright.sync_api import sync_playwright

url, minutes, clients, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
QUESTIONS = ["你好，你是谁？", "今天天气怎么样？", "给我讲一个简短的笑话。", "你能帮我做什么？", "推荐一本好书吧。", "怎么样才能睡得更好？"]
from host_metrics import ROLES as PROCS, roles as sample

STATS = """async () => { const r = {}; (await pc.getStats()).forEach((s) => {
  if (s.type === 'inbound-rtp' && s.kind === 'video') Object.assign(r, { fps: s.framesPerSecond || 0, decoded: s.framesDecoded, dropped: s.framesDropped || 0,
    freezes: s.freezeCount || 0, frozen: s.totalFreezesDuration || 0, lost_v: s.packetsLost, jitter_ms: (s.jitterBufferDelay / Math.max(1, s.jitterBufferEmittedCount)) * 1000 });
  if (s.type === 'inbound-rtp' && s.kind === 'audio') Object.assign(r, { concealed: s.concealedSamples, lost_a: s.packetsLost });
}); r.speaking = speaking; r.busy = busy; r.replies = document.querySelectorAll('.msg.bot').length; return r; }"""

def client(i, b, stop, rows, lock):
    pg = b.new_page()
    pg.goto(url)
    pg.wait_for_function("v.videoWidth > 0 && v.currentTime > 0.5", timeout=60000)
    n = i
    while not stop.is_set():
        if pg.evaluate("!busy && !speaking"):
            pg.fill("#t", QUESTIONS[n % len(QUESTIONS)]); pg.press("#t", "Enter"); n += 1
            time.sleep(1.0)
        time.sleep(0.5)
        if int(time.time()) != getattr(pg, "_last", 0):
            pg._last = int(time.time())
            r = pg.evaluate(STATS)
            with lock:
                rows.setdefault(pg._last, {})[i] = r

if True:
    stop, lock, rows = threading.Event(), threading.Lock(), {}
    # playwright's sync API is per thread: each client gets its own playwright + browser
    def run(i):
        with sync_playwright() as pp:
            bb = pp.chromium.launch(channel="chromium", args=["--autoplay-policy=no-user-gesture-required"])
            try:
                client(i, bb, stop, rows, lock)
            finally:
                bb.close()
    ths = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(clients)]
    for t in ths:
        t.start(); time.sleep(2)
    t_end = time.time() + minutes * 60
    prev, prev_t = sample(), time.time()
    table = []
    if True:
        while time.time() < t_end and any(t.is_alive() for t in ths):
            time.sleep(5)
            cur, now = sample(), time.time()
            dt = now - prev_t
            row = {"t": int(now)}
            for name in PROCS:
                c, r, e = cur[name]; pc_, _, pe = prev[name]
                row[f"{name}_cpu%"] = round(100 * (c - pc_) / dt)
                row[f"{name}_rss_mb"] = round(r)
                for k in ("i915-render", "i915-compute", "intel_vpu-compute", "xe-rcs", "xe-ccs"):
                    if k in e:
                        row[f"{name}_{k}%"] = round(100 * (e[k] - pe.get(k, 0)) / 1e9 / dt, 1)
            row["load1"] = os.getloadavg()[0]
            row["mem_avail_gb"] = round(int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20, 1)
            with lock:
                recent = [rows[k] for k in sorted(rows)[-5:]]
            for i in range(clients):
                rs = [r[i] for r in recent if i in r]
                if rs:
                    last = rs[-1]
                    row[f"c{i}_fps_min"] = min(r.get("fps", 0) for r in rs)
                    for k in ("decoded", "dropped", "freezes", "frozen", "lost_v", "concealed", "replies", "jitter_ms"):
                        row[f"c{i}_{k}"] = round(last.get(k, 0), 1) if isinstance(last.get(k), float) else last.get(k)
                    row[f"c{i}_speaking"] = int(any(r.get("speaking") for r in rs))
            table.append(row)
            print(" ".join(f"{k}={v}" for k, v in row.items() if not k.endswith(("decoded", "lost_v", "concealed"))), flush=True)
            prev, prev_t = cur, now
    stop.set()
    for t in ths:
        t.join(30)
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(table)
