# Smoke test the chat protocol (text side; media goes over WebRTC, see browser_smoke.py): typed turn,
# spoken turn (wav -> PCM16 16 kHz -> ASR), and barge-in ordering.
# usage: ws_smoke.py ws://host:port/ws question.wav
import sys, json, time, asyncio, websockets, numpy as np, librosa

def turn_of(m):
    return json.loads(m)["turn"] if isinstance(m, str) else int.from_bytes(m[1:3], "little")

async def run_turn(ws, tid, payload, interrupt_after_text=None):
    t = time.time(); await ws.send(payload)
    first = None; text = ""
    while True:
        m = await ws.recv()
        if isinstance(m, bytes): continue
        j = json.loads(m)
        if j["type"] == "speaking": continue  # only sent while a WebRTC stream is attached
        assert j["turn"] == tid, f"message from turn {j['turn']} during turn {tid}"
        if j["type"] == "user": print("  heard:", j["text"])
        elif j["type"] == "bot":
            text += j["text"]; first = first or time.time() - t
            if interrupt_after_text is not None:
                return await interrupt_after_text()
        else: break
    print(f"  bot: {text.strip()!r}\n  {j['type']}: first text {first:.2f}s, total {time.time()-t:.1f}s")
    assert j["type"] == "end" and text, j

async def main(url, wav):
    async with websockets.connect(url, max_size=None) as ws:
        print("typed turn"); await run_turn(ws, 1, json.dumps({"type": "chat", "text": "Hi! What can you help me with?", "turn": 1}))
        pcm, _ = librosa.load(wav, sr=16000)
        body = np.concatenate([[2], np.clip(pcm, -1, 1) * 32767]).astype("<i2").tobytes()
        print("spoken turn"); await run_turn(ws, 2, body)

        print("barge-in")
        async def interrupt():
            t = time.time()
            await ws.send(json.dumps({"type": "chat", "text": "Stop. Just say OK.", "turn": 4}))
            stale = 0
            while True:  # drain the interrupted turn until its "end", then the new turn must follow
                m = await ws.recv()
                if isinstance(m, str) and json.loads(m)["type"] == "speaking": continue
                if turn_of(m) == 3:
                    stale += 1
                    if isinstance(m, str) and json.loads(m)["type"] in ("end", "error"): break
                else:
                    raise AssertionError("new turn started before the old one ended")
            print(f"  old turn ended {time.time()-t:.2f}s after interrupt ({stale} stale msgs, client drops them)")
            assert time.time() - t < 3, "interrupt too slow"
            return "interrupted"
        r = await run_turn(ws, 3, json.dumps({"type": "chat", "text": "Tell me a long story about a dragon, at least ten sentences.", "turn": 3}), interrupt)
        assert r == "interrupted"
        # the new turn's messages continue on the same socket
        text = ""
        while True:
            m = await ws.recv()
            if isinstance(m, str) and json.loads(m)["type"] == "speaking": continue
            assert turn_of(m) == 4
            if isinstance(m, str):
                j = json.loads(m)
                if j["type"] == "bot": text += j["text"]
                elif j["type"] != "user": break
        print(f"  new turn: {text.strip()!r} -> {j['type']}"); assert j["type"] == "end"

asyncio.run(main(sys.argv[1], sys.argv[2]))
