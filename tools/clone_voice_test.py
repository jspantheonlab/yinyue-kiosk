# Try Qwen3-TTS Base voice cloning on OpenVINO GenAI: speak test sentences in the voice of assets/voice/ref.wav.
# usage (nightly bindings): PYTHONPATH=third_party/ov/python LD_LIBRARY_PATH=third_party/ov/runtime/lib/intel64 \
#   .venv/bin/python tools/clone_voice_test.py <model_dir> <out_dir> [device]
import sys, os, time, numpy as np, soundfile as sf, openvino as ov, openvino_genai as g

model, out = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "CPU"
os.makedirs(out, exist_ok=True)
ref, sr = sf.read("assets/voice/ref.wav", dtype="float32")
assert sr == 24000, sr
ref_text = open("assets/voice/ref.txt").read().strip()
TEXTS = ["你好呀，我是你的数字助手。今天想聊点什么？",
         "最近的咖啡店就在商场一楼，出门右转走大概五十米就到了。",
         "没问题，我帮你查一下，请稍等片刻。"]

t = time.time()
pipe = g.Text2SpeechPipeline(model, dev)
print(f"load {time.time() - t:.1f}s")
emb, codes = None, None  # after the first sentence, reuse the encoded reference instead of re-encoding it
for i, text in enumerate(TEXTS):
    t = time.time()
    if codes is None:
        r = pipe.generate(text, ref_audio=ov.Tensor(ref), ref_text=ref_text, language="chinese", rng_seed=7)
        emb, codes = r.speaker_embedding, r.ref_codec_ids
    else:
        r = pipe.generate(text, emb, ref_codec_ids=codes, ref_text=ref_text, language="chinese", rng_seed=7)
    wav = np.array(r.speeches[0].data).reshape(-1)
    dt = time.time() - t
    sf.write(f"{out}/clone{i}.wav", wav, r.output_sample_rate)
    print(f"{i}: {len(wav) / r.output_sample_rate:.1f}s audio in {dt:.1f}s (x{len(wav) / r.output_sample_rate / dt:.2f} real time) {text}")
